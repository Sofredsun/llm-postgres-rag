"""Запускает оба режима RAG на общих вопросах и сохраняет отдельные журналы JSON."""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from src.agent import run_agent
from src.baseline import run_baseline
from src.chains import CONTEXT_BUDGET
from src.config import DEFAULT_MODEL, make_llm
from src.evaluation import load_questions, score_result, summarize
from src.retrieval import ROOT, Corpus, Retrieval

REPORT = ROOT / "report"
MODES = {"baseline": run_baseline, "agent": run_agent}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", action="append", metavar="ID", help="ID вопроса. Можно указать несколько раз.")
    parser.add_argument(
        "--output", type=Path, metavar="КАТАЛОГ",
        default=REPORT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S"),
        help="Новый каталог для результатов прогона.",
    )
    args = parser.parse_args()
    try:
        llm = make_llm()
    except RuntimeError as error:
        parser.exit(2, f"{error}\n")
    corpus = Corpus()
    questions = load_questions(corpus)
    if args.question:
        unknown = set(args.question) - {case["id"] for case in questions}
        if unknown:
            parser.error(f"В контрольном наборе нет вопросов с ID {', '.join(sorted(unknown))}.")
        questions = [case for case in questions if case["id"] in args.question]
    strategy = json.loads((REPORT / "retrieval_comparison.json").read_text(encoding="utf-8"))["selected"]
    retrieval = Retrieval(corpus, strategy)
    args.output.mkdir(parents=True, exist_ok=False)
    settings = {
        "model": os.getenv("MODEL_NAME", DEFAULT_MODEL),
        "context_budget_chars": CONTEXT_BUDGET,
        "corpus_fingerprint": corpus.fingerprint,
        "strategy": strategy,
        "questions": [case["id"] for case in questions],
    }
    save(args.output / "settings.json", settings)
    results = {mode: [] for mode in MODES}
    for case in questions:
        for mode, run in MODES.items():
            row = run(llm, retrieval, case["question"]).to_dict()
            row["id"] = case["id"]
            row["reference_facts"] = case["facts"]
            row["reference_locations"] = case["locations"]
            row["score"] = score_result(row, case)
            results[mode].append(row)
            save(args.output / f"{case['id']}-{mode}.json", row)
            mode_label = "базовый RAG" if mode == "baseline" else "агентский RAG"
            print(f"{case['id']} · {mode_label} · валидация {row['validation']} · {row['elapsed_s']} с", flush=True)
    save(args.output / "summary.json", {mode: summarize(rows) for mode, rows in results.items()})


if __name__ == "__main__":
    main()
