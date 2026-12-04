"""Запускает оба режима RAG на общих вопросах и сохраняет отдельные журналы JSON."""

import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import datetime
from functools import partial
from pathlib import Path

from src.agent import run_agent
from src.baseline import run_baseline
from src.chains import CONTEXT_BUDGET
from src.config import DEFAULT_MODEL, make_llm
from src.evaluation import QUESTIONS, judge_facts, load_questions, score_result, summarize
from src.retrieval import ENCODER, INDEX_DIR, INDEX_FILE, ROOT, VECTOR_K, Corpus, Retrieval
from src.tools import make_tools

REPORT = ROOT / "report"


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def final_metrics(rows, tool_names):
    events = [event for row in rows for event in row["events"]]
    tools = Counter(dict.fromkeys(tool_names, 0))
    tools.update(event["name"] for event in events if event["step"] == "tool_call")
    validations = Counter(row["validation"] for row in rows)
    retrieval_calls = Counter(event["method"] for event in events if event["step"] == "retrieval")
    return {
        "validation_results": dict(validations),
        "validation_errors": sum(validations[key] for key in ("invalid_json", "invalid_schema", "unknown_source_ids")),
        "llm_calls_by_phase": dict(Counter(event["phase"] for event in events if event["step"] == "llm_call")),
        "total_tool_calls": sum(tools.values()),
        "tool_calls_by_name": dict(tools),
        "direct_retrieval_calls": {
            "search_docs": retrieval_calls["vector"] + retrieval_calls["weighted_rrf"],
            "search_fulltext": retrieval_calls["weighted_rrf"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", action="append", metavar="ID", help="ID вопроса. Можно указать несколько раз.")
    parser.add_argument("--final", action="store_true", help="Финальный прогон на всех 12 вопросах с проверкой модели.")
    parser.add_argument("--hybrid", action="store_true", help="Использовать гибридную базу E5 + BM25 (RRF).")
    parser.add_argument(
        "--output", type=Path, metavar="КАТАЛОГ",
        help="Новый каталог для результатов прогона.",
    )
    args = parser.parse_args()
    if args.final and args.question:
        parser.error("Для финального прогона используются все контрольные вопросы.")
    if args.output is None:
        prefix = "final-" if args.final else ""
        args.output = REPORT / "runs" / (prefix + datetime.now().strftime("%Y%m%d-%H%M%S"))
    if args.output.exists():
        parser.error(f"Каталог результатов уже существует: {args.output}")
    corpus = Corpus()
    question_data = QUESTIONS.read_bytes()
    questions = load_questions(corpus, data=question_data)
    if args.question:
        unknown = set(args.question) - {case["id"] for case in questions}
        if unknown:
            parser.error(f"В контрольном наборе нет вопросов с ID {', '.join(sorted(unknown))}.")
        questions = [case for case in questions if case["id"] in args.question]
    try:
        llm = make_llm()
    except RuntimeError as error:
        parser.exit(2, f"{error}\n")
    judge = None if args.final else partial(judge_facts, llm)
    retrieval = Retrieval.selected(corpus)
    max_rounds, max_tools = 4, 8
    modes = {
        "baseline": partial(run_baseline, hybrid=args.hybrid),
        "agent": partial(run_agent, fixed_k=True, max_rounds=max_rounds, max_tools=max_tools),
    }
    settings = {
        "model": os.getenv("MODEL_NAME", DEFAULT_MODEL),
        "baseline_retrieval": "hybrid" if args.hybrid else "vector",
        "context_budget_chars": CONTEXT_BUDGET,
        "corpus_fingerprint": corpus.fingerprint,
        "strategy": retrieval.strategy,
        "questions": [case["id"] for case in questions],
        "questions_sha256": hashlib.sha256(question_data).hexdigest(),
    }
    if args.final:
        try:
            if not llm.invoke("Ответь одним словом: OK.").text.strip():
                raise ValueError("Пустой ответ модели.")
        except Exception as error:
            parser.exit(2, f"Проверка модели завершилась ошибкой ({type(error).__name__}). Проверьте .env и доступ к серверу.\n")
        print("Проверка модели пройдена. Загружается векторный энкодер.", flush=True)
        retrieval.search_docs("PostgreSQL B-tree", k=VECTOR_K)
        settings.update(
            run_type="final", k=VECTOR_K, max_context_chunks=VECTOR_K, encoder=ENCODER,
            vector_index_sha256=hashlib.sha256((INDEX_DIR / INDEX_FILE).read_bytes()).hexdigest(),
            temperature=llm.temperature, thinking=False, max_retries=llm.max_retries,
            agent_max_rounds=max_rounds, agent_max_tools=max_tools, preflight_llm_calls=1,
            answer_review="manual_pending",
        )
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "settings.json", settings)
    if args.final:
        (args.output / "questions.json").write_bytes(question_data)
    results = {mode: [] for mode in modes}
    for case in questions:
        for mode, run in modes.items():
            row = run(llm, retrieval, case["question"]).to_dict()
            row["id"] = case["id"]
            row["type"] = case["type"]
            row["reference_facts"] = case["facts"]
            row["reference_locations"] = case["locations"]
            row["reference_passages"] = case["reference_passages"]
            row["missing_data"] = case.get("missing_data")
            row["score"] = score_result(row, case, judge=judge)
            if args.final:
                for source in [*row["context"], *row["citations"], *row["reference_passages"]]:
                    lines = corpus.lines[source["path"]]
                    source["text"] = "\n".join(lines[source["start"] - 1:source["end"]])
            results[mode].append(row)
            save(args.output / f"{case['id']}-{mode}.json", row)
            mode_label = "базовый RAG" if mode == "baseline" else "агентский RAG"
            print(f"{case['id']} · {mode_label} · валидация {row['validation']} · {row['elapsed_s']} с", flush=True)
    summary = {mode: summarize(rows) for mode, rows in results.items()}
    if args.final:
        tool_names = make_tools(retrieval, fixed_k=True)
        for mode, rows in results.items():
            summary[mode].update(final_metrics(rows, tool_names))
    save(args.output / "summary.json", summary)
    print(args.output.resolve(), flush=True)


if __name__ == "__main__":
    main()
