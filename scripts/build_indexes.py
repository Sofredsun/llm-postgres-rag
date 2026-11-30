"""Строит оба индекса и сравнивает их на трех общих вопросах при k=5."""

import json

from src.evaluation import evidence_hits, load_questions
from src.retrieval import ENCODER, ROOT, STRATEGIES, Corpus, Retrieval, build_indexes

REPORT = ROOT / "report"
K = 5
PROBES = {"q01", "q06", "q10"}


def main():
    corpus = Corpus()
    questions = load_questions(corpus)
    build_indexes(corpus)
    results = {}
    for strategy in STRATEGIES:
        retrieval = Retrieval(corpus, strategy, fulltext=False)
        probes = {}
        for entry in questions:
            if entry["id"] not in PROBES:
                continue
            hits = [{**chunk.source(), "score": round(score, 5)}
                    for chunk, score in retrieval.search_docs(entry["question"], K)]
            probes[entry["id"]] = {
                "question": entry["question"], "locations": entry["locations"], "hits": hits,
                "evidence_hits": evidence_hits(hits, entry["locations"]),
                "evidence_total": len(entry["locations"]),
            }
        results[strategy] = {"chunks": len(retrieval.chunks), "probes": probes}
    selected = max(STRATEGIES, key=lambda strategy: (
        sum(probe["evidence_hits"] for probe in results[strategy]["probes"].values()),
        strategy == "sections",
    ))
    report = {"encoder": ENCODER, "k": K, "selected": selected, "strategies": results}
    (REPORT / "retrieval_comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    retrieval = Retrieval(corpus, selected)
    offline = {}
    for entry in questions:
        hits = [{**chunk.source(), "score": round(score, 5)}
                for chunk, score in retrieval.search_docs(entry["question"], K)]
        offline[entry["id"]] = {
            "hits": hits, "evidence_hits": evidence_hits(hits, entry["locations"]),
            "evidence_total": len(entry["locations"]),
        }
    (REPORT / "offline_retrieval.json").write_text(
        json.dumps(offline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Выбрано разбиение {selected}. Результаты в report/retrieval_comparison.json.")


if __name__ == "__main__":
    main()
