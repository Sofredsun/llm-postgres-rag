"""Строит оба индекса и сравнивает их на общих вопросах при k=5."""

import json

from src.evaluation import evidence_hits, load_questions, passage_locations
from src.retrieval import COMPARISON, ENCODER, ROOT, STRATEGIES, Corpus, Retrieval, build_indexes

REPORT = ROOT / "report"
K = 5
EXPLAIN = "query-plans/using-explain.md"


def comparison_probes(questions):
    cases = {case["id"]: case for case in questions}
    multicolumn = cases["q01"]
    update = cases["q10"]
    return [
        multicolumn,
        {**multicolumn, "id": "q01_ru",
         "question": "Почему поиск по условию, ограничивающему только правый столбец составного индекса, может быть дорогим?",
         "facts": ["Без ограничения по левому столбцу может потребоваться просмотр всего индекса.",
                   "Планировщик в таком случае обычно предпочитает последовательное сканирование таблицы."]},
        {**multicolumn, "id": "q01_en",
         "question": "Which conditions in a = 5 AND b >= 42 AND c < 77 bound the scan of a multicolumn B-tree index on (a, b, c)?"},
        {**cases["q06"],
         "question": "Почему PostgreSQL может не использовать частичный индекс с предикатом x < 2 для запроса WHERE x < $1, если значение параметра при планировании неизвестно?"},
        {**update,
         "question": "Как с помощью EXPLAIN ANALYZE посмотреть фактическое число строк и время выполнения UPDATE, а затем откатить изменения данных?",
         "facts": update["facts"][:2], "reference_passages": update["reference_passages"][:2]},
    ]


def probe_result(corpus, retrieval, case):
    expected = passage_locations(case["reference_passages"])
    hits = []
    for rank, (chunk, score) in enumerate(retrieval.search_docs(case["question"], K), 1):
        hits.append({**chunk.source(), "rank": rank, "score": round(score, 6),
                     "heading": chunk.heading, "text": chunk.text})
    missing = [
        [path, line]
        for path, start, end in expected
        for line in range(start, end + 1)
        if not any(hit["path"] == path and hit["start"] <= line <= hit["end"] for hit in hits)
    ]
    return {
        "question": case["question"],
        "expected_facts": case["facts"],
        "expected_passages": [
            {"path": path, "start": start, "end": end, "text": "\n".join(corpus.lines[path][start - 1:end])}
            for path, start, end in expected
        ],
        "locations": [(path, start) for path, start, _ in expected],
        "hits": hits,
        "evidence_hits": evidence_hits(hits, expected),
        "evidence_total": len(expected),
        "answer_sufficient": not missing,
        "missing_required_lines": missing,
    }


def fenced_blocks(lines):
    block = None
    for number, line in enumerate(lines, 1):
        fence = line.strip()
        if fence in {"```sql", "```text"}:
            block = (fence[3:], number)
        elif fence == "```" and block:
            kind, start = block
            yield kind, start, number
            block = None


def source_checks(corpus, retrieval):
    round_trip = all(
        retrieval.by_id[chunk.id] == chunk
        and "\n".join(corpus.lines[chunk.path][chunk.start - 1:chunk.end]) == chunk.text
        and chunk in retrieval.at_lines(chunk.path, chunk.start, chunk.end)
        for chunk in retrieval.chunks
    )
    assert round_trip
    counts = {kind: {"total": 0, "whole": 0} for kind in ("sql", "text")}
    example = None
    for path, lines in corpus.lines.items():
        for kind, start, end in fenced_blocks(lines):
            overlaps = retrieval.at_lines(path, start, end)
            whole = [chunk.id for chunk in overlaps if chunk.start <= start and chunk.end >= end]
            counts[kind]["total"] += 1
            counts[kind]["whole"] += bool(whole)
            if path == EXPLAIN and any(line == "ROLLBACK;" for line in lines[start:end - 1]):
                example = {
                    "path": path, "start": start, "end": end,
                    "overlapping_chunk_ids": [chunk.id for chunk in overlaps],
                    "whole_chunk_ids": whole,
                }
    assert example is not None, "В Markdown отсутствует пример EXPLAIN ANALYZE с ROLLBACK."
    return {"id_path_lines_id": round_trip, "fenced_blocks": counts, "update_plan_example": example}


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    corpus = Corpus()
    questions = load_questions(corpus)
    build_indexes(corpus)
    results = {}
    for strategy in STRATEGIES:
        retrieval = Retrieval(corpus, strategy, fulltext=False)
        probes = {case["id"]: probe_result(corpus, retrieval, case) for case in comparison_probes(questions)}
        results[strategy] = {
            "chunks": len(retrieval.chunks),
            "probes": probes,
            "sufficient_questions": sum(probe["answer_sufficient"] for probe in probes.values()),
            "evidence_hits": sum(probe["evidence_hits"] for probe in probes.values()),
            "evidence_total": sum(probe["evidence_total"] for probe in probes.values()),
            "source_checks": source_checks(corpus, retrieval),
        }

    def selection_score(strategy):
        entry = results[strategy]
        whole = sum(counts["whole"] for counts in entry["source_checks"]["fenced_blocks"].values())
        return entry["sufficient_questions"], entry["evidence_hits"], whole

    selected = max(STRATEGIES, key=selection_score)
    other = next(strategy for strategy in STRATEGIES if strategy != selected)
    selected_score, other_score = selection_score(selected), selection_score(other)
    reasons = (
        "Больше вопросов с достаточным текстом в первых пяти результатах.",
        "При равном числе достаточных выдач покрыто больше эталонных мест.",
        "При равной полноте поиска сохранено больше целых блоков Markdown.",
    )
    reason = next((reason for i, reason in enumerate(reasons) if selected_score[i] != other_score[i]),
                  "Все три показателя совпали. Выбран первый вариант в порядке сравнения.")
    save(COMPARISON, {
        "encoder": ENCODER,
        "corpus_fingerprint": corpus.fingerprint,
        "k": K,
        "sufficiency_rule": "Пять найденных фрагментов вместе содержат все строки, подтверждающие эталонные факты.",
        "selection_rule": "По убыванию числа достаточных ответов, покрытия эталонных мест и числа целых блоков Markdown.",
        "selection_reason": reason,
        "selected": selected,
        "strategies": results,
    })
    retrieval = Retrieval(corpus, selected, fulltext=False)
    offline = {}
    for entry in questions:
        hits = [{**chunk.source(), "score": round(score, 6)}
                for chunk, score in retrieval.search_docs(entry["question"], K)]
        locations = passage_locations(entry["reference_passages"])
        offline[entry["id"]] = {
            "hits": hits, "evidence_hits": evidence_hits(hits, locations),
            "evidence_total": len(locations),
        }
    save(REPORT / "offline_retrieval.json", offline)
    for strategy, entry in results.items():
        print(f"{strategy}: {entry['sufficient_questions']}/{len(entry['probes'])} достаточных выдач, "
              f"{entry['evidence_hits']}/{entry['evidence_total']} эталонных мест.")
    print(f"Выбрано разбиение {selected}. Результаты в report/retrieval_comparison.json.")


if __name__ == "__main__":
    main()
