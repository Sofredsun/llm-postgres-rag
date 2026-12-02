import json
from statistics import median

from .retrieval import ROOT

QUESTIONS = ROOT / "report" / "questions.json"


def load_questions(corpus):
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    for entry in questions:
        locations = []
        for path, needle in entry["evidence"]:
            matches = [i for i, line in enumerate(corpus.lines[path], 1) if needle.casefold() in line.casefold()]
            if len(matches) != 1:
                raise ValueError(
                    f"Для вопроса {entry['id']} ожидалось одно вхождение {needle!r} в {path}. "
                    f"Номера найденных строк — {matches}."
                )
            locations.append((path, matches[0]))
        entry["locations"] = locations
    return questions


def covers(source, location):
    path, line = location
    return source["path"] == path and source["start"] <= line <= source["end"]


def evidence_hits(sources, locations):
    return sum(any(covers(source, location) for source in sources) for location in locations)


def score_result(result, case):
    answer = result["answer"]
    expected = "answered" if case["locations"] else "insufficient_context"
    cited = set(answer["source_ids"]) if answer else set()
    sources = [source for source in result["context"] if source["id"] in cited]
    locations = case["locations"]
    return {
        "expected_status": expected,
        "status_correct": bool(answer and answer["status"] == expected),
        "evidence_total": len(locations),
        "evidence_in_context": evidence_hits(result["context"], locations),
        "evidence_cited": evidence_hits(sources, locations),
        "citations": len(sources),
        "relevant_citations": sum(any(covers(source, loc) for loc in locations) for source in sources),
    }


def summarize(rows):
    total = sum(row["score"]["evidence_total"] for row in rows)
    citations = sum(row["score"]["citations"] for row in rows)
    return {
        "questions": len(rows),
        "valid": sum(row["validation"] in {"ok", "empty_context"} for row in rows),
        "model_errors": sum(row["validation"].startswith("model_error:") for row in rows),
        "correct_status": sum(row["score"]["status_correct"] for row in rows),
        "context_evidence_recall": sum(row["score"]["evidence_in_context"] for row in rows) / total if total else None,
        "citation_precision": sum(row["score"]["relevant_citations"] for row in rows) / citations if citations else None,
        "citation_recall": sum(row["score"]["evidence_cited"] for row in rows) / total if total else None,
        "median_seconds": median(row["elapsed_s"] for row in rows),
        "median_llm_calls": median(row["llm_calls"] for row in rows),
        "total_llm_calls": sum(row["llm_calls"] for row in rows),
        "median_tool_calls": median(row["tool_calls"] for row in rows),
        "facts_total": sum(len(row["reference_facts"]) for row in rows),
    }
