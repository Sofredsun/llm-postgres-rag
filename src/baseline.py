from collections import defaultdict
from time import perf_counter

from .chains import CONTEXT_BUDGET, answer_question
from .journal import Journal
from .retrieval import VECTOR_K


def run_baseline(llm, retrieval, question, *, budget=CONTEXT_BUDGET, journal=None, hybrid=False):
    started = perf_counter()
    journal = journal if journal is not None else Journal(echo=False)
    journal.log("request", mode="baseline", question=question)
    vector = retrieval.search_docs(question, k=VECTOR_K)
    if not hybrid:
        journal.log("retrieval", method="vector", k=VECTOR_K,
                    hits=[{**chunk.source(), "score": score} for chunk, score in vector])
        return answer_question(llm, question, (chunk for chunk, _ in vector), budget, journal, started)

    fulltext = retrieval.search_fulltext(question, k=VECTOR_K)
    # Reciprocal Rank Fusion придает больший вес многоязычному поиску
    scores = defaultdict(float)
    chunks = {}
    for hits, weight in ((vector, 2), (fulltext, 1)):
        for rank, (chunk, _) in enumerate(hits, 1):
            scores[chunk.id] += weight / (60 + rank)
            chunks[chunk.id] = chunk
    ranked = sorted(scores, key=scores.get, reverse=True)[:VECTOR_K]
    journal.log("retrieval", k=VECTOR_K, method="weighted_rrf",
                vector_ids=[chunk.id for chunk, _ in vector], bm25_ids=[chunk.id for chunk, _ in fulltext],
                hits=[{**chunks[id_].source(), "score": scores[id_]} for id_ in ranked])
    return answer_question(llm, question, (chunks[id_] for id_ in ranked), budget, journal, started)
