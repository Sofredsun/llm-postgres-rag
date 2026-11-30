from time import perf_counter

from .chains import CONTEXT_BUDGET, answer_question
from .journal import Journal


def run_baseline(llm, retrieval, question, *, k=5, budget=CONTEXT_BUDGET, journal=None):
    started = perf_counter()
    journal = journal if journal is not None else Journal(echo=False)
    journal.log("request", mode="baseline", question=question)
    hits = retrieval.search_docs(question, k=k)
    journal.log("retrieval", k=k, hits=[{**chunk.source(), "score": score} for chunk, score in hits])
    return answer_question(llm, question, (chunk for chunk, _ in hits), budget, journal, started)
