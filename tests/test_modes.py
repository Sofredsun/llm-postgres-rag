import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from scripts.demo_fixture import DemoLLM
from src.agent import run_agent
from src.baseline import run_baseline
from src.evaluation import load_questions
from src.retrieval import Corpus
from src.tools import make_tools


def test_final_agent_uses_fixed_bm25_k_and_context_chunk_limit():
    corpus = Corpus()
    chunks = corpus.chunks("sections")[:6]
    requested = []

    def search(query, k):
        requested.append(k)
        return [(chunk, 1.0) for chunk in chunks[:k]]

    first = chunks[5]
    retrieval = SimpleNamespace(
        corpus=corpus, by_id={chunk.id: chunk for chunk in chunks},
        search_fulltext=search, at_lines=lambda *_: [first],
    )
    calls = [
        DemoLLM._call(0, "read_file", path=first.path, start=first.start, end=first.start).tool_calls[0],
        DemoLLM._call(1, "search_fulltext", query="B-tree").tool_calls[0],
    ]
    payload = {"status": "answered", "answer": "Ответ.", "source_ids": [first.id]}
    llm = RunnableLambda(lambda _: AIMessage(content=json.dumps(payload)))
    llm.bind_tools = lambda _: RunnableLambda(lambda _: AIMessage(content="", tool_calls=calls))
    result = run_agent(llm, retrieval, "B-tree", fixed_k=True, max_rounds=1, budget=50_000)
    assert requested == [5]
    assert [source["id"] for source in result.context] == [chunk.id for chunk in [first, *chunks[:4]]]


def test_vector_search_always_requests_five_hits(retrieval, monkeypatch):
    calls = []

    def search(query, k):
        calls.append((query, k))
        return []

    monkeypatch.setattr(retrieval, "search_docs", search)
    question = "B-tree"
    llm = RunnableLambda(lambda _: AIMessage(content="{}"))
    run_baseline(llm, retrieval, question)
    tool = make_tools(retrieval)["search_docs"]
    assert "k" not in tool.args
    tool.invoke({"query": question})
    tool.invoke({"query": question, "k": 1})
    assert calls == [(question, 5)] * 3


@pytest.mark.parametrize("mode", ["baseline", "agent"])
def test_partial_answer_cites_only_the_supported_first_part(retrieval, mode, monkeypatch):
    case = next(case for case in load_questions(retrieval.corpus) if case["id"] == "q11")
    path, line = case["locations"][0]
    chunk = retrieval.at_lines(path, line, line)[0]
    assert case["reference_passages"][1]["excerpt"].casefold() not in chunk.text.casefold()
    tool_call = DemoLLM._call(0, "read_file", path=path, start=line, end=line)
    unanswered = "По этим фрагментам нельзя объяснить, почему ORDER BY может потребовать сортировки."
    payload = {"answer": case["facts"][0], "source_ids": [chunk.id], "status": "partial", "unanswered": unanswered}

    def reply(prompt):
        assert f"[{chunk.id}]" in prompt.to_messages()[-1].content
        return AIMessage(content=json.dumps(payload))

    llm = RunnableLambda(reply)
    if mode == "baseline":
        monkeypatch.setattr(retrieval, "search_docs", lambda *args, **kwargs: [(chunk, 1.0)])
        monkeypatch.setattr(retrieval, "search_fulltext", lambda *args, **kwargs: [])
        result = run_baseline(llm, retrieval, case["question"])
    else:
        llm.bind_tools = lambda _: RunnableLambda(lambda _: tool_call)
        result = run_agent(llm, retrieval, case["question"], max_rounds=1)
        assert next(event for event in result.events if event["step"] == "agent_stop")["reason"] == "round_limit"
    assert result.validation == "ok"
    assert result.answer.status == "partial"
    assert result.answer.answer == f"{case['facts'][0]}\n\n{unanswered}"
    assert result.to_dict()["citations"] == [chunk.source()]
