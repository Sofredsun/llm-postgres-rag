import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from src.baseline import run_baseline
from src.chains import CONTEXT_BUDGET


@pytest.mark.parametrize(("payload", "validation"), [
    ("Ответ вне формата JSON", "invalid_json"),
    ('{"answer":"Индекс выдает строки по порядку.","source_ids":[],"status":"answered"}', "invalid_schema"),
    ('{"answer":"Индекс выдает строки по порядку.","source_ids":["fake-id"],"status":"answered"}', "unknown_source_ids"),
])
def test_baseline_calls_model_once_even_on_validation_error(retrieval, payload, validation, monkeypatch):
    prompts = []
    calls = []

    def search(query, k):
        calls.append((query, k))
        return [(retrieval.chunks[0], 1.0)]

    def unexpected_fulltext(*args, **kwargs):
        pytest.fail("Векторная база не вызывает BM25.")

    monkeypatch.setattr(retrieval, "search_docs", search)
    monkeypatch.setattr(retrieval, "search_fulltext", unexpected_fulltext)

    def reply(prompt):
        prompts.append(prompt)
        return AIMessage(content=payload)

    question = "В каком порядке индекс B-tree возвращает строки?"
    result = run_baseline(RunnableLambda(reply), retrieval, question)
    assert len(prompts) == result.llm_calls == 1
    assert question in prompts[0].to_messages()[-1].content
    assert result.tool_calls == 0
    assert result.validation == validation
    assert result.context_chars <= CONTEXT_BUDGET
    assert result.context
    search = next(event for event in result.events if event["step"] == "retrieval")
    assert calls == [(question, 5)]
    assert search["method"] == "vector"
    assert search["hits"][0]["id"] == retrieval.chunks[0].id


def test_empty_retrieval_returns_insufficient_context_without_model(retrieval, monkeypatch):
    monkeypatch.setattr(retrieval, "search_docs", lambda *args, **kwargs: [])
    monkeypatch.setattr(retrieval, "search_fulltext", lambda *args, **kwargs: [])

    def unexpected_call(_):
        pytest.fail("Пустая выдача не требует вызова модели.")

    result = run_baseline(RunnableLambda(unexpected_call), retrieval, "B-tree")
    assert result.validation == "empty_context"
    assert result.answer.status == "insufficient_context"
    assert not result.context and not result.answer.source_ids
    assert result.llm_calls == 0


def test_baseline_rejects_citation_to_retrieved_chunk_outside_context(retrieval, monkeypatch):
    first, omitted = list(retrieval.by_id.values())[:2]
    monkeypatch.setattr(retrieval, "search_docs", lambda *args, **kwargs: [(first, 1.0), (omitted, 0.9)])
    monkeypatch.setattr(retrieval, "search_fulltext", lambda *args, **kwargs: [])
    payload = {"status": "answered", "answer": "Ответ.", "source_ids": [omitted.id]}
    llm = RunnableLambda(lambda _: AIMessage(content=json.dumps(payload)))
    budget = len(f"[{first.id}] {first.heading}\n{first.url}\n{first.text}")
    result = run_baseline(llm, retrieval, "B-tree", budget=budget)
    assert result.context == [first.source()]
    assert result.validation == "unknown_source_ids"
    assert result.answer is None


def test_insufficient_context_and_log_redaction(retrieval, monkeypatch, russian_demo_case):
    monkeypatch.setenv("LITELLM_API_KEY", "fake-local-test-token")
    llm, case = russian_demo_case(
        "q12",
        "Сколько гигабайт выделено моей базе на университетском сервере PostgreSQL?",
        ["В документации нет сведений о квоте конкретной базы."],
    )
    result = run_baseline(llm, retrieval, case["question"])
    assert result.answer.status == "insufficient_context"
    assert result.answer.source_ids == []
    assert result.answer.answer == case["facts"][0]
    row = run_baseline(RunnableLambda(lambda _: AIMessage(content="fake-local-test-token")),
                       retrieval, "Как скрыть токен fake-local-test-token в журнале?").to_dict()
    assert "fake-local-test-token" not in json.dumps(row)
