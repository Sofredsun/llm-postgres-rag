import json

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from scripts.demo_fixture import DemoLLM
from src.agent import run_agent
from src.chains import CONTEXT_BUDGET
from src.evaluation import score_result


def test_agent_reports_tool_errors_and_keeps_successful_hits(retrieval, monkeypatch):
    def broken_search(*args, **kwargs):
        raise RuntimeError("Инструмент недоступен")

    monkeypatch.setattr(retrieval, "search_docs", broken_search)
    chunk = next(iter(retrieval.by_id.values()))
    calls = [
        DemoLLM._call(0, "unknown_tool").tool_calls[0],
        DemoLLM._call(1, "search_docs", query="").tool_calls[0],
        DemoLLM._call(2, "search_docs", query="B-tree").tool_calls[0],
        DemoLLM._call(3, "read_file", path=chunk.path, start=chunk.start, end=chunk.start).tool_calls[0],
    ]

    def plan(messages):
        results = [json.loads(message.content) for message in messages if isinstance(message, ToolMessage)]
        if not results:
            return AIMessage(content="", tool_calls=calls)
        assert [output["error"] for output in results[:3]] == ["unknown_tool", "ValidationError", "RuntimeError"]
        return AIMessage(content=json.dumps([chunk.id]))

    payload = {"status": "answered", "answer": "Ответ.", "source_ids": [chunk.id]}
    llm = RunnableLambda(lambda _: AIMessage(content=json.dumps(payload)))
    llm.bind_tools = lambda _: RunnableLambda(plan)
    result = run_agent(llm, retrieval, "B-tree")
    assert result.validation == "ok"
    assert result.to_dict()["citations"] == [chunk.source()]
    assert result.tool_calls == 4


def test_agent_uses_tool_result_for_next_call(retrieval, russian_demo_case):
    llm, case = russian_demo_case(
        "q11",
        "Что делают узлы Bitmap Index Scan и Bitmap Heap Scan и почему ORDER BY может потребовать сортировки?",
        [
            "Первый узел находит адреса строк, второй читает строки таблицы.",
            "Строки читаются в физическом порядке, поэтому порядок индекса теряется.",
        ],
    )
    result = run_agent(llm, retrieval, case["question"])
    calls = [event for event in result.events if event["step"] == "tool_call"]
    assert [call["name"] for call in calls] == ["grep_corpus", "read_file", "grep_corpus"]
    assert calls[1]["args"]["start"] == case["locations"][0][1]
    assert result.llm_calls == 5
    assert result.validation == "ok"
    assert result.answer.status == "answered"
    assert result.answer.answer == " ".join(case["facts"])
    score = score_result(result.to_dict(), case)
    assert score["status_correct"]
    assert score["evidence_cited"] == 2
    assert result.context_chars <= CONTEXT_BUDGET
    assert next(event for event in result.events if event["step"] == "agent_stop")["reason"] == "model_finished"
    limited = run_agent(llm, retrieval, case["question"], max_tools=1)
    assert limited.tool_calls == 1
    assert limited.llm_calls == 2
    assert limited.answer.status == "partial"
    assert next(event for event in limited.events if event["step"] == "agent_stop")["reason"] == "tool_limit"
