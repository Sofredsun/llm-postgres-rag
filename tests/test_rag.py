import json
import re
from pathlib import Path

import pytest
from bs4 import BeautifulSoup
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from scripts.demo_fixture import DemoLLM
from scripts.prepare_corpus import convert
from src.agent import run_agent
from src.baseline import run_baseline
from src.chains import CONTEXT_BUDGET
from src.evaluation import load_questions, score_result
from src.retrieval import Corpus, Retrieval, build_indexes
from src.tools import make_tools


@pytest.fixture(scope="module")
def retrieval(tmp_path_factory):
    corpus = Corpus()
    directory = tmp_path_factory.mktemp("indexes")
    build_indexes(corpus, directory)
    return Retrieval(corpus, "sections", directory)


def russian_demo_case(retrieval, case_id, question, facts):
    llm = DemoLLM(retrieval.corpus)
    reference = next(case for case in llm.cases.values() if case["id"] == case_id)
    case = {**reference, "question": question, "facts": facts}
    llm.cases = {question: case}
    return llm, case


def test_corpus_and_plan_indentation():
    corpus = Corpus()
    assert len(corpus.lines) == 13
    assert len(load_questions(corpus)) == 12
    html = b'<div id="docContent"><div class="sect1" id="EXPLAIN"><h2>EXPLAIN</h2><pre>\nSELECT 1;\n  -&gt;  Result\n</pre></div></div>'
    assert "```text\nSELECT 1;\n  ->  Result\n```" in convert(html, "https://example.com", "2026-11-30")


def test_published_explain_code_blocks_match_html():
    html_path = Path("corpus/html/using-explain.html")
    if not html_path.exists():
        pytest.skip("Для сверки блоков нужен локально сохранённый исходный HTML.")
    soup = BeautifulSoup(html_path.read_bytes(), "html.parser")
    text = "\n".join(Corpus().lines["query-plans/using-explain.md"])
    blocks = soup.select("#docContent > .sect1 pre")
    assert len(blocks) == 28
    expected = [
        ("sql" if "programlisting" in block.get("class", []) else "text", block.get_text().strip("\n"))
        for block in blocks
    ]
    assert re.findall(r"^```(sql|text)\n(.*?)\n```$", text, re.MULTILINE | re.DOTALL) == expected


@pytest.mark.parametrize(("payload", "validation"), [
    ("Ответ вне формата JSON", "invalid_json"),
    ('{"answer":"Индекс выдает строки по порядку.","source_ids":[],"status":"ok"}', "invalid_schema"),
    ('{"answer":"Индекс выдает строки по порядку.","source_ids":["fake-id"],"status":"ok"}', "unknown_source_ids"),
])
def test_baseline_calls_model_once_even_on_validation_error(retrieval, payload, validation):
    prompts = []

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
    assert search["vector_ids"] and search["bm25_ids"]


def test_tools_resolve_corpus_lines_and_reject_other_paths(retrieval):
    tools = make_tools(retrieval)
    assert tools["read_file"].invoke({"path": "../../.env"})["error"] == "unknown_path"
    hits = tools["grep_corpus"].invoke({"needle": "the exact rule is that equality constraints"})
    match = hits["matches"][0]
    read = tools["read_file"].invoke({"path": match["path"], "start": match["line"], "end": match["line"]})
    assert read["text"] == match["text"]
    assert read["ids"] == match["ids"]
    assert retrieval.by_id[read["ids"][0]].url.startswith("https://www.postgresql.org/docs/17/")
    assert tools["list_dir"].invoke({"path": "indexes"})["files"]
    assert tools["search_docs"].invoke({"query": "multicolumn b-tree"})["ids"]
    assert tools["search_fulltext"].invoke({"query": "multicolumn b-tree"})["ids"]


def test_agent_uses_tool_result_for_next_call(retrieval):
    llm, case = russian_demo_case(
        retrieval,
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
    assert result.answer.answer == " ".join(case["facts"])
    assert score_result(result.to_dict(), case)["evidence_cited"] == 2
    assert result.context_chars <= CONTEXT_BUDGET
    assert next(event for event in result.events if event["step"] == "agent_stop")["reason"] == "model_finished"
    limited = run_agent(llm, retrieval, case["question"], max_tools=1)
    assert limited.tool_calls == 1
    assert next(event for event in limited.events if event["step"] == "agent_stop")["reason"] == "tool_limit"


def test_insufficient_context_and_log_redaction(retrieval, monkeypatch):
    monkeypatch.setenv("LITELLM_API_KEY", "fake-local-test-token")
    llm, case = russian_demo_case(
        retrieval,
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


def test_russian_paraphrase_finds_multicolumn_rule_and_round_trips(retrieval):
    path = "indexes/indexes-multicolumn.md"
    question = "Почему поиск по условию, ограничивающему только правый столбец составного индекса, может быть дорогим?"
    hits = make_tools(retrieval)["search_docs"].invoke({"query": question, "k": 5})["hits"]
    assert any(hit["path"] == path and hit["start"] <= 34 <= hit["end"] for hit in hits)
    hit = next(hit for hit in hits if hit["path"] == path and hit["start"] <= 34 <= hit["end"])
    assert hit["source_type"] == "postgresql_documentation"
    chunk = retrieval.by_id[hit["id"]]
    assert chunk.text == "\n".join(retrieval.corpus.lines[path][chunk.start - 1:chunk.end])
    read = make_tools(retrieval)["read_file"].invoke({"path": path, "start": 34, "end": 34})
    assert chunk.id in read["ids"]
