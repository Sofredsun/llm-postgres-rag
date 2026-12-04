import re
from pathlib import Path
from io import BytesIO

import pytest
from bs4 import BeautifulSoup

from scripts.prepare_corpus import convert
from scripts import prepare_corpus
from src.evaluation import load_questions
from src.retrieval import Corpus


def test_download_preserves_html_for_offline_conversion(tmp_path, monkeypatch):
    page = "indexes-intro"
    html = b'<div id="docContent"><div class="sect1"><h2>Indexes</h2></div></div>'
    monkeypatch.setattr(prepare_corpus, "ROOT", tmp_path)
    monkeypatch.setattr(prepare_corpus, "urlopen", lambda *args, **kwargs: BytesIO(html))
    monkeypatch.setattr("sys.argv", ["prepare_corpus", page, "--date", "2026-11-30"])
    prepare_corpus.main()
    assert (tmp_path / "html" / f"{page}.html").read_bytes() == html
    assert "# Indexes" in (tmp_path / "docs" / "indexes" / f"{page}.md").read_text(encoding="utf-8")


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
