from src.tools import make_tools


def test_grep_supports_directory_scope_and_regex(retrieval):
    grep = make_tools(retrieval)["grep_corpus"]
    result = grep.invoke({"needle": "visibility\\s+map", "regex": True, "path": "indexes/", "limit": 1})
    assert len(result["matches"]) == 1
    assert result["matches"][0]["path"].startswith("indexes/")
    assert result["ids"] == result["matches"][0]["ids"]
    assert grep.invoke({"needle": "[", "regex": True})["error"] == "invalid_pattern"
    assert "matches" in grep.invoke({"needle": "["})
    assert grep.invoke({"needle": "index", "path": "index"}) == {"error": "unknown_path"}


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


def test_russian_paraphrase_finds_multicolumn_rule_and_round_trips(retrieval):
    path = "indexes/indexes-multicolumn.md"
    question = "Почему поиск по условию, ограничивающему только правый столбец составного индекса, может быть дорогим?"
    hits = make_tools(retrieval)["search_docs"].invoke({"query": question})["hits"]
    assert any(hit["path"] == path and hit["start"] <= 34 <= hit["end"] for hit in hits)
    hit = next(hit for hit in hits if hit["path"] == path and hit["start"] <= 34 <= hit["end"])
    assert hit["source_type"] == "postgresql_documentation"
    chunk = retrieval.by_id[hit["id"]]
    assert chunk.text == "\n".join(retrieval.corpus.lines[path][chunk.start - 1:chunk.end])
    read = make_tools(retrieval)["read_file"].invoke({"path": path, "start": 34, "end": 34})
    assert chunk.id in read["ids"]
