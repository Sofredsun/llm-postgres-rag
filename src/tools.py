import re
from typing import Annotated

from langchain_core.tools import tool
from pydantic import Field

from .retrieval import VECTOR_K

K = Annotated[int, Field(ge=1, le=5)]
QUERY = Annotated[str, Field(min_length=1, max_length=300)]
LINE = Annotated[int, Field(ge=1)]


def make_tools(retrieval, *, fixed_k=False):
    corpus = retrieval.corpus

    def hits_payload(hits):
        return {
            "ids": [chunk.id for chunk, _ in hits],
            "hits": [{**chunk.source(), "score": round(score, 4), "text": chunk.text} for chunk, score in hits],
        }

    @tool
    def search_docs(query: QUERY) -> dict:
        """Ранжирует фрагменты по векторному сходству. Используй английские термины PostgreSQL."""
        return hits_payload(retrieval.search_docs(query, k=VECTOR_K))

    @tool
    def search_fulltext(query: QUERY, k: K = 3) -> dict:
        """Ранжирует фрагменты с помощью BM25. Ищи по английским терминам, фрагментам SQL или именам узлов плана."""
        return hits_payload(retrieval.search_fulltext(query, k))

    @tool("search_fulltext")
    def search_fulltext_fixed(query: QUERY) -> dict:
        """
        Ранжирует фрагменты с помощью BM25.
        Ищи по английским терминам, фрагментам SQL или именам узлов плана.
        """
        return hits_payload(retrieval.search_fulltext(query, k=VECTOR_K))

    @tool
    def grep_corpus(needle: QUERY, path: str = "", limit: K = 5, regex: bool = False) -> dict:
        """
        Возвращает строки и ID совпадений без учета регистра (от 1 до 5 строк)

        path принимает файл или каталог относительно корпуса. Пустой path ищет везде.
        При regex=true needle интерпретируется как регулярное выражение
        """
        paths = corpus.lines
        if path in corpus.lines:
            paths = [path]
        elif path:
            prefix = f"{path.rstrip('/')}/"
            paths = [name for name in corpus.lines if name.startswith(prefix)]
            if not paths:
                return {"error": "unknown_path"}
        try:
            pattern = re.compile(needle if regex else re.escape(needle), re.IGNORECASE)
        except (re.error, OverflowError):
            return {"error": "invalid_pattern"}
        matches = []
        ids = {}
        for name in paths:
            for number, line in enumerate(corpus.lines[name], 1):
                if pattern.search(line) and (chunks := retrieval.at_lines(name, number, number)):
                    found = [chunk.id for chunk in chunks]
                    ids.update(dict.fromkeys(found))
                    matches.append({"path": name, "line": number, "text": line, "ids": found})
                    if len(matches) == limit:
                        return {"ids": list(ids), "matches": matches}
        return {"ids": list(ids), "matches": matches}

    @tool
    def list_dir(path: str = "") -> dict:
        """
        Показывает файлы и их URL в каталоге относительно корня корпуса
        Пустой path показывает весь корпус
        """
        prefix = f"{path.rstrip('/')}/" if path else ""
        files = [{"path": name, "url": url, "source_type": corpus.source_types[name]}
                 for name, url in corpus.urls.items() if name.startswith(prefix)]
        return {"files": files}

    @tool
    def read_file(path: str, start: LINE = 1, end: LINE | None = None) -> dict:
        """Читает до 40 строк Markdown-файла по пути относительно корпуса и возвращает ID фрагментов. Границы включены."""
        if path not in corpus.lines:
            return {"error": "unknown_path"}
        lines = corpus.lines[path]
        if end is None:
            end = start + 39
        if end < start or start > len(lines) or end - start >= 40:
            return {"error": "invalid_range"}
        end = min(end, len(lines))
        chunks = retrieval.at_lines(path, start, end)
        return {
            "ids": [chunk.id for chunk in chunks], "path": path, "start": start, "end": end,
            "url": corpus.urls[path], "source_type": corpus.source_types[path],
            "text": "\n".join(lines[start - 1:end]),
        }

    fulltext = search_fulltext_fixed if fixed_k else search_fulltext
    return {entry.name: entry for entry in (search_docs, fulltext, grep_corpus, list_dir, read_file)}
