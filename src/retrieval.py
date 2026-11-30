from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from joblib import dump, load
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpus"
INDEX_DIR = ROOT / "indexes"
STRATEGIES = ("fixed", "sections")
ENCODER = "word TF-IDF + 96-dimensional truncated SVD"
WORD = re.compile(r"[\w]+", re.UNICODE)
ANCHOR = re.compile(r'<a id="([^"]+)"></a>')


def tokens(text: str) -> list[str]:
    return WORD.findall(text.lower())


@dataclass(frozen=True)
class Chunk:
    path: str
    start: int
    end: int
    url: str
    heading: str
    text: str

    @property
    def id(self) -> str:
        return f"{self.path}:L{self.start}-L{self.end}"

    @property
    def searchable(self) -> str:
        return f"{self.heading}\n{self.text}"

    def source(self) -> dict:
        return {"id": self.id, "path": self.path, "start": self.start, "end": self.end, "url": self.url}


class Corpus:
    def __init__(self, root: Path = CORPUS):
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.urls = {path: record["url"] for path, record in sorted(manifest.items())}
        self.lines = {
            path: (root / "docs" / path).read_text(encoding="utf-8").splitlines()
            for path in self.urls
        }
        self.fingerprint = hashlib.sha256(
            json.dumps([self.urls, self.lines], sort_keys=True).encode()
        ).hexdigest()

    def chunks(self, strategy: str) -> list[Chunk]:
        if strategy not in STRATEGIES:
            raise ValueError(f"Неизвестный способ разбиения {strategy!r}.")
        result = []
        for path, lines in self.lines.items():
            first = lines.index("---", 1) + 1
            outline = []
            fenced = False
            for index in range(first, len(lines)):
                line = lines[index]
                if line.startswith("```"):
                    fenced = not fenced
                if not fenced and line.startswith("#"):
                    anchor = ANCHOR.fullmatch(lines[index - 2]) if index >= 2 else None
                    outline.append((index - 2 if anchor else index, line.lstrip("# "), anchor[1] if anchor else ""))
            if not outline:
                raise ValueError(f"В файле {path} нет заголовков.")
            if strategy == "fixed":
                ranges = []
                for start in range(outline[0][0], len(lines), 20):
                    end = min(start + 26, len(lines))
                    ranges.append((start, end))
                    if end == len(lines):
                        break
            else:
                ranges = []
                for (start, _, _), (end, _, _) in zip(outline, outline[1:] + [(len(lines), "", "")]):
                    ranges.extend(self._section_ranges(lines, start, end))
            for start, end in ranges:
                _, title, anchor = next(item for item in reversed(outline) if item[0] <= start)
                url = self.urls[path] + (f"#{anchor}" if anchor else "")
                result.append(Chunk(path, start + 1, end, url, title, "\n".join(lines[start:end])))
        return result

    @staticmethod
    def _section_ranges(lines, start, end):
        """Группирует целые абзацы и блоки кода с целевым размером 1600 символов."""
        beginning = start
        size = 0
        block_start = start
        fenced = False
        for index in range(start, end):
            line = lines[index]
            if line.startswith("```"):
                fenced = not fenced
            if not fenced and (not line.strip() or index == end - 1):
                block_size = sum(len(value) + 1 for value in lines[block_start:index + 1])
                if size and size + block_size > 1600:
                    yield beginning, block_start
                    beginning, size = block_start, 0
                size += block_size
                block_start = index + 1
        if beginning < end and any(line.strip() for line in lines[beginning:end]):
            yield beginning, end


def build_indexes(corpus: Corpus, directory: Path = INDEX_DIR) -> None:
    chunks = {kind: corpus.chunks(kind) for kind in STRATEGIES}
    texts = [chunk.searchable for kind in STRATEGIES for chunk in chunks[kind]]
    tfidf = TfidfVectorizer(tokenizer=tokens, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True)
    encoder = make_pipeline(tfidf, TruncatedSVD(n_components=96, random_state=17), Normalizer())
    encoder.fit(texts)
    vectors = {
        kind: encoder.transform([chunk.searchable for chunk in entries])
        for kind, entries in chunks.items()
    }
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        dump({"encoder": encoder, "fingerprint": corpus.fingerprint, "vectors": vectors}, staging)
        staging.replace(directory / "encoder.joblib")
    finally:
        staging.unlink(missing_ok=True)


class Retrieval:
    def __init__(self, corpus: Corpus, strategy: str, directory: Path = INDEX_DIR, *, fulltext: bool = True):
        self.corpus = corpus
        self.strategy = strategy
        self.chunks = corpus.chunks(strategy)
        self.by_id = {chunk.id: chunk for chunk in self.chunks}
        self.by_path = defaultdict(list)
        for chunk in self.chunks:
            self.by_path[chunk.path].append(chunk)
        saved = load(directory / "encoder.joblib")
        if saved["fingerprint"] != corpus.fingerprint or "vectors" not in saved:
            raise ValueError("Индекс устарел. Пересоберите его командой python -m scripts.build_indexes.")
        self.encoder = saved["encoder"]
        self.vectors = saved["vectors"][strategy]
        self.bm25 = BM25Okapi([tokens(chunk.searchable) for chunk in self.chunks]) if fulltext else None

    def _rank(self, scores, k):
        ranked = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in ranked if scores[i] > 1e-9]

    def search_docs(self, query: str, k: int = 5):
        vector = self.encoder.transform([query])[0]
        return self._rank(self.vectors @ vector, k)

    def search_fulltext(self, query: str, k: int = 5):
        if self.bm25 is None:
            raise RuntimeError("Для этого индекса отключен полнотекстовый поиск.")
        return self._rank(self.bm25.get_scores(tokens(query)), k)

    def at_lines(self, path: str, start: int, end: int) -> list[Chunk]:
        return [chunk for chunk in self.by_path.get(path, ()) if chunk.start <= end and start <= chunk.end]
