from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from rank_bm25 import BM25Okapi

from .encoder import DIMENSIONS, ENCODER, get_encoder

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpus"
INDEX_DIR = ROOT / "indexes"
INDEX_FILE = "vectors.npz"
MODEL_CACHE = INDEX_DIR / "model-cache"
COMPARISON = ROOT / "report" / "retrieval_comparison.json"
STRATEGIES = ("fixed", "sections")
VECTOR_K = 5
SOURCE_TYPE = "postgresql_documentation"
REBUILD = "Пересоберите индексы командой python -m scripts.build_indexes."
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
    source_type: str = SOURCE_TYPE

    @property
    def id(self) -> str:
        return f"{self.path}:L{self.start}-L{self.end}"

    @property
    def searchable(self) -> str:
        return f"{self.heading}\n{self.text}"

    def source(self) -> dict:
        return {
            "id": self.id, "path": self.path, "start": self.start, "end": self.end,
            "url": self.url, "source_type": self.source_type,
        }


class Corpus:
    def __init__(self, root: Path = CORPUS):
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.urls = {path: record["url"] for path, record in sorted(manifest.items())}
        self.source_types = {path: record.get("source_type", SOURCE_TYPE) for path, record in manifest.items()}
        self.lines = {
            path: (root / "docs" / path).read_text(encoding="utf-8").splitlines()
            for path in self.urls
        }
        self.fingerprint = hashlib.sha256(
            json.dumps([self.urls, self.lines, self.source_types], sort_keys=True).encode()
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
                if line.lstrip(" ").startswith("```"):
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
                result.append(Chunk(path, start + 1, end, url, title, "\n".join(lines[start:end]),
                                    self.source_types[path]))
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
            if line.lstrip(" ").startswith("```"):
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
    encoder = get_encoder(MODEL_CACHE)
    metadata = {"encoder": ENCODER, "corpus_fingerprint": corpus.fingerprint}
    arrays = {"metadata": json.dumps(metadata)}
    for kind, entries in chunks.items():
        arrays[kind] = encoder.passages([chunk.searchable for chunk in entries])
        arrays[f"{kind}_ids"] = [chunk.id for chunk in entries]
        bm25 = BM25Okapi([tokens(chunk.searchable) for chunk in entries])
        arrays[f"{kind}_bm25"] = json.dumps(vars(bm25), ensure_ascii=False)
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        with staging.open("wb") as file:
            np.savez(file, **arrays)
        staging.replace(directory / INDEX_FILE)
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
        try:
            with np.load(directory / INDEX_FILE, allow_pickle=False) as saved:
                metadata = json.loads(saved["metadata"].item())
                self.vectors = saved[strategy]
                ids = saved[f"{strategy}_ids"].tolist()
                bm25_state = json.loads(saved[f"{strategy}_bm25"].item()) if fulltext else None
        except (FileNotFoundError, KeyError) as error:
            raise ValueError(REBUILD) from error
        if (metadata != {"encoder": ENCODER, "corpus_fingerprint": corpus.fingerprint}
                or ids != list(self.by_id) or self.vectors.shape != (len(ids), DIMENSIONS)):
            raise ValueError(f"Индекс устарел. {REBUILD}")
        self.bm25 = None
        if bm25_state is not None:
            if bm25_state["corpus_size"] != len(ids):
                raise ValueError(f"Индекс устарел. {REBUILD}")
            # Восстанавливаем статистики rank-bm25 без токенизации корпуса и пересчета IDF
            self.bm25 = BM25Okapi.__new__(BM25Okapi)
            vars(self.bm25).update(bm25_state)

    @classmethod
    def selected(cls, corpus: Corpus):
        try:
            report = json.loads(COMPARISON.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise ValueError(REBUILD) from error
        if report.get("encoder") != ENCODER or report.get("corpus_fingerprint") != corpus.fingerprint:
            raise ValueError(f"Сравнение разбиений устарело. {REBUILD}")
        return cls(corpus, report["selected"])

    def _rank(self, scores, k, *, positive_only=False):
        ranked = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[i], float(scores[i])) for i in ranked if not positive_only or scores[i] > 1e-9]

    def search_docs(self, query: str, k: int = VECTOR_K):
        if not query.strip():
            return []
        vector = get_encoder(MODEL_CACHE).query(query)
        return self._rank(self.vectors @ vector, k)

    def search_fulltext(self, query: str, k: int = 5):
        if self.bm25 is None:
            raise RuntimeError("Для этого индекса отключен полнотекстовый поиск.")
        return self._rank(self.bm25.get_scores(tokens(query)), k, positive_only=True)

    def at_lines(self, path: str, start: int, end: int) -> list[Chunk]:
        return [chunk for chunk in self.by_path.get(path, ()) if chunk.start <= end and start <= chunk.end]
