"""Step 2 of RAG: find the chunks that best match a question.

Two searches run and their rankings are merged:
  - vector search finds the same MEANING ("bigger by a fifth" ~ "20% increase")
  - BM25 finds the same WORDS ("discriminant" -> the discriminant section)
"""
import json
import math
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import Chunk

STOPWORDS = set("a an and are as at be by can do does find for from get has have how i if in is it "
                "its my of on or that the this to was what when which who why will with you".split())


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    # Tiny stemmer: "triangles" and "triangle" should match.
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in STOPWORDS]


class BM25:
    """Keyword scoring. A rare word counts more; repeats help less and less;
    long chunks get no unfair advantage."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(d)) for d in docs]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_len = sum(self.lengths) / max(len(docs), 1) or 1
        seen_in = Counter(w for c in self.counts for w in c)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - df + 0.5) / (df + 0.5)) for w, df in seen_in.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.counts))
        for w in tokenize(query):
            for i, c in enumerate(self.counts):
                if tf := c[w]:
                    norm = 1 - self.b + self.b * self.lengths[i] / self.avg_len
                    out[i] += self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return out


def normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: each list gives a chunk 1/(k + rank) points.
    It uses ranks because BM25 and cosine scores are on different scales."""
    points: Counter = Counter()
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            points[idx] += 1 / (k + rank)
    return [idx for idx, _ in points.most_common()]


class Index:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embed_model: str):
        self.chunks = chunks
        self.vectors = normalize(vectors)
        self.embed_model = embed_model
        self.bm25 = BM25([f"{c.title} {c.text}" for c in chunks])

    def rank_vector(self, query_vector: np.ndarray, n: int = 20) -> list[int]:
        # For unit-length vectors, cosine similarity is just the dot product.
        sims = self.vectors @ normalize(query_vector)
        return [int(i) for i in np.argsort(-sims)[:n]]

    def rank_keyword(self, query: str, n: int = 20) -> list[int]:
        s = self.bm25.scores(query)
        return [int(i) for i in np.argsort(-s, kind="stable")[:n] if s[i] > 0]

    def search(self, query: str, query_vector: np.ndarray, top_k: int) -> list[Chunk]:
        merged = rrf([self.rank_vector(query_vector), self.rank_keyword(query)])
        return [self.chunks[i] for i in merged[:top_k]]

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        (folder / "chunks.json").write_text(json.dumps(
            {"embed_model": self.embed_model, "chunks": [asdict(c) for c in self.chunks]},
            ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path, embed_model: str, dims: int) -> "Index":
        if not (folder / "chunks.json").exists():
            raise RuntimeError("No search index yet. Run: python -m app.ingest")
        meta = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        vectors = np.load(folder / "vectors.npy")
        # Vectors from different models can't be compared, so refuse a mismatch.
        if meta["embed_model"] != embed_model or vectors.shape[1] != dims:
            raise RuntimeError("Embedding settings changed. Run: python -m app.ingest")
        return cls([Chunk(**c) for c in meta["chunks"]], vectors, embed_model)
