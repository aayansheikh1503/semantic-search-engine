"""Embedding index with cosine-similarity search."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence
import json

import numpy as np

from .pdf_loader import Chunk

# Any function that turns a list of strings into a 2-D array of vectors.
Embedder = Callable[[Sequence[str]], np.ndarray]

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def sentence_transformer_embedder(model_name: str = DEFAULT_MODEL) -> Embedder:
    """Load a Sentence-Transformers model (downloaded on first use, ~90 MB)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def embed(texts: Sequence[str]) -> np.ndarray:
        return model.encode(list(texts), batch_size=32, show_progress_bar=False, convert_to_numpy=True)

    return embed


def _normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity, -1..1


class SearchIndex:
    """Stores chunk embeddings and returns the chunks closest to a query.

    Vectors are L2-normalised, so a dot product equals cosine similarity.
    """

    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return
        new = _normalise(self.embedder([c.text for c in chunks]))
        self.vectors = new if not self.chunks else np.vstack([self.vectors, new])
        self.chunks.extend(chunks)

    def search(self, query: str, k: int = 5, sources: set[str] | None = None) -> list[SearchResult]:
        if not self.chunks or not query.strip():
            return []
        q = _normalise(self.embedder([query]))[0]
        scores = self.vectors @ q
        order = np.argsort(-scores)
        results = []
        for i in order:
            chunk = self.chunks[i]
            if sources and chunk.source not in sources:
                continue
            results.append(SearchResult(chunk, float(scores[i])))
            if len(results) == k:
                break
        return results

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        meta = [{"text": c.text, "source": c.source, "page": c.page} for c in self.chunks]
        (folder / "chunks.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path, embedder: Embedder) -> "SearchIndex":
        folder = Path(folder)
        index = cls(embedder)
        index.vectors = np.load(folder / "vectors.npy")
        meta = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        index.chunks = [Chunk(**m) for m in meta]
        return index
