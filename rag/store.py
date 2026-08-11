"""Vector store: local sentence-transformer embeddings + FAISS index.

The embedding model is loaded lazily and cached so the (slow) first import
happens only once per process. Chunk metadata lives alongside the index in a
JSON sidecar so retrieved vectors can be traced back to their text + source.
"""
from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass

import faiss
import numpy as np

from .chunk import Chunk
from .config import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    INDEX_PATH,
    STORE_PATH,
    TOP_K,
)

_model = None
_model_lock = threading.Lock()


def _get_model():
    """Lazily load and cache the sentence-transformer model."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer

                _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed(texts: list[str]) -> np.ndarray:
    """Embed texts and L2-normalize so inner product == cosine similarity."""
    model = _get_model()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.astype("float32")


@dataclass
class Hit:
    """A retrieved chunk with its similarity score."""
    text: str
    source_id: str
    title: str
    url: str
    ordinal: int
    score: float


class VectorStore:
    """A FAISS inner-product index over normalized chunk embeddings."""

    def __init__(self) -> None:
        # IndexFlatIP + normalized vectors == exact cosine similarity search.
        self.index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self.chunks: list[dict] = []  # parallel to index rows

    # --- mutation ---
    def add_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        vectors = embed([c.text for c in chunks])
        self.index.add(vectors)
        self.chunks.extend(asdict(c) for c in chunks)
        return len(chunks)

    # --- query ---
    def search(self, query: str, k: int = TOP_K) -> list[Hit]:
        if self.index.ntotal == 0:
            return []
        qvec = embed([query])
        k = min(k, self.index.ntotal)
        scores, idxs = self.index.search(qvec, k)
        hits: list[Hit] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            meta = self.chunks[idx]
            hits.append(Hit(score=float(score), **meta))
        return hits

    # --- introspection ---
    @property
    def size(self) -> int:
        return self.index.ntotal

    def sources(self) -> list[dict]:
        """Distinct sources currently indexed, with chunk counts."""
        agg: dict[str, dict] = {}
        for c in self.chunks:
            entry = agg.setdefault(
                c["source_id"],
                {"source_id": c["source_id"], "title": c["title"], "url": c["url"], "chunks": 0},
            )
            entry["chunks"] += 1
        return list(agg.values())

    # --- persistence ---
    def save(self) -> None:
        faiss.write_index(self.index, str(INDEX_PATH))
        STORE_PATH.write_text(json.dumps(self.chunks), encoding="utf-8")

    @classmethod
    def load(cls) -> "VectorStore":
        store = cls()
        if INDEX_PATH.exists() and STORE_PATH.exists():
            store.index = faiss.read_index(str(INDEX_PATH))
            store.chunks = json.loads(STORE_PATH.read_text(encoding="utf-8"))
        return store
