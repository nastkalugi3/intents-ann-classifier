"""Vector search indexes: exact (brute force) and approximate (faiss HNSW)."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


class VectorIndex:
    """Thin wrapper over a faiss index with cosine similarity on unit vectors.

    Args:
        dim: vector size.
        kind: ``"hnsw"`` - approximate graph index (HNSW), the main option;
            ``"flat"`` - exact brute-force search, used as ground truth.
        m: HNSW graph degree; larger = more accurate and more memory.
        ef_construction / ef_search: HNSW beam widths at build / query time;
            ``ef_search`` is the main speed-vs-recall knob.
    """

    def __init__(
        self,
        dim: int,
        kind: str = "hnsw",
        m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
    ):
        if kind == "hnsw":
            self.index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = ef_construction
            self.index.hnsw.efSearch = ef_search
        elif kind == "flat":
            self.index = faiss.IndexFlatIP(dim)
        else:
            raise ValueError(f"unknown index kind: {kind}")
        self.kind = kind

    @property
    def ntotal(self) -> int:
        """Number of stored vectors."""
        return self.index.ntotal

    def set_ef_search(self, ef: int) -> None:
        """Change the HNSW query beam width (no-op for the exact index)."""
        if self.kind == "hnsw":
            self.index.hnsw.efSearch = ef

    def add(self, vectors: np.ndarray) -> None:
        """Add unit-normalised vectors; their ids are positions 0..n-1."""
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(similarities, ids)``, both ``(n_queries, k)``, best first."""
        sims, ids = self.index.search(np.ascontiguousarray(queries, dtype=np.float32), k)
        return sims, ids

    def save(self, path: str | Path) -> None:
        """Write the index to disk."""
        faiss.write_index(self.index, str(path))

    @classmethod
    def load(cls, path: str | Path) -> VectorIndex:
        """Read an index written by :meth:`save`."""
        obj = cls.__new__(cls)
        obj.index = faiss.read_index(str(path))
        obj.kind = "hnsw" if isinstance(obj.index, faiss.IndexHNSW) else "flat"
        return obj


def recall_at_k(approx_ids: np.ndarray, exact_ids: np.ndarray) -> float:
    """Share of the exact top-k neighbours that the approximate search found."""
    k = exact_ids.shape[1]
    hits = sum(len(set(a[:k]) & set(e)) for a, e in zip(approx_ids, exact_ids, strict=True))
    return hits / exact_ids.size
