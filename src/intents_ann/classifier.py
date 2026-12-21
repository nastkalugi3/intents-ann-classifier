"""Intent prediction from nearest training examples (kNN over a vector index).

The decision rules work on the output of an index search - ``(sims, ids)`` of
the k nearest training questions - so they are independent of the encoder and
of the index type and can be tuned without re-encoding anything.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .embeddings import ENCODERS, EncoderSpec, SentenceEncoder
from .index import VectorIndex

STRATEGIES = ("top1", "vote", "weighted")


def class_scores(
    sims: np.ndarray,
    ids: np.ndarray,
    train_labels: np.ndarray,
    n_classes: int,
    strategy: str = "weighted",
    k: int | None = None,
    temperature: float = 0.05,
) -> np.ndarray:
    """Aggregate neighbours into an ``(n_queries, n_classes)`` score matrix.

    Strategies:
        * ``top1``     - the class of the single nearest example;
        * ``vote``     - majority vote among the top-k (ties go to the class with
          the larger summed similarity, via a tiny tie-break term);
        * ``weighted`` - softmax-style vote: each neighbour adds
          ``exp((sim - sim_max) / T)``, so close neighbours dominate and far ones
          barely count. Small T -> behaves like top1, large T -> like vote.

    Rows are normalised to sum to 1, so a row max can serve as confidence.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}, expected one of {STRATEGIES}")
    k = ids.shape[1] if k is None else min(k, ids.shape[1])
    if strategy == "top1":
        k = 1
    sims, ids = sims[:, :k], ids[:, :k]
    valid = ids >= 0  # faiss pads with -1 when it finds fewer than k neighbours
    labels = train_labels[np.where(valid, ids, 0)]

    if strategy == "weighted":
        weights = np.exp((sims - sims[:, :1]) / temperature)
    else:  # top1 / vote: one vote each, similarity only breaks ties
        weights = 1.0 + 1e-6 * sims
    weights = np.where(valid, weights, 0.0)

    scores = np.zeros((len(ids), n_classes), dtype=np.float64)
    rows = np.repeat(np.arange(len(ids)), k)
    np.add.at(scores, (rows, labels.ravel()), weights.ravel())
    return scores / scores.sum(1, keepdims=True).clip(min=1e-12)


class IntentClassifier:
    """End-to-end classifier: encoder -> HNSW index -> kNN decision rule.

    Example:
        >>> clf = IntentClassifier(ENCODERS["multilingual-e5-base"]).fit(texts, labels)
        >>> clf.predict(["где расписание группы"])
    """

    def __init__(
        self,
        spec: EncoderSpec,
        strategy: str = "weighted",
        k: int = 10,
        temperature: float = 0.05,
        index_kind: str = "hnsw",
        ef_search: int = 64,
    ):
        self.spec = spec
        self.strategy, self.k, self.temperature = strategy, k, temperature
        self.index_kind, self.ef_search = index_kind, ef_search
        self.encoder: SentenceEncoder | None = None
        self.index: VectorIndex | None = None
        self.classes_: np.ndarray | None = None
        self.train_y_: np.ndarray | None = None
        self.train_texts_: list[str] = []

    # ---- building --------------------------------------------------------
    def _get_encoder(self) -> SentenceEncoder:
        if self.encoder is None:
            self.encoder = SentenceEncoder(self.spec)
        return self.encoder

    def fit(self, texts: list[str], labels: list[str], embeddings: np.ndarray | None = None):
        """Encode training texts (unless ``embeddings`` are given) and build the index."""
        emb = self._get_encoder().encode(list(texts)) if embeddings is None else embeddings
        self.classes_, self.train_y_ = np.unique(np.asarray(labels), return_inverse=True)
        self.train_texts_ = list(texts)
        self.index = VectorIndex(emb.shape[1], kind=self.index_kind, ef_search=self.ef_search)
        self.index.add(emb)
        return self

    # ---- inference -------------------------------------------------------
    def neighbors(self, texts: list[str] | None = None, embeddings: np.ndarray | None = None):
        """Search the index; returns ``(sims, ids)`` for the configured k."""
        q = self._get_encoder().encode(list(texts)) if embeddings is None else embeddings
        return self.index.search(q, self.k)

    def predict_proba(self, texts=None, embeddings=None) -> np.ndarray:
        """Normalised class scores, columns ordered as ``classes_``."""
        sims, ids = self.neighbors(texts, embeddings)
        return class_scores(
            sims, ids, self.train_y_, len(self.classes_), self.strategy, self.k, self.temperature
        )

    def predict(self, texts=None, embeddings=None, threshold: float | None = None) -> np.ndarray:
        """Predict labels; with ``threshold`` low-confidence answers become ``None``.

        A ``None`` means "not sure - hand over to an operator" (see the
        accuracy/coverage analysis in the report).
        """
        proba = self.predict_proba(texts, embeddings)
        pred = self.classes_[proba.argmax(1)].astype(object)
        if threshold is not None:
            pred[proba.max(1) < threshold] = None
        return pred

    def explain(self, text: str, n: int = 5) -> list[tuple[str, str, float]]:
        """Nearest training questions for one query: ``(text, label, cosine)``."""
        sims, ids = self.neighbors([text])
        return [
            (self.train_texts_[i], str(self.classes_[self.train_y_[i]]), float(s))
            for s, i in zip(sims[0][:n], ids[0][:n], strict=True)
        ]

    # ---- persistence -----------------------------------------------------
    def save(self, directory: str | Path) -> None:
        """Save index + labels + settings (the encoder is re-downloaded by name)."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.index.save(d / "index.faiss")
        np.save(d / "train_y.npy", self.train_y_)
        meta = {
            "model": self.spec.short,
            "strategy": self.strategy,
            "k": self.k,
            "temperature": self.temperature,
            "ef_search": self.ef_search,
            "classes": self.classes_.tolist(),
            "train_texts": self.train_texts_,
        }
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> IntentClassifier:
        """Inverse of :meth:`save`."""
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        obj = cls(
            ENCODERS[meta["model"]],
            meta["strategy"],
            meta["k"],
            meta["temperature"],
            ef_search=meta["ef_search"],
        )
        obj.index = VectorIndex.load(d / "index.faiss")
        obj.index.set_ef_search(meta["ef_search"])
        obj.train_y_ = np.load(d / "train_y.npy")
        obj.classes_ = np.asarray(meta["classes"])
        obj.train_texts_ = meta["train_texts"]
        return obj
