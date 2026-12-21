"""Sentence embeddings from Hugging Face encoder models (BERT-like)."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EncoderSpec:
    """How to turn a Hugging Face checkpoint into a sentence encoder.

    Attributes:
        name: Hugging Face model id.
        pooling: ``"mean"`` (mask-aware average of tokens) or ``"cls"``.
        prefix: text prepended to every input; E5 models are trained with
            ``"query: "`` and lose quality without it.
    """

    name: str
    pooling: str = "mean"
    prefix: str = ""

    @property
    def short(self) -> str:
        """Model name without the organisation part, for tables and file names."""
        return self.name.split("/")[-1]


# Candidates compared in the experiments. rubert-tiny2 uses CLS pooling as its
# author recommends; the sentence-transformers and E5 models use mean pooling.
ENCODERS: dict[str, EncoderSpec] = {
    s.short: s
    for s in [
        EncoderSpec("cointegrated/rubert-tiny2", pooling="cls"),
        EncoderSpec("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
        EncoderSpec("sentence-transformers/paraphrase-xlm-r-multilingual-v1"),
        EncoderSpec("intfloat/multilingual-e5-base", prefix="query: "),
    ]
}


def mean_pooling(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Average token vectors, ignoring padding (same as in the lecture)."""
    mask = attention_mask.unsqueeze(-1).to(token_embeddings.dtype)
    return (token_embeddings * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


class SentenceEncoder:
    """Batch encoder returning L2-normalised float32 vectors.

    Normalisation makes inner product equal to cosine similarity, so the same
    vectors work with ``faiss.METRIC_INNER_PRODUCT`` indexes.
    """

    def __init__(self, spec: EncoderSpec, device: str = "cpu", max_length: int = 64):
        self.spec = spec
        self.device = device
        self.max_length = max_length  # questions are 4 words on average
        self.tokenizer = AutoTokenizer.from_pretrained(spec.name)
        self.model = AutoModel.from_pretrained(spec.name).to(device).eval()

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        """Encode ``texts`` into an ``(n, dim)`` float32 array with unit rows."""
        out = []
        for start in range(0, len(texts), batch_size):
            batch = [self.spec.prefix + t for t in texts[start : start + batch_size]]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**enc).last_hidden_state
            if self.spec.pooling == "cls":
                vec = hidden[:, 0]
            else:
                vec = mean_pooling(hidden, enc["attention_mask"])
            out.append(torch.nn.functional.normalize(vec, dim=-1).cpu().numpy())
        return np.vstack(out).astype(np.float32)


def cached_encode(
    spec: EncoderSpec, texts: list[str], cache_dir: str | Path, encoder: SentenceEncoder | None = None
) -> np.ndarray:
    """Encode with an on-disk cache keyed by model name and the exact texts."""
    key = hashlib.sha1(("\n".join(texts) + spec.name + spec.prefix + spec.pooling).encode()).hexdigest()[:12]
    path = Path(cache_dir) / f"{spec.short}_{key}.npy"
    if path.exists():
        return np.load(path)
    encoder = encoder or SentenceEncoder(spec)
    emb = encoder.encode(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    logger.info("saved %s %s", path.name, emb.shape)
    return emb
