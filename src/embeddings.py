"""Embedding models. Real runs use FastEmbed (ONNX, CPU, no PyTorch). Tests use a hashing embedder."""
from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

from src import config


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype="float32")
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.clip(norms, 1e-12, None)


class FastEmbedder:
    """Local ONNX embedding model via fastembed. Downloads the model once into MODEL_CACHE_DIR."""

    def __init__(self, model_name: str = config.EMBED_MODEL, cache_dir=config.MODEL_CACHE_DIR):
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("fastembed is not installed. Run: pip install -r requirements.txt") from exc
        self.name = model_name
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))
        self.dim = int(len(next(iter(self._model.embed(["dimension probe"])))))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        return _normalize(np.vstack(list(self._model.embed(texts, batch_size=32))))

    def embed_query(self, text: str) -> np.ndarray:
        query_embed = getattr(self._model, "query_embed", None)
        gen = query_embed(text) if query_embed else self._model.embed([text])
        return _normalize(np.vstack(list(gen)))[0]


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder. FOR TESTS / OFFLINE SMOKE RUNS ONLY, not for reported results."""

    def __init__(self, dim: int = 512):
        self.name = f"hashing-{dim}"
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype="float32")
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        return _normalize(np.vstack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._vec(text)[None, :])[0]
