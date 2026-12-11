"""FAISS vector index with chunk metadata, saved to / loaded from INDEX_DIR."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

from src import config
from src.chunking import Chunk
from src.embeddings import Embedder


class IndexError_(RuntimeError):
    """Raised when the index is missing or does not match the embedding model."""


class VectorIndex:
    def __init__(self, index: "faiss.Index", chunks: list[Chunk], meta: dict):
        self.index = index
        self.chunks = chunks
        self.meta = meta

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder, extra_meta: dict | None = None) -> "VectorIndex":
        if not chunks:
            raise ValueError("No chunks to index")
        vectors = embedder.embed_documents([c.text for c in chunks])
        index = faiss.IndexFlatIP(vectors.shape[1])  # inner product on normalised vectors = cosine similarity
        index.add(vectors)
        meta = {"embed_model": embedder.name, "dim": int(vectors.shape[1]), "n_chunks": len(chunks),
                "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
        meta.update(extra_meta or {})
        return cls(index, chunks, meta)

    def search(self, query_vec: np.ndarray, k: int = config.TOP_K) -> list[tuple[Chunk, float]]:
        if k <= 0:
            raise ValueError("k must be positive")
        q = np.asarray(query_vec, dtype="float32").reshape(1, -1)
        if q.shape[1] != self.index.d:
            raise IndexError_(f"Query dimension {q.shape[1]} != index dimension {self.index.d}. Rebuild the index.")
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]

    def save(self, directory: Path | str = config.INDEX_DIR) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / "faiss.index"))
        with (d / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        (d / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
        return d

    @classmethod
    def load(cls, directory: Path | str = config.INDEX_DIR) -> "VectorIndex":
        d = Path(directory)
        files = [d / "faiss.index", d / "chunks.jsonl", d / "meta.json"]
        if not all(p.exists() for p in files):
            raise IndexError_(f"No index found in {d}. Run: python -m src.build_index")
        index = faiss.read_index(str(files[0]))
        chunks = [Chunk.from_dict(json.loads(line)) for line in files[1].read_text(encoding="utf-8").splitlines() if line.strip()]
        meta = json.loads(files[2].read_text(encoding="utf-8"))
        if index.ntotal != len(chunks):
            raise IndexError_("Index and chunk file are out of sync. Rebuild the index.")
        return cls(index, chunks, meta)

    @property
    def doc_ids(self) -> list[str]:
        return sorted({c.doc_id for c in self.chunks})
