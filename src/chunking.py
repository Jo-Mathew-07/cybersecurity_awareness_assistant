"""Sentence-aware chunking with overlap; every chunk keeps its source metadata."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from src import config
from src.ingest import PageText

_SENT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    url: str
    page: int | None
    ordinal: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)

    @property
    def locator(self) -> str:
        return f"p. {self.page}" if self.page is not None else "web page"


def split_text(text: str, max_chars: int = config.CHUNK_CHARS, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Split text into chunks of at most ~max_chars, carrying `overlap` characters of context forward."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap must be >= 0 and smaller than max_chars")
    text = text.strip()
    if not text:
        return []

    sentences: list[str] = []
    for part in _SENT.split(text):
        part = " ".join(part.split())
        while len(part) > max_chars:  # hard-split very long "sentences"
            cut = part.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            sentences.append(part[:cut].strip())
            part = part[cut:].strip()
        if part:
            sentences.append(part)

    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for sent in sentences:
        if current and length + len(sent) + 1 > max_chars:
            chunks.append(" ".join(current))
            tail: list[str] = []
            tail_len = 0
            for s in reversed(current):  # overlap: reuse the last sentences
                if tail_len + len(s) + 1 > overlap:
                    break
                tail.insert(0, s)
                tail_len += len(s) + 1
            current, length = tail, tail_len
        current.append(sent)
        length += len(sent) + 1
    if current:
        last = " ".join(current)
        if not chunks or last != chunks[-1]:
            chunks.append(last)
    return chunks


def chunk_pages(pages: list[PageText], max_chars: int = config.CHUNK_CHARS,
                overlap: int = config.CHUNK_OVERLAP) -> list[Chunk]:
    out: list[Chunk] = []
    counters: dict[str, int] = {}
    for p in pages:
        for piece in split_text(p.text, max_chars, overlap):
            n = counters.get(p.doc_id, 0)
            counters[p.doc_id] = n + 1
            out.append(Chunk(f"{p.doc_id}#{n}", p.doc_id, p.title, p.url, p.page, n, piece))
    return out
