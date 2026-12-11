"""Document ingestion: PDF and HTML to per-page text with source metadata."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from src.sources import Source

_WS = re.compile(r"[ \t\r\f\v]+")
_BLANKS = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class PageText:
    doc_id: str
    title: str
    url: str
    page: int | None  # 1-based page for PDFs, None for HTML
    text: str


def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = _WS.sub(" ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return _BLANKS.sub("\n\n", text).strip()


def load_pdf(path: Path, source: Source) -> list[PageText]:
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"{path.name} is encrypted and cannot be read") from exc
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:  # noqa: BLE001 - one bad page must not stop ingestion
            raw = ""
        text = clean_text(raw)
        if text:
            pages.append(PageText(source.doc_id, source.title, source.url, i, text))
    return pages


def load_html(path: Path, source: Source) -> list[PageText]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "form", "svg", "iframe"]):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    text = clean_text(root.get_text(separator="\n"))
    return [PageText(source.doc_id, source.title, source.url, None, text)] if text else []


def load_document(path: Path | str, source: Source) -> list[PageText]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")
    pages = load_pdf(path, source) if source.type == "pdf" else load_html(path, source)
    if not pages:
        raise ValueError(f"No extractable text in {path.name} (scanned PDF or empty page?)")
    return pages
