"""Knowledge-base manifest (data/sources.csv) and document download."""
from __future__ import annotations

import csv
import hashlib
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from src import config

USER_AGENT = "Mozilla/5.0 (compatible; internship-rag-project; educational use)"
REQUIRED_COLUMNS = ["doc_id", "title", "publisher", "url", "type"]


@dataclass(frozen=True)
class Source:
    doc_id: str
    title: str
    publisher: str
    url: str
    type: str  # "pdf" or "html"
    notes: str = ""

    @property
    def extension(self) -> str:
        return "pdf" if self.type == "pdf" else "html"


def read_manifest(path: Path | str = config.SOURCES_CSV) -> list[Source]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Source manifest not found: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")
        sources, seen = [], set()
        for row in reader:
            doc_id = (row["doc_id"] or "").strip()
            if not doc_id:
                continue
            if doc_id in seen:
                raise ValueError(f"Duplicate doc_id in manifest: {doc_id}")
            seen.add(doc_id)
            kind = (row["type"] or "").strip().lower()
            if kind not in ("pdf", "html"):
                raise ValueError(f"{doc_id}: type must be 'pdf' or 'html', got '{kind}'")
            sources.append(Source(doc_id, row["title"].strip(), row["publisher"].strip(),
                                  row["url"].strip(), kind, (row.get("notes") or "").strip()))
    if not sources:
        raise ValueError(f"No sources listed in {path}")
    return sources


def raw_path(source: Source, raw_dir: Path | str = config.RAW_DIR) -> Path:
    return Path(raw_dir) / f"{source.doc_id}.{source.extension}"


def _download(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (https URLs from our own manifest)
        return resp.read()


def fetch_sources(sources: list[Source], raw_dir: Path | str = config.RAW_DIR,
                  force: bool = False, timeout: float = 60.0) -> list[dict]:
    """Download every source into raw_dir. Never raises for a single failure; returns a log."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    log = []
    for s in sources:
        dest = raw_path(s, raw_dir)
        row = {"doc_id": s.doc_id, "url": s.url, "path": str(dest), "status": "", "bytes": 0, "sha256": "",
               "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "error": ""}
        if dest.exists() and not force:
            data = dest.read_bytes()
            row.update(status="cached", bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            log.append(row)
            continue
        try:
            data = _download(s.url, timeout)
            if s.type == "pdf" and not data.lstrip().startswith(b"%PDF"):
                raise ValueError("downloaded file is not a PDF (blocked or redirected page?)")
            if not data.strip():
                raise ValueError("empty response")
            dest.write_bytes(data)
            row.update(status="downloaded", bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        except (urllib.error.URLError, OSError, ValueError, TimeoutError) as exc:
            row.update(status="failed", error=str(exc)[:200])
        log.append(row)
    return log


def write_fetch_log(log: list[dict], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["doc_id", "url", "status", "bytes", "sha256", "retrieved_at", "error"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(log)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Download the knowledge-base documents listed in data/sources.csv")
    ap.add_argument("--force", action="store_true", help="re-download even if the file exists")
    args = ap.parse_args()
    log = fetch_sources(read_manifest(), force=args.force)
    write_fetch_log(log, config.RESULTS_DIR / "fetch_log.csv")
    for r in log:
        print(f"{r['status']:<10} {r['doc_id']:<36} {r['bytes']:>10,} bytes {r['error']}")
    failed = [r for r in log if r["status"] == "failed"]
    if failed:
        print(f"\n{len(failed)} download(s) failed. Open the URL in a browser, save the file as data/raw/<doc_id>.<pdf|html>, "
              "then run: python -m src.build_index")
    return 1 if len(failed) == len(log) else 0


if __name__ == "__main__":
    raise SystemExit(main())
