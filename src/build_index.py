"""Build the knowledge-base index from the downloaded documents.

Run:  python -m src.build_index
Writes: index/ (FAISS + chunks), results/kb_stats.json, results/kb_sources.csv
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

from src import config
from src.chunking import chunk_pages
from src.embeddings import Embedder
from src.index import VectorIndex
from src.ingest import load_document
from src.sources import Source, raw_path, read_manifest


def build(sources: list[Source], embedder: Embedder, raw_dir: Path | str = config.RAW_DIR,
          index_dir: Path | str = config.INDEX_DIR, results_dir: Path | str = config.RESULTS_DIR,
          max_chars: int = config.CHUNK_CHARS, overlap: int = config.CHUNK_OVERLAP) -> dict:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    all_chunks, per_doc, skipped = [], [], []
    for s in sources:
        path = raw_path(s, raw_dir)
        try:
            pages = load_document(path, s)
        except (FileNotFoundError, ValueError) as exc:
            skipped.append({"doc_id": s.doc_id, "reason": str(exc)})
            print(f"[skip] {s.doc_id}: {exc}")
            continue
        chunks = chunk_pages(pages, max_chars, overlap)
        all_chunks.extend(chunks)
        per_doc.append({"doc_id": s.doc_id, "title": s.title, "publisher": s.publisher, "url": s.url, "type": s.type,
                        "pages": len(pages), "chunks": len(chunks), "characters": sum(len(p.text) for p in pages)})
        print(f"[ok]   {s.doc_id}: {len(pages)} page(s), {len(chunks)} chunks")
    if not all_chunks:
        raise RuntimeError("Nothing was indexed. Run `python -m src.fetch_sources` first, or put the files in data/raw/.")

    index = VectorIndex.build(all_chunks, embedder, {"chunk_chars": max_chars, "chunk_overlap": overlap,
                                                      "documents": [d["doc_id"] for d in per_doc]})
    index.save(index_dir)
    lengths = [len(c.text) for c in all_chunks]
    stats = {"documents_indexed": len(per_doc), "documents_skipped": skipped, "total_chunks": len(all_chunks),
             "embedding_model": embedder.name, "embedding_dim": index.meta["dim"], "chunk_chars": max_chars,
             "chunk_overlap": overlap, "avg_chunk_chars": round(statistics.mean(lengths), 1),
             "min_chunk_chars": min(lengths), "max_chunk_chars": max(lengths), "built_at": index.meta["built_at"]}
    (results_dir / "kb_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    with (results_dir / "kb_sources.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_doc[0].keys()))
        w.writeheader()
        w.writerows(per_doc)
    return stats


def main() -> int:
    from src.embeddings import FastEmbedder

    print(f"Loading embedding model {config.EMBED_MODEL} (first run downloads it)...")
    stats = build(read_manifest(), FastEmbedder())
    print(json.dumps({k: v for k, v in stats.items() if k != "documents_skipped"}, indent=2))
    if stats["documents_skipped"]:
        print(f"\n{len(stats['documents_skipped'])} document(s) were skipped. See messages above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
