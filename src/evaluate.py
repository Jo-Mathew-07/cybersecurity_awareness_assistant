"""Evaluate the RAG system on eval/questions.csv using REAL runs (no invented numbers).

Run:
    python -m src.evaluate                    # full run: retrieval + Gemini answers (uses API quota)
    python -m src.evaluate --retrieval-only   # retrieval metrics + threshold sweep, no LLM calls
    python -m src.evaluate --limit 5          # quick trial

Writes (in results/): eval_results.csv, eval_results.jsonl, eval_summary.json, threshold_sweep.csv,
retrieval_scores.png and manual_review.csv (fill the yes/no columns by hand; your labels are preserved on re-runs).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.llm import LLMError
from src.rag import RAGPipeline, RAGResult

REQUIRED = ["id", "question", "type"]
REVIEW_FIELDS = ["id", "type", "question", "answer", "cited", "answer_supported", "citation_correct", "notes"]


def load_questions(path: Path | str = config.EVAL_QUESTIONS) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Question file not found: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")
        rows = [{k: (v or "").strip() for k, v in r.items()} for r in reader if (r.get("question") or "").strip()]
    seen = set()
    for r in rows:
        if r["type"] not in ("answerable", "unanswerable"):
            raise ValueError(f"{r['id']}: type must be 'answerable' or 'unanswerable', got '{r['type']}'")
        if r["id"] in seen:
            raise ValueError(f"Duplicate question id: {r['id']}")
        seen.add(r["id"])
        if r["type"] == "answerable" and not r.get("expected_source"):
            raise ValueError(f"{r['id']}: answerable questions need expected_source")
    if len(rows) < 15:
        print(f"[warn] only {len(rows)} questions; the assignment requires at least 15")
    return rows


def _pages(value: str) -> set[int]:
    return {int(p) for p in value.replace(";", ",").split(",") if p.strip().isdigit()}


def score_question(q: dict, res: RAGResult) -> dict:
    """Per-question automatic metrics."""
    retrieved_docs = [c.doc_id for c, _ in res.retrieved]
    exp = q.get("expected_source", "")
    answerable = q["type"] == "answerable"
    row = {"id": q["id"], "type": q["type"], "question": q["question"], "expected_source": exp,
           "expected_page": q.get("expected_page", ""), "verified": q.get("verified", ""),
           "top_score": round(res.top_score, 4), "retrieved_docs": ";".join(dict.fromkeys(retrieved_docs)),
           "abstained": res.abstained, "abstain_reason": res.abstain_reason or "", "error": res.error or "",
           "cited_docs": ";".join(res.cited_doc_ids), "n_citations": len(res.citations),
           "invalid_citations": ";".join(str(n) for n in res.invalid_citations),
           "latency_s": round(res.latency_s, 2), "answer": res.answer}
    if answerable:
        rank = next((i for i, d in enumerate(retrieved_docs, 1) if d == exp), None)
        row["hit_doc"] = rank is not None
        row["rank_doc"] = rank or ""
        pages = _pages(q.get("expected_page", ""))
        if pages:
            row["hit_page"] = any(c.doc_id == exp and c.page in pages for c, _ in res.retrieved)
        else:
            row["hit_page"] = ""
        row["citation_source_match"] = (exp in res.cited_doc_ids) if (not res.abstained and not res.error) else ""
    else:
        row.update(hit_doc="", rank_doc="", hit_page="", citation_source_match="")
    return row


def summarize(rows: list[dict], review: dict[str, dict] | None = None, llm_used: bool = True) -> dict:
    ok = [r for r in rows if not r["error"]]
    ans = [r for r in ok if r["type"] == "answerable"]
    una = [r for r in ok if r["type"] == "unanswerable"]
    out: dict = {"questions_total": len(rows), "answerable": len([r for r in rows if r["type"] == "answerable"]),
                 "unanswerable": len([r for r in rows if r["type"] == "unanswerable"]),
                 "errors": len(rows) - len(ok), "llm_used": llm_used,
                 "verified_answerable": len([r for r in rows if r["type"] == "answerable" and r["verified"].lower() == "yes"])}

    def rate(num: int, den: int):
        return round(num / den, 4) if den else None

    out["retrieval_hit_at_k_doc"] = rate(sum(1 for r in ans if r["hit_doc"]), len(ans))
    ranks = [1 / r["rank_doc"] for r in ans if r["rank_doc"] != ""]
    out["retrieval_mrr_doc"] = round(sum(ranks) / len(ans), 4) if ans else None
    page_rows = [r for r in ans if r["hit_page"] != ""]
    out["retrieval_hit_at_k_page"] = rate(sum(1 for r in page_rows if r["hit_page"]), len(page_rows))
    out["page_level_questions"] = len(page_rows)
    out["answered_rate_answerable"] = rate(sum(1 for r in ans if not r["abstained"]), len(ans))
    out["wrong_abstention_rate"] = rate(sum(1 for r in ans if r["abstained"]), len(ans))
    out["abstention_accuracy_unanswerable"] = rate(sum(1 for r in una if r["abstained"]), len(una))
    out["false_answer_rate_unanswerable"] = rate(sum(1 for r in una if not r["abstained"]), len(una))
    out["decision_accuracy"] = rate(sum(1 for r in ans if not r["abstained"]) + sum(1 for r in una if r["abstained"]), len(ok))
    out["abstained_by_retrieval_threshold"] = sum(1 for r in ok if r["abstain_reason"] == "low_retrieval_score")
    out["abstained_by_llm"] = sum(1 for r in ok if r["abstain_reason"] == "llm_insufficient_evidence")
    if llm_used:
        answered = [r for r in ans if not r["abstained"]]
        out["citation_source_match_rate"] = rate(sum(1 for r in answered if r["citation_source_match"] is True), len(answered))
        all_answered = [r for r in ok if not r["abstained"]]
        out["answers_with_valid_citation_rate"] = rate(
            sum(1 for r in all_answered if r["n_citations"] > 0 and not r["invalid_citations"]), len(all_answered))
    lat = [r["latency_s"] for r in ok if r["latency_s"]]
    out["mean_latency_s"] = round(statistics.mean(lat), 2) if lat else None
    top_a = [r["top_score"] for r in ans]
    top_u = [r["top_score"] for r in una]
    out["top_score_answerable_mean"] = round(statistics.mean(top_a), 4) if top_a else None
    out["top_score_unanswerable_mean"] = round(statistics.mean(top_u), 4) if top_u else None

    if review:
        labelled = [v for v in review.values() if v.get("answer_supported") in ("yes", "no", "partial")]
        cit = [v for v in review.values() if v.get("citation_correct") in ("yes", "no")]
        out["manual_reviewed_answers"] = len(labelled)
        out["manual_answer_supported_yes"] = rate(sum(1 for v in labelled if v["answer_supported"] == "yes"), len(labelled))
        out["manual_citation_correct_yes"] = rate(sum(1 for v in cit if v["citation_correct"] == "yes"), len(cit))
        out["manual_citation_reviewed"] = len(cit)
    return out


def threshold_sweep(rows: list[dict], thresholds=None) -> list[dict]:
    """What would retrieval-only abstention do at each MIN_SCORE? Uses the recorded top-1 scores."""
    thresholds = thresholds or [round(0.30 + 0.05 * i, 2) for i in range(0, 11)]
    ans = [r["top_score"] for r in rows if r["type"] == "answerable" and not r["error"]]
    una = [r["top_score"] for r in rows if r["type"] == "unanswerable" and not r["error"]]
    out = []
    for t in thresholds:
        out.append({"threshold": t,
                    "answerable_kept": round(sum(1 for s in ans if s >= t) / len(ans), 4) if ans else "",
                    "unanswerable_rejected": round(sum(1 for s in una if s < t) / len(una), 4) if una else ""})
    return out


def plot_scores(rows: list[dict], path: Path, threshold: float) -> None:
    ans = [r["top_score"] for r in rows if r["type"] == "answerable" and not r["error"]]
    una = [r["top_score"] for r in rows if r["type"] == "unanswerable" and not r["error"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(ans, [1] * len(ans), label="Answerable", color="#4C72B0", alpha=0.7)
    ax.scatter(una, [0] * len(una), label="Unanswerable", color="#C44E52", alpha=0.7)
    ax.axvline(threshold, ls="--", c="grey", label=f"MIN_SCORE={threshold:.2f}")
    ax.set_yticks([0, 1], ["Unanswerable", "Answerable"])
    ax.set_xlabel("Top-1 retrieval similarity (cosine)")
    ax.set_title("Best-passage similarity per evaluation question")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_review(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def write_review(path: Path, rows: list[dict]) -> None:
    """Create/refresh the manual review sheet but never overwrite labels you already typed."""
    old = load_review(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
        w.writeheader()
        for r in rows:
            if r["abstained"] or r["error"]:
                continue
            prev = old.get(r["id"], {})
            w.writerow({"id": r["id"], "type": r["type"], "question": r["question"], "answer": r["answer"],
                        "cited": r["cited_docs"], "answer_supported": prev.get("answer_supported", ""),
                        "citation_correct": prev.get("citation_correct", ""), "notes": prev.get("notes", "")})


def run(pipeline: RAGPipeline, questions: list[dict], results_dir: Path | str = config.RESULTS_DIR,
        use_llm: bool = True, progress=print) -> dict:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    rows, full = [], []
    for i, q in enumerate(questions, 1):
        try:
            res = pipeline.answer(q["question"], use_llm=use_llm)
        except LLMError as exc:
            retrieved = pipeline.retrieve(q["question"])
            res = RAGResult(q["question"], "", False, retrieved=retrieved,
                            top_score=retrieved[0][1] if retrieved else 0.0, error=str(exc)[:200])
        row = score_question(q, res)
        rows.append(row)
        full.append({**row, "retrieved": [{"doc_id": c.doc_id, "page": c.page, "score": round(s, 4), "text": c.text}
                                          for c, s in res.retrieved]})
        progress(f"[{i}/{len(questions)}] {q['id']} {q['type']:<12} top={res.top_score:.2f} "
                 f"{'ABSTAIN(' + (res.abstain_reason or '') + ')' if res.abstained else ('ERROR' if res.error else 'answered')}")

    fields = list(rows[0].keys())
    with (results_dir / "eval_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with (results_dir / "eval_results.jsonl").open("w", encoding="utf-8") as f:
        for r in full:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    sweep = threshold_sweep(rows)
    with (results_dir / "threshold_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["threshold", "answerable_kept", "unanswerable_rejected"])
        w.writeheader()
        w.writerows(sweep)
    plot_scores(rows, results_dir / "retrieval_scores.png", pipeline.min_score)
    if use_llm:
        write_review(results_dir / "manual_review.csv", rows)
    summary = summarize(rows, load_review(results_dir / "manual_review.csv") if use_llm else None, use_llm)
    summary.update({"min_score": pipeline.min_score, "top_k": pipeline.top_k, "llm_model": getattr(pipeline.llm, "model", "") if use_llm else "",
                    "embedding_model": pipeline.embedder.name})
    (results_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    from src.embeddings import FastEmbedder
    from src.index import VectorIndex
    from src.llm import GeminiLLM

    ap = argparse.ArgumentParser(description="Evaluate the RAG system")
    ap.add_argument("--retrieval-only", action="store_true", help="skip LLM calls")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions")
    ap.add_argument("--min-score", type=float, default=config.MIN_SCORE)
    ap.add_argument("--top-k", type=int, default=config.TOP_K)
    args = ap.parse_args()

    questions = load_questions()
    if args.limit:
        questions = questions[: args.limit]
    pipeline = RAGPipeline(VectorIndex.load(), FastEmbedder(), None if args.retrieval_only else GeminiLLM(),
                           top_k=args.top_k, min_score=args.min_score)
    unverified = [q["id"] for q in questions if q["type"] == "answerable" and q.get("verified", "").lower() != "yes"]
    if unverified:
        print(f"[warn] {len(unverified)} answerable question(s) are not marked verified=yes in {config.EVAL_QUESTIONS.name}: "
              f"{', '.join(unverified[:6])}{'...' if len(unverified) > 6 else ''}\n       Check each against the source and set expected_page / verified before reporting results.")
    summary = run(pipeline, questions, use_llm=not args.retrieval_only)
    print(json.dumps(summary, indent=2))
    print(f"\nSaved to {config.RESULTS_DIR}. Next: open results/manual_review.csv and fill answer_supported / citation_correct.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
