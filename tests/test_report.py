import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pypdf import PdfReader

from src.make_report import END, START, build_pdf, readme_block, update_readme


def _fake_results(R):
    R.mkdir(parents=True, exist_ok=True)
    (R / "kb_stats.json").write_text(json.dumps({"documents_indexed": 2, "documents_skipped": [], "total_chunks": 9, "embedding_model": "m",
                                                 "embedding_dim": 384, "chunk_chars": 900, "chunk_overlap": 150, "avg_chunk_chars": 700.5,
                                                 "min_chunk_chars": 100, "max_chunk_chars": 900, "built_at": "now"}))
    with (R / "kb_sources.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["doc_id", "title", "publisher", "url", "type", "pages", "chunks", "characters"])
        w.writeheader()
        w.writerow({"doc_id": "d1", "title": "Doc One", "publisher": "CISA", "url": "u", "type": "pdf", "pages": 3, "chunks": 5, "characters": 100})
    summary = {"questions_total": 2, "answerable": 1, "unanswerable": 1, "errors": 0, "llm_used": True, "verified_answerable": 1,
               "retrieval_hit_at_k_doc": 1.0, "retrieval_mrr_doc": 1.0, "retrieval_hit_at_k_page": None, "page_level_questions": 0,
               "answered_rate_answerable": 1.0, "wrong_abstention_rate": 0.0, "abstention_accuracy_unanswerable": 1.0,
               "false_answer_rate_unanswerable": 0.0, "decision_accuracy": 1.0, "abstained_by_retrieval_threshold": 1,
               "abstained_by_llm": 0, "citation_source_match_rate": 1.0, "answers_with_valid_citation_rate": 1.0,
               "mean_latency_s": 1.2, "top_score_answerable_mean": 0.7, "top_score_unanswerable_mean": 0.3, "min_score": 0.5, "top_k": 4,
               "llm_model": "gemini-x", "embedding_model": "m"}
    (R / "eval_summary.json").write_text(json.dumps(summary))
    cols = ["id", "type", "question", "expected_source", "expected_page", "verified", "top_score", "retrieved_docs", "abstained", "abstain_reason",
            "error", "cited_docs", "n_citations", "invalid_citations", "latency_s", "answer", "hit_doc", "rank_doc", "hit_page", "citation_source_match"]
    base = dict.fromkeys(cols, "")
    with (R / "eval_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerow({**base, "id": "Q1", "type": "answerable", "question": "How?", "expected_source": "d1", "verified": "yes", "top_score": 0.7,
                    "retrieved_docs": "d1", "abstained": "False", "cited_docs": "d1", "n_citations": 1, "hit_doc": "True", "rank_doc": 1,
                    "citation_source_match": "True", "latency_s": 1.2, "answer": "a"})
        w.writerow({**base, "id": "Q2", "type": "unanswerable", "question": "Capital?", "top_score": 0.3, "abstained": "True",
                    "abstain_reason": "low_retrieval_score"})
    with (R / "threshold_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        f.write("threshold,answerable_kept,unanswerable_rejected\n0.5,1.0,1.0\n")
    (R / "pytest_output.txt").write_text("Run at test\n$ python -m pytest -q\n.....\n5 passed in 1.00s\n", encoding="utf-8")
    fig, ax = plt.subplots(); ax.plot([0, 1]); fig.savefig(R / "retrieval_scores.png"); plt.close(fig)


def test_draft_pdf_when_no_results(tmp_path):
    out = build_pdf(tmp_path / "r.pdf", results_dir=tmp_path / "empty", analysis_md=tmp_path / "none.md")
    reader = PdfReader(str(out))
    text = " ".join(p.extract_text() for p in reader.pages)
    assert len(reader.pages) >= 5 and "RESULTS PENDING" in text
    for h in ("Abstract", "Introduction", "Problem Statement", "Knowledge-Base Description", "Architecture", "Methodology",
              "Testing and Evaluation Evidence", "Results and Analysis", "Challenges and Limitations", "Conclusion", "References"):
        assert h in text


def test_full_pdf_with_results(tmp_path):
    R = tmp_path / "results"
    _fake_results(R)
    (tmp_path / "analysis.md").write_text("My own analysis paragraph.\n\nSecond paragraph.")
    out = build_pdf(tmp_path / "r.pdf", results_dir=R, analysis_md=tmp_path / "analysis.md")
    text = " ".join(p.extract_text() for p in PdfReader(str(out)).pages)
    assert "RESULTS PENDING" not in text and "My own analysis paragraph" in text and "Doc One" in text and "gemini-x" in text


def test_readme_block_update(tmp_path):
    R = tmp_path / "results"
    _fake_results(R)
    readme = tmp_path / "README.md"
    readme.write_text(f"# x\n{START}\nold stuff\n{END}\ntail\n")
    update_readme(readme, R)
    out = readme.read_text()
    assert "old stuff" not in out and "Retrieval hit rate" in out and "| Q1 | answerable |" in out and out.endswith("tail\n")
    assert "pending" in readme_block(tmp_path / "empty")
