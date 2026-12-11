import csv

import pytest

from src.evaluate import load_questions, run, summarize, threshold_sweep, write_review
from src.rag import RAGPipeline


def _qs(tmp_path, rows):
    p = tmp_path / "q.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "question", "type", "expected_source", "expected_page", "verified", "notes"])
        w.writeheader()
        for r in rows:
            w.writerow({"expected_page": "", "verified": "yes", "notes": "", **r})
    return p


def test_repo_question_file_is_valid_and_large_enough():
    qs = load_questions()
    assert len(qs) >= 15
    assert any(q["type"] == "unanswerable" for q in qs) and sum(q["type"] == "answerable" for q in qs) >= 10


def test_question_validation(tmp_path):
    with pytest.raises(ValueError):
        load_questions(_qs(tmp_path, [{"id": "a", "question": "q", "type": "maybe", "expected_source": ""}]))
    with pytest.raises(ValueError):
        load_questions(_qs(tmp_path, [{"id": "a", "question": "q", "type": "answerable", "expected_source": ""}]))
    with pytest.raises(ValueError):
        load_questions(_qs(tmp_path, [{"id": "a", "question": "q", "type": "unanswerable", "expected_source": ""},
                                      {"id": "a", "question": "q2", "type": "unanswerable", "expected_source": ""}]))


def test_end_to_end_metrics(tmp_path, index, embedder, fake_llm):
    qs = load_questions(_qs(tmp_path, [
        {"id": "A1", "question": "how do I make a strong password", "type": "answerable", "expected_source": "pw"},
        {"id": "A2", "question": "what should I do with a phishing message", "type": "answerable", "expected_source": "phish"},
        {"id": "U1", "question": "recipe for chocolate cake with sprinkles", "type": "unanswerable", "expected_source": ""},
    ]))
    llm = fake_llm(lambda prompt: "Use a manager [1]." )
    pipe = RAGPipeline(index, embedder, llm, top_k=3, min_score=0.2)
    out = tmp_path / "res"
    s = run(pipe, qs, out, use_llm=True, progress=lambda *_: None)
    assert s["answerable"] == 2 and s["unanswerable"] == 1
    assert s["retrieval_hit_at_k_doc"] == 1.0
    assert s["abstention_accuracy_unanswerable"] == 1.0
    assert s["answers_with_valid_citation_rate"] == 1.0
    for f in ("eval_results.csv", "eval_results.jsonl", "eval_summary.json", "threshold_sweep.csv", "retrieval_scores.png", "manual_review.csv"):
        assert (out / f).exists()


def test_manual_labels_survive_rerun(tmp_path):
    path = tmp_path / "manual_review.csv"
    row = {"id": "A1", "type": "answerable", "question": "q", "answer": "a", "cited_docs": "pw", "abstained": False, "error": ""}
    write_review(path, [row])
    text = path.read_text(encoding="utf-8").replace("pw,,,", "pw,yes,no,checked")
    path.write_text(text, encoding="utf-8")
    write_review(path, [{**row, "answer": "new answer"}])
    again = list(csv.DictReader(path.open(encoding="utf-8")))[0]
    assert again["answer_supported"] == "yes" and again["citation_correct"] == "no" and again["answer"] == "new answer"


def test_summarize_handles_errors_and_manual(tmp_path):
    base = {"type": "answerable", "verified": "yes", "top_score": 0.7, "hit_doc": True, "rank_doc": 1, "hit_page": "",
            "abstained": False, "abstain_reason": "", "error": "", "n_citations": 1, "invalid_citations": "",
            "citation_source_match": True, "latency_s": 1.0}
    rows = [{**base, "id": "1"}, {**base, "id": "2", "error": "boom"}]
    s = summarize(rows, {"1": {"answer_supported": "yes", "citation_correct": "yes"}})
    assert s["errors"] == 1 and s["manual_answer_supported_yes"] == 1.0


def test_threshold_sweep_shape():
    rows = [{"type": "answerable", "top_score": 0.8, "error": ""}, {"type": "unanswerable", "top_score": 0.4, "error": ""}]
    sweep = threshold_sweep(rows, [0.5])
    assert sweep == [{"threshold": 0.5, "answerable_kept": 1.0, "unanswerable_rejected": 1.0}]
