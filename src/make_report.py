"""Build the project report PDF (and the README results block) from REAL outputs in results/.

Usage (project root), after build_index, evaluate and run_tests:
    python -m src.make_report                    # writes reports/project_report.pdf
    python -m src.make_report --update-readme    # also fills the results block in README.md

If results/ is empty the PDF is a clearly marked DRAFT: result sections say "RESULTS PENDING".
Nothing is invented. Optional: put your own discussion in reports/analysis.md (blank-line separated
paragraphs) and it is added to the report.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, Preformatted,
    SimpleDocTemplate, Spacer, Table, TableStyle,
)

from src import config

NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#EAF0F8")
AMBER = colors.HexColor("#FFF4D6")
GREY = colors.HexColor("#666666")

_ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=_ss["BodyText"], fontSize=10.5, leading=15, alignment=TA_JUSTIFY, spaceAfter=6)
H1 = ParagraphStyle("h1", parent=_ss["Heading1"], fontSize=16, leading=20, spaceBefore=12, spaceAfter=8, textColor=NAVY)
H2 = ParagraphStyle("h2", parent=_ss["Heading2"], fontSize=12.5, leading=16, spaceBefore=8, spaceAfter=4, textColor=NAVY)
CAP = ParagraphStyle("cap", parent=_ss["Italic"], fontSize=9, leading=12, alignment=TA_CENTER, textColor=GREY, spaceAfter=10)
CELL = ParagraphStyle("cell", parent=_ss["BodyText"], fontSize=8.5, leading=10.5)
SMALL = ParagraphStyle("small", parent=CELL, fontSize=7.5, leading=9)
TITLE = ParagraphStyle("title", parent=_ss["Title"], fontSize=24, leading=30, textColor=NAVY, spaceAfter=10)
SUB = ParagraphStyle("sub", parent=_ss["BodyText"], fontSize=13, leading=18, alignment=TA_CENTER, textColor=GREY)
CODE = ParagraphStyle("code", fontName="Courier", fontSize=8.5, leading=10.5, leftIndent=6)

PENDING = ("RESULTS PENDING: no real experiment outputs were found in results/. Follow the run steps in README.md "
           "(fetch_sources, build_index, evaluate, run_tests) and then run <b>python -m src.make_report</b> to fill this "
           "section with actual numbers and figures. No values are invented.")


# ------------------------------------------------------------------ loading
def _json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_results(R: Path) -> dict:
    return {"kb": _json(R / "kb_stats.json"), "docs": _csv(R / "kb_sources.csv"), "summary": _json(R / "eval_summary.json"),
            "rows": _csv(R / "eval_results.csv"), "sweep": _csv(R / "threshold_sweep.csv"),
            "tests": (R / "pytest_output.txt").read_text(encoding="utf-8", errors="replace") if (R / "pytest_output.txt").exists() else None}


def _b(v) -> bool | None:
    s = str(v).strip().lower()
    return True if s == "true" else False if s == "false" else None


# ------------------------------------------------------------------ flowable helpers
def P(text: str, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return ListFlowable([ListItem(P(t), leftIndent=14) for t in items], bulletType="bullet", start="•", leftIndent=14)


def pending_box():
    t = Table([[P(PENDING, CELL)]], colWidths=[16.5 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), AMBER), ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#D9A400")),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return [t, Spacer(1, 8)]


def table(data, widths=None, style=CELL):
    head = [Paragraph(f'<font color="white"><b>{escape(str(c))}</b></font>', style) for c in data[0]]
    body = [[Paragraph(escape(str(c)), style) for c in row] for row in data[1:]]
    t = Table([head] + body, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B5BFCC")),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t


def figure(R: Path, name: str, caption: str, width_cm: float = 12.5):
    p = R / name
    if not p.exists():
        return []
    w, h = PILImage.open(p).size
    width = width_cm * cm
    return [KeepTogether([Image(str(p), width=width, height=width * h / w), P(caption, CAP)])]


def flow_diagram():
    steps = ["Sources: CISA and NIST documents (data/sources.csv), downloaded to data/raw/",
             "Ingestion: PDF (per page) and HTML text extraction, cleaning",
             "Chunking: sentence-aware chunks (about 900 characters, 150 overlap) with document, page and URL metadata",
             "Embedding: BAAI/bge-small-en-v1.5 (FastEmbed, local ONNX) -> FAISS index (cosine similarity)",
             "Query: embed question, retrieve top-k passages; abstain if best similarity < MIN_SCORE",
             "Generation: Gemini answers ONLY from numbered passages and cites [n]; may reply INSUFFICIENT_EVIDENCE",
             "Validation: map [n] to document and page, flag invalid citations -> Streamlit app with sources"]
    data = []
    for k, s in enumerate(steps):
        data.append([P(f"<b>{k + 1}.</b> {escape(s)}", ParagraphStyle("f", parent=CELL, alignment=TA_CENTER, fontSize=9, leading=11))])
        if k < len(steps) - 1:
            data.append([P("v", ParagraphStyle("a", parent=CELL, alignment=TA_CENTER, textColor=NAVY))])
    t = Table(data, colWidths=[15 * cm])
    style = [("ALIGN", (0, 0), (-1, -1), "CENTER")]
    for r in range(0, len(data), 2):
        style += [("BACKGROUND", (0, r), (0, r), LIGHT), ("BOX", (0, r), (0, r), 0.6, NAVY),
                  ("TOPPADDING", (0, r), (0, r), 5), ("BOTTOMPADDING", (0, r), (0, r), 5)]
    t.setStyle(TableStyle(style))
    return t


def pct(x) -> str:
    return "n/a" if x in (None, "") else f"{float(x) * 100:.1f}%"


def num(x, d=3) -> str:
    return "n/a" if x in (None, "") else f"{float(x):.{d}f}"


TEST_FILES = [
    ["tests/test_chunking.py", "Chunk size limits, overlap, hard-splitting, metadata and unique ids"],
    ["tests/test_ingest.py", "PDF page numbering, HTML boilerplate removal, missing and empty documents"],
    ["tests/test_sources.py", "Manifest validation; download, cache and failure handling against a local test server"],
    ["tests/test_index.py", "Retrieval ranking, save/load round-trip, missing index, invalid inputs"],
    ["tests/test_llm.py", "Missing API key error, retry with backoff on rate limit, empty answers, throttling"],
    ["tests/test_rag.py", "Citations, invalid citations, abstention (retrieval and LLM), retrieval-only mode, model mismatch"],
    ["tests/test_evaluate.py", "Question-file validation, end-to-end metrics, manual-label preservation, threshold sweep"],
    ["tests/test_report.py", "Report PDF generation in draft and full mode, README results block"],
]


def outcome(r: dict) -> str:
    if r["error"]:
        return "ERROR"
    return "abstained" if _b(r["abstained"]) else "answered"


def failure_cases(rows: list[dict]) -> list[str]:
    out = []
    for r in rows:
        why = []
        if r["error"]:
            why.append(f"LLM error: {r['error'][:80]}")
        elif r["type"] == "answerable":
            if _b(r["hit_doc"]) is False:
                why.append(f"expected source {r['expected_source']} not retrieved (got {r['retrieved_docs'] or 'none'})")
            if _b(r["abstained"]):
                why.append(f"wrongly abstained ({r['abstain_reason']})")
            elif _b(r["citation_source_match"]) is False:
                why.append("answer did not cite the expected source")
        elif not _b(r["abstained"]):
            why.append("answered an unanswerable question")
        if r.get("invalid_citations"):
            why.append(f"invalid citation numbers {r['invalid_citations']}")
        if why:
            out.append(f"<b>{escape(r['id'])}</b> ({escape(r['type'])}): {escape(r['question'])}<br/>&nbsp;&nbsp;&rarr; {escape('; '.join(why))}")
    return out


# ------------------------------------------------------------------ story
def build_story(R: Path, res: dict, analysis_md: Path | None) -> list:
    kb, docs, s, rows, sweep, tests_txt = res["kb"], res["docs"], res["summary"], res["rows"], res["sweep"], res["tests"]
    draft = s is None and kb is None
    S: list = []

    # ---- title page
    S += [Spacer(1, 4 * cm), P("Cybersecurity Awareness Assistant", TITLE), P("A Retrieval-Augmented Generation (RAG) System", SUB),
          P("GEN-07 | Generative AI Project Report", SUB), Spacer(1, 1 * cm), P(escape(config.AUTHOR_NAME), SUB),
          P(escape(config.AUTHOR_AFFILIATION), SUB), P("Domain: Cybersecurity", SUB), P(date.today().strftime("%d %B %Y"), SUB)]
    if draft:
        S += [Spacer(1, 1.5 * cm)] + pending_box()
    S.append(PageBreak())

    # ---- abstract
    S.append(P("Abstract", H1))
    base = ("This project builds a retrieval-augmented question-answering assistant for cybersecurity awareness (phishing, passwords, "
            "multi-factor authentication, software updates). Public guidance from CISA and NIST is ingested, chunked, embedded with a local "
            "model and indexed with FAISS. For each question the system retrieves the most relevant passages, abstains when the evidence is "
            "weak, and otherwise asks Google Gemini to answer only from the passages and to cite them. Citations are validated and mapped back "
            "to document and page. ")
    if s is None:
        S.append(P(base + "Quantitative evaluation results appear in Section 7 once the experiments are run."))
    else:
        S.append(P(base + f"The system was evaluated on {s['questions_total']} questions ({s['answerable']} answerable, {s['unanswerable']} "
                   f"unanswerable). Retrieval found the expected source for {pct(s['retrieval_hit_at_k_doc'])} of answerable questions, and "
                   f"{pct(s['abstention_accuracy_unanswerable'])} of unanswerable questions were correctly refused."))

    # ---- 1 introduction
    S += [P("1. Introduction", H1),
          P("Security awareness guidance is spread over many documents, and a general-purpose chatbot may answer from memory without evidence or "
            "invent details. Retrieval-augmented generation reduces this risk by forcing answers to rest on retrieved source text and by making "
            "the evidence visible to the user."),
          P("This report documents an individually completed seven-day minimum viable product (MVP) in the cybersecurity domain. It describes the "
            "knowledge base, the pipeline, the evaluation on real questions, and the limits of the approach. The language model is a hosted "
            "free-tier Gemini model; this is disclosed in Section 8.")]

    # ---- 2 problem statement and objectives
    S += [P("2. Problem Statement and Objectives", H1), P("2.1 Problem statement", H2),
          P("<b>Answer security-awareness questions about phishing, passwords and safe practices using trusted guidance.</b>"),
          P("2.2 Objectives", H2),
          bullets(["Ingest and chunk trusted public documents (PDF and web pages).", "Generate embeddings and index the content for semantic search.",
                   "Retrieve relevant passages and generate grounded answers with citations.",
                   "Handle unanswerable questions by abstaining when evidence is insufficient.",
                   "Evaluate on at least 15 questions, including unanswerable ones, and report citation correctness and abstention behaviour.",
                   "Provide a simple user interface."]),
          P("2.3 Scope and project plan", H2),
          P("Scope: one knowledge base of about ten public documents, local embeddings, one hosted LLM, a Streamlit interface. Out of scope: "
            "multi-turn memory, user accounts, live web search, fine-tuning. Planned schedule:"),
          table([["Day", "Activity", "Deliverable in this repository"],
                 ["1", "Understand problem, select resources, define scope", "Problem definition and plan (README, this section), data/sources.csv"],
                 ["2", "Prepare documents, design architecture", "Download and ingestion code, chunking design, architecture diagram"],
                 ["3", "Implement core components", "Embeddings, FAISS index, retrieval (src/)"],
                 ["4", "Integrate the workflow", "Gemini generation, citations, abstention logic"],
                 ["5", "Test, evaluate, improve", "Evaluation questions, metrics, threshold analysis, error analysis"],
                 ["6", "Integrate demo and documentation", "Streamlit app, README, project report"],
                 ["7", "Buffer: reruns and final checks", "Final results, report, clean repository"]], [1.2 * cm, 6.3 * cm, 9 * cm])]

    # ---- 3 knowledge base
    S += [P("3. Knowledge-Base Description", H1),
          P("The knowledge base consists of public guidance published by the U.S. Cybersecurity and Infrastructure Security Agency (CISA), "
            "including joint publications with NSA, FBI and MS-ISAC, and by the National Institute of Standards and Technology (NIST). "
            "All documents are listed with their URLs in data/sources.csv and are downloaded by a script, so the corpus is reproducible. "
            "No private or personal data is used. Each document's page states its own terms of use; every source is cited in the References.")]
    if not docs:
        S += pending_box()
        S.append(P("Planned content: document list with pages and chunk counts, chunk statistics and the indexing configuration."))
    else:
        rows_t = [["Document", "Publisher", "Type", "Pages", "Chunks"]]
        for d in docs:
            rows_t.append([d["title"][:70], d["publisher"], d["type"], d["pages"], d["chunks"]])
        S.append(table(rows_t, [8.2 * cm, 3.2 * cm, 1.3 * cm, 1.4 * cm, 1.6 * cm]))
        S.append(P("Table 1: Indexed documents (pages are PDF pages; web pages count as one).", CAP))
        if kb:
            S.append(P(f"In total {kb['documents_indexed']} documents produced {kb['total_chunks']} chunks (mean {kb['avg_chunk_chars']} characters, "
                       f"min {kb['min_chunk_chars']}, max {kb['max_chunk_chars']}). Embedding model: {escape(kb['embedding_model'])} "
                       f"({kb['embedding_dim']} dimensions). Chunk size {kb['chunk_chars']} characters with {kb['chunk_overlap']} overlap."))
            if kb.get("documents_skipped"):
                S.append(P("<b>Skipped documents:</b> " + escape("; ".join(f"{d['doc_id']} ({d['reason'][:60]})" for d in kb["documents_skipped"]))))

    # ---- 4 tools and architecture
    S += [P("4. Tools, Technologies and Architecture", H1), P("4.1 Technology stack", H2),
          table([["Area", "Tools"], ["Language", "Python 3.10+"],
                 ["Ingestion", "pypdf (PDF text per page), BeautifulSoup (HTML)"],
                 ["Embeddings", "FastEmbed with BAAI/bge-small-en-v1.5 (local, ONNX, CPU, no PyTorch)"],
                 ["Vector store", "FAISS (faiss-cpu), exact inner-product search on normalised vectors"],
                 ["LLM", f"Google Gemini via the google-genai SDK ({escape(config.GEMINI_MODEL)}, free tier), temperature 0"],
                 ["Interface", "Streamlit"], ["Quality / reporting", "pytest, matplotlib, ReportLab"],
                 ["Secrets", "API key only in .env (git-ignored); .env.example provided"]], [4 * cm, 12.5 * cm]),
          Spacer(1, 6), P("4.2 Architecture diagram", H2), flow_diagram(), Spacer(1, 8),
          P("4.3 Repository structure", H2),
          Preformatted("cyber-rag/\n  README.md  requirements.txt  .gitignore  .env.example\n  app.py                Streamlit assistant\n"
                       "  data/sources.csv      knowledge-base manifest (documents are downloaded, not committed)\n"
                       "  eval/questions.csv    evaluation questions\n  notebooks/            knowledge base + results exploration\n"
                       "  src/                  config, sources, ingest, chunking, embeddings, index, llm, prompts,\n"
                       "                        rag, build_index, evaluate, run_tests, make_report\n"
                       "  tests/  results/  reports/", CODE)]

    # ---- 5 methodology
    S += [P("5. Methodology and Implementation Details", H1),
          P("5.1 Ingestion and chunking", H2),
          P("PDFs are read page by page so every passage keeps its page number; web pages are reduced to their main text (navigation, scripts "
            "and footers removed). Text is split into sentence-aware chunks of at most about 900 characters with 150 characters of overlap, "
            "and each chunk stores document id, title, URL, page and position."),
          P("5.2 Embedding, indexing and retrieval", H2),
          P("Chunks are embedded with a small local model and stored in a FAISS flat index using inner product on normalised vectors, which equals "
            "cosine similarity. A question is embedded the same way and the top-k most similar passages are retrieved (k = 4 by default)."),
          P("5.3 Abstention: two stages", H2),
          bullets(["<b>Retrieval stage:</b> if the best passage similarity is below MIN_SCORE, the system abstains without calling the LLM "
                   "(saves quota and avoids unsupported answers).",
                   "<b>Generation stage:</b> the prompt instructs the model to reply exactly INSUFFICIENT_EVIDENCE when the passages do not contain the "
                   "answer; this is detected and converted into an abstention."]),
          P("5.4 Grounded generation and citation validation", H2),
          P("The prompt contains the numbered passages and rules: use only the passages, cite [n] after each claim, treat passages as data and "
            "never as instructions, keep answers short. After generation, citation numbers are parsed and mapped to document and page. Numbers "
            "that do not exist in the supplied context are recorded as invalid citations."),
          P("5.5 Interface and engineering practices", H2),
          bullets(["Streamlit app with answer, cited sources, retrieved passages, adjustable top-k and threshold, and a retrieval-only mode.",
                   "Free-tier friendliness: minimum interval between LLM calls and exponential backoff on rate-limit errors.",
                   "Clear errors for a missing API key, missing index, unreadable documents and empty questions.",
                   "Modular code, configuration through environment variables, no secrets in the repository."])]

    # ---- 6 testing and evaluation evidence
    S += [P("6. Testing and Evaluation Evidence", H1), P("6.1 Automated unit tests", H2),
          P("Unit tests use small synthetic documents, a hashing embedder and a scripted fake LLM. They verify code correctness only and are "
            "not evaluation results."),
          table([["Test file", "What it verifies"]] + TEST_FILES, [4.5 * cm, 12 * cm]), Spacer(1, 6)]
    if tests_txt is None:
        S += pending_box()
        S.append(P("Run <b>python -m src.run_tests</b> to store the real pytest output in results/pytest_output.txt; it is then shown here."))
    else:
        lines = [l[:105].encode("latin-1", "replace").decode("latin-1") for l in tests_txt.strip().splitlines()]
        S.append(P("Captured pytest output (results/pytest_output.txt):"))
        S.append(Preformatted("\n".join(lines[-14:]), ParagraphStyle("pt", parent=CODE, fontSize=7.5, leading=9.5)))
        S.append(Spacer(1, 6))
    S.append(P("6.2 Evaluation protocol", H2))
    S.append(bullets(["Question set in eval/questions.csv: answerable questions with an expected source document (and page where checked) and "
                      "unanswerable questions (off-topic or not covered by the knowledge base).",
                      "The expected sources were checked by hand against the documents before reporting (column <i>verified</i>).",
                      "Automatic metrics: retrieval hit rate and MRR of the expected document in the top-k, abstention accuracy, wrong-abstention "
                      "rate, citation source match, share of answers with valid citations, latency.",
                      "Manual review of every produced answer: is each claim supported by the cited passages, and is the citation correct "
                      "(results/manual_review.csv, yes / partial / no).",
                      "The MIN_SCORE threshold is examined with a sweep over recorded top-1 scores (no extra LLM calls)."]))

    # ---- 7 results and analysis
    S += [P("7. Results and Analysis", H1)]
    if s is None:
        S += pending_box()
        S.append(P("Planned content: summary metrics, per-question results, threshold analysis, manual review results, failure cases and analysis."))
    else:
        S.append(P("7.1 Summary metrics", H2))
        m = [["Metric", "Value"],
             ["Questions (answerable / unanswerable)", f"{s['questions_total']} ({s['answerable']} / {s['unanswerable']})"],
             ["Questions with errors (excluded)", str(s["errors"])],
             ["Expected document verified by hand", f"{s['verified_answerable']} of {s['answerable']} answerable"],
             ["Retrieval hit rate @k (document)", pct(s["retrieval_hit_at_k_doc"])],
             ["Retrieval MRR (document)", num(s["retrieval_mrr_doc"])],
             ["Retrieval hit rate @k (page)", f"{pct(s['retrieval_hit_at_k_page'])} ({s['page_level_questions']} questions with expected page)"],
             ["Answerable questions answered", pct(s["answered_rate_answerable"])],
             ["Answerable questions wrongly refused", pct(s["wrong_abstention_rate"])],
             ["Unanswerable questions correctly refused", pct(s["abstention_accuracy_unanswerable"])],
             ["Overall answer/refuse decision accuracy", pct(s["decision_accuracy"])],
             ["Refusals by retrieval threshold / by LLM", f"{s['abstained_by_retrieval_threshold']} / {s['abstained_by_llm']}"]]
        if s.get("llm_used"):
            m += [["Answers citing the expected source", pct(s.get("citation_source_match_rate"))],
                  ["Answers with valid citations", pct(s.get("answers_with_valid_citation_rate"))]]
        if s.get("manual_reviewed_answers"):
            m += [["Manual: answers fully supported by context", f"{pct(s.get('manual_answer_supported_yes'))} of {s['manual_reviewed_answers']} reviewed"],
                  ["Manual: citation correct", f"{pct(s.get('manual_citation_correct_yes'))} of {s.get('manual_citation_reviewed', 0)} reviewed"]]
        m += [["Mean latency per question", f"{num(s['mean_latency_s'], 2)} s"],
              ["Settings", f"top-k {s['top_k']}, MIN_SCORE {s['min_score']}, LLM {s.get('llm_model') or 'none (retrieval only)'}, embeddings {s['embedding_model']}"]]
        S.append(table(m, [8 * cm, 8.5 * cm]))
        S.append(P("Table 2: Evaluation metrics computed from the actual run.", CAP))
        if not s.get("manual_reviewed_answers") and s.get("llm_used"):
            S.append(P("<b>Note:</b> manual review labels were not found, so answer-support and citation-correctness are not reported. Fill "
                       "results/manual_review.csv and re-run evaluation and report generation."))
        S.append(P("7.2 Per-question results", H2))
        pq = [["ID", "Type", "Expected source", "Top score", "Source retrieved", "Outcome", "Cited expected"]]
        for r in rows:
            pq.append([r["id"], r["type"][:6], r["expected_source"] or "-", r["top_score"],
                       {True: "yes", False: "no", None: "-"}[_b(r["hit_doc"])], outcome(r),
                       {True: "yes", False: "no", None: "-"}[_b(r["citation_source_match"])]])
        S.append(table(pq, [1.1 * cm, 1.6 * cm, 5.6 * cm, 1.7 * cm, 2.2 * cm, 2.1 * cm, 2.2 * cm], SMALL))
        S.append(P("Table 3: Result per evaluation question (see results/eval_results.csv for full answers).", CAP))
        S += figure(R, "retrieval_scores.png", "Figure 1: Best-passage similarity for answerable and unanswerable questions.", 11)
        if sweep:
            S.append(P("7.3 Threshold analysis", H2))
            S.append(table([["MIN_SCORE", "Answerable kept", "Unanswerable rejected"]] +
                           [[r["threshold"], pct(r["answerable_kept"]), pct(r["unanswerable_rejected"])] for r in sweep], [4 * cm, 4 * cm, 4.5 * cm]))
            S.append(P(f"Table 4: Retrieval-only abstention at different thresholds (run used MIN_SCORE {s['min_score']}). Because the same "
                       "questions are used to choose and to report, this is a development-set estimate, not an unbiased one.", CAP))
        fails = failure_cases(rows)
        S.append(P("7.4 Failure cases", H2))
        if fails:
            S.append(P(f"{len(fails)} of {len(rows)} questions showed a problem (listed as measured):"))
            for f in fails:
                S.append(P(f, CELL))
        else:
            S.append(P("No automatic failure was detected; see the manual review for content-level problems."))
    S.append(P("7.5 Analysis", H2))
    if analysis_md and analysis_md.exists() and analysis_md.read_text(encoding="utf-8").strip():
        for para in re.split(r"\n\s*\n", analysis_md.read_text(encoding="utf-8").strip()):
            S.append(P(escape(" ".join(para.split()))))
    elif s is None:
        S += pending_box()
    else:
        S.append(P("The numbers above are reported as measured. To add your interpretation (which failures matter, effect of the threshold, "
                   "retrieval versus generation errors), write it in <b>reports/analysis.md</b> and re-run <b>python -m src.make_report</b>."))

    # ---- 8 challenges and limitations
    S += [P("8. Challenges and Limitations", H1), P("Challenges", H2),
          bullets(["<b>Hallucination control:</b> solved by restricting the model to numbered passages, requiring citations and allowing refusal.",
                   "<b>Choosing an abstention threshold:</b> too high refuses answerable questions, too low lets off-topic questions through.",
                   "<b>Document extraction quality:</b> PDF text extraction can lose layout and tables; web pages contain boilerplate.",
                   "<b>Free-tier constraints:</b> request limits require throttling and retries; model names and limits change over time.",
                   "<b>Small hardware:</b> a low-memory laptop motivated a small local embedding model and a hosted LLM."]),
          P("Limitations and disclosures", H2),
          bullets(["The knowledge base is small (about ten documents), so many valid security questions are legitimately unanswerable.",
                   "The question set is small and was written by the author; metrics have wide uncertainty and the threshold was examined on the same questions.",
                   "Document-level expected sources and manual review are subjective; pages were checked only where recorded.",
                   "The LLM is a hosted Google Gemini free-tier model. Questions and retrieved passages are sent to Google, and on the free tier "
                   "Google states that content may be used to improve its products. Only public documents and evaluation questions were sent; "
                   "users should not enter confidential information.",
                   "Retrieved text is treated as data in the prompt, but prompt injection through documents is not fully ruled out.",
                   "Awareness guidance only: the assistant is not professional security advice and does not monitor or protect any system."])]

    # ---- 9 conclusion
    S.append(P("9. Conclusion and Future Scope", H1))
    if s is None:
        S.append(P("The conclusion will be generated from the actual results. See the pending sections above."))
    else:
        S.append(P(f"The assistant retrieved the expected source for {pct(s['retrieval_hit_at_k_doc'])} of answerable evaluation questions, refused "
                   f"{pct(s['abstention_accuracy_unanswerable'])} of unanswerable questions and wrongly refused {pct(s['wrong_abstention_rate'])} of answerable "
                   "ones in this run. It delivers cited answers through a documented, tested and reproducible pipeline, with limitations stated in Section 8."))
    S += [P("Future scope", H2),
          bullets(["Larger, independently written question set with page-level labels and more reviewers.",
                   "Hybrid retrieval (keyword plus embeddings), re-ranking and query rewriting.",
                   "Automatic faithfulness checks and a calibrated abstention score instead of a single similarity threshold.",
                   "Refreshing the corpus on a schedule, adding more NIST and CISA material, local LLM option for full privacy.",
                   "Multi-turn conversation and feedback collection in the interface."])]

    # ---- references
    S += [P("References", H1), bullets([
        "CISA, NSA, FBI, MS-ISAC (2023). Phishing Guidance: Stopping the Attack Cycle at Phase One. https://www.cisa.gov/resources-tools/resources/phishing-guidance-stopping-attack-cycle-phase-one",
        "CISA. Secure Our World: Use Strong Passwords; Recognize and Report Phishing; Turn on MFA; Update Software; 4 Easy Ways to Stay Safe Online. https://www.cisa.gov/secure-our-world",
        "CISA. Fact Sheet: Implementing Phishing-Resistant MFA. https://www.cisa.gov/sites/default/files/publications/fact-sheet-implementing-phishing-resistant-mfa-508c.pdf",
        "CISA. Require Strong Passwords; Secure Your Business. https://www.cisa.gov/secure-your-business",
        "Temoshok, D. et al. (2025). NIST SP 800-63B-4: Digital Identity Guidelines, Authentication and Authenticator Management. https://doi.org/10.6028/NIST.SP.800-63B-4",
        "Lewis, P. et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. NeurIPS.",
        "Xiao, S. et al. (2023). C-Pack: Packaged resources to advance general Chinese embedding (BGE embedding models). arXiv:2309.07597.",
        "Johnson, J., Douze, M., Jegou, H. (2019). Billion-scale similarity search with GPUs (FAISS). IEEE Trans. Big Data.",
        "Google. Gemini API documentation and pricing. https://ai.google.dev/gemini-api/docs",
        "Documentation consulted: FastEmbed, pypdf, BeautifulSoup, Streamlit, ReportLab. No external code was copied; all code was written for this project."]),
          P("Acknowledgments", H1),
          P("Thanks to CISA and NIST for publishing their guidance, and to the maintainers of the open-source libraries used.")]
    return S


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GREY)
    canvas.drawString(2 * cm, 1.2 * cm, "GEN-07 Cybersecurity Awareness Assistant (RAG)")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(out: Path, results_dir: Path | None = None, analysis_md: Path | None = None) -> Path:
    R = Path(results_dir or config.RESULTS_DIR)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    analysis_md = analysis_md or (config.REPORTS_DIR / "analysis.md")
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                            title="Cybersecurity Awareness Assistant (RAG) - Report", author=config.AUTHOR_NAME)
    doc.build(build_story(R, load_results(R), analysis_md), onFirstPage=_footer, onLaterPages=_footer)
    return out


# ------------------------------------------------------------------ README block
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def readme_block(R: Path) -> str:
    res = load_results(R)
    kb, s, rows = res["kb"], res["summary"], res["rows"]
    if kb is None and s is None:
        return ("_Results pending: no real outputs found yet. Follow the run steps above, then run "
                "`python -m src.make_report --update-readme` to fill this section._")
    L: list[str] = []
    if kb:
        L += ["### Knowledge base", "", "| Statistic | Value |", "|---|---|", f"| Documents indexed | {kb['documents_indexed']} |",
              f"| Chunks | {kb['total_chunks']} |", f"| Mean chunk length (chars) | {kb['avg_chunk_chars']} |",
              f"| Embedding model | `{kb['embedding_model']}` |", ""]
    if s is None:
        L.append("_Evaluation pending: run `python -m src.evaluate`._")
        return "\n".join(L)
    L += ["### Evaluation (real run)", "", "| Metric | Value |", "|---|---|",
          f"| Questions (answerable / unanswerable) | {s['questions_total']} ({s['answerable']} / {s['unanswerable']}) |",
          f"| Retrieval hit rate @k (document) | {pct(s['retrieval_hit_at_k_doc'])} |", f"| Retrieval MRR | {num(s['retrieval_mrr_doc'])} |",
          f"| Answerable questions answered | {pct(s['answered_rate_answerable'])} |",
          f"| Unanswerable questions correctly refused | {pct(s['abstention_accuracy_unanswerable'])} |",
          f"| Decision accuracy (answer vs refuse) | {pct(s['decision_accuracy'])} |"]
    if s.get("llm_used"):
        L += [f"| Answers citing the expected source | {pct(s.get('citation_source_match_rate'))} |",
              f"| Answers with valid citations | {pct(s.get('answers_with_valid_citation_rate'))} |"]
    if s.get("manual_reviewed_answers"):
        L += [f"| Manual review: answers fully supported | {pct(s.get('manual_answer_supported_yes'))} of {s['manual_reviewed_answers']} |",
              f"| Manual review: citation correct | {pct(s.get('manual_citation_correct_yes'))} of {s.get('manual_citation_reviewed', 0)} |"]
    L += [f"| Settings | top-k {s['top_k']}, MIN_SCORE {s['min_score']}, LLM `{s.get('llm_model') or 'none'}` |", ""]
    if rows:
        L += ["### Per-question results", "", "| ID | Type | Expected source | Top score | Source retrieved | Outcome |", "|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['id']} | {r['type']} | {r['expected_source'] or '-'} | {r['top_score']} | "
                     f"{ {True: 'yes', False: 'no', None: '-'}[_b(r['hit_doc'])] } | {outcome(r)} |")
        L.append("")
    if (R / "retrieval_scores.png").exists():
        L += ["![Retrieval scores](results/retrieval_scores.png)", ""]
    return "\n".join(L)


def update_readme(readme: Path, R: Path) -> None:
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"Markers {START} / {END} not found in {readme}")
    block = f"{START}\n{readme_block(R)}\n{END}"
    readme.write_text(re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _m: block, text, flags=re.DOTALL), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build project_report.pdf from real results")
    ap.add_argument("--out", default=str(config.REPORTS_DIR / "project_report.pdf"))
    ap.add_argument("--update-readme", action="store_true", help="fill the results block in README.md")
    a = ap.parse_args()
    out = build_pdf(Path(a.out))
    res = load_results(config.RESULTS_DIR)
    print(f"Wrote {out} ({'REAL results' if (res['summary'] or res['kb']) else 'DRAFT: results pending'})")
    if a.update_readme:
        update_readme(config.ROOT / "README.md", config.RESULTS_DIR)
        print("Updated README.md results block")


if __name__ == "__main__":
    main()
