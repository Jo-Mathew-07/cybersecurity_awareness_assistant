# Cybersecurity Awareness Assistant (GEN-07, RAG)

**Domain:** Cybersecurity | **Category:** Generative AI (Retrieval-Augmented Generation) | AI Internship final project (individual work)

A question-answering assistant that answers cybersecurity-awareness questions (phishing, passwords, multi-factor authentication, software updates) **only from trusted CISA and NIST guidance**, shows citations with document and page, and **refuses** when the evidence is not in the knowledge base.

> **Which README?** This root file is the main guide. [`data/README.md`](data/README.md) only covers the knowledge-base documents: where they come from, how to download them, terms and citation.

## Table of contents

1. [Problem](#1-problem) | 2. [Objectives](#2-objectives) | 3. [Knowledge base](#3-knowledge-base) | 4. [Technology stack](#4-technology-stack) | 5. [Architecture](#5-architecture-and-workflow) | 6. [Setup and run](#6-setup-and-run) | 7. [Project plan](#7-project-plan-7-day-mvp) | 8. [Evaluation method](#8-evaluation-methodology) | 9. [Results](#9-results) | 10. [Testing](#10-testing) | 11. [Security, privacy, LLM disclosure](#11-security-privacy-and-llm-disclosure) | 12. [Assignment checklist](#12-assignment-requirements-checklist) | 13. [Troubleshooting](#13-troubleshooting) | 14. [Limitations](#14-limitations) | 15. [Future work](#15-future-improvements) | 16. [References](#16-references) | 17. [Acknowledgments](#17-acknowledgments)

## 1. Problem

Security guidance is spread over many documents, and a general chatbot may answer from memory or invent details. The task: **answer security-awareness questions about phishing, passwords and safe practices using trusted guidance.**

## 2. Objectives

- Ingest and chunk trusted public documents (PDF and web pages).
- Generate embeddings and index them for semantic search.
- Retrieve relevant passages and generate **grounded answers with citations**.
- **Abstain** when evidence is insufficient (unanswerable questions).
- Evaluate on **at least 15 questions** including unanswerable ones; report citation correctness and abstention.
- Provide a simple user interface (Streamlit).

## 3. Knowledge base

About ten public documents from CISA (including joint CISA / NSA / FBI / MS-ISAC guidance) and NIST SP 800-63B-4. The full list with URLs is in [`data/sources.csv`](data/sources.csv). Documents are **downloaded by a script, not committed** (`python -m src.fetch_sources`). No private or personal data is used. Each source page states its own terms of use; every source is cited in [section 16](#16-references).

## 4. Technology stack

| Area | Tools |
|---|---|
| Language | Python 3.10+ |
| Ingestion | pypdf (PDF, per page), BeautifulSoup (HTML) |
| Embeddings | FastEmbed, `BAAI/bge-small-en-v1.5` (local, ONNX, CPU, no PyTorch, small download) |
| Vector store | FAISS (`faiss-cpu`), exact cosine search |
| LLM | Google Gemini via `google-genai` (free tier), temperature 0 |
| Interface | Streamlit |
| Quality / reporting | pytest, matplotlib, ReportLab |

Chosen to run on a low-spec laptop (8 GB RAM, little disk): no local LLM, no PyTorch.

## 5. Architecture and workflow

```
data/sources.csv -> fetch_sources -> data/raw/ (PDF, HTML)
   -> ingest: text per page (PDF) / main text (HTML)
   -> chunk: ~900 chars, 150 overlap, keep doc / page / URL
   -> embed (bge-small, local) -> FAISS index (index/)
question -> embed -> top-k passages
   -> best similarity < MIN_SCORE ?  yes: ABSTAIN (no LLM call)
   -> Gemini: answer ONLY from numbered passages, cite [n], or reply INSUFFICIENT_EVIDENCE (ABSTAIN)
   -> validate citations (map [n] to document + page, flag invalid numbers)
   -> Streamlit: answer + sources + retrieved passages
```

```
cyber-rag/
  README.md  requirements.txt  .gitignore  .gitattributes  .env.example  pytest.ini
  app.py                  Streamlit assistant
  data/                   README.md, sources.csv  (raw/ is downloaded, git-ignored)
  eval/questions.csv      evaluation questions
  notebooks/              01 knowledge base, 02 results
  src/                    config, sources, ingest, chunking, embeddings, index, llm, prompts, rag,
                          build_index, evaluate, run_tests, make_report
  tests/                  unit tests
  results/                metrics + figures from real runs
  reports/                project_report.pdf (+ optional analysis.md)
```

## 6. Setup and run

Requires Python 3.10+. Commands are for Windows PowerShell; on macOS/Linux use `source .venv/bin/activate` and `cp`.

| Step | Command |
|---|---|
| 1. Virtual environment | `python -m venv .venv` |
| 2. Activate | `.venv\Scripts\activate` |
| 3. Install | `pip install -r requirements.txt` |
| 4. Config | `copy .env.example .env`, then put your key in `.env` (see below) |
| 5. Download documents | `python -m src.fetch_sources` |
| 6. Build index | `python -m src.build_index` (first run downloads the embedding model, about 100 MB) |
| 7. Unit tests + evidence | `python -m src.run_tests` |
| 8. Check and complete the evaluation questions | edit `eval/questions.csv` (see section 8) |
| 9. Retrieval-only evaluation (no API use) | `python -m src.evaluate --retrieval-only` |
| 10. Full evaluation (uses Gemini quota) | `python -m src.evaluate` |
| 11. Manual review | fill `answer_supported` and `citation_correct` in `results/manual_review.csv`, re-run step 10 or `python -m src.make_report` |
| 12. Demo app | `streamlit run app.py` |
| 13. Report + README results | `python -m src.make_report --update-readme` |
| 14. Lock exact versions | `pip freeze > requirements-lock.txt` |

**Gemini API key (free):** open https://aistudio.google.com, sign in, *Create API key*, and paste it as `GEMINI_API_KEY=...` in `.env`. Never commit `.env`. The default model is `gemini-3.8-flash`; model names and free-tier access change, so check https://ai.google.dev/gemini-api/docs/models and set `GEMINI_MODEL` if you get a "model not found" error.

If a download in step 5 fails (some sites block scripts), open the URL in a browser, save it as `data/raw/<doc_id>.pdf` or `.html`, and continue with step 6.

**Configuration** (`.env`, all optional except the key): `GEMINI_API_KEY`, `GEMINI_MODEL`, `EMBED_MODEL`, `TOP_K`, `MIN_SCORE`, `LLM_MIN_INTERVAL`, `LLM_MAX_RETRIES`, paths, `AUTHOR_NAME`, `AUTHOR_AFFILIATION`.

## 7. Project plan (7-day MVP)

| Day | Activity | Deliverable |
|---|---|---|
| 1 | Understand problem, select resources, define scope | Problem definition and plan (this README), `data/sources.csv` |
| 2 | Prepare documents, design architecture | Download + ingestion + chunking, architecture diagram |
| 3 | Implement core components | Embeddings, FAISS index, retrieval |
| 4 | Integrate the workflow | Gemini generation, citations, abstention |
| 5 | Test, evaluate, improve | Evaluation questions, metrics, threshold analysis, error analysis |
| 6 | Integrate demo, documentation | Streamlit app, README, project report |
| 7 | Buffer: reruns and final checks | Final results, report, clean repository |

**Scope (realistic MVP):** one small knowledge base, local embeddings, one hosted LLM, a Streamlit UI. Out of scope: multi-turn memory, accounts, live web search, fine-tuning.

## 8. Evaluation methodology

- **Questions** (`eval/questions.csv`): 14 answerable + 7 unanswerable (off-topic, plus two near-domain questions that are not in the knowledge base). The answerable questions are **drafts**: open each source, check that it really answers the question, fill `expected_page` where you can, and set `verified=yes`. Edit or replace questions freely; keep at least 15 in total including unanswerable ones.
- **Automatic metrics:** retrieval hit rate and MRR of the expected document in the top-k; abstention accuracy on unanswerable questions; wrong-abstention rate on answerable ones; citation source match; share of answers with valid citations; latency.
- **Manual review** (`results/manual_review.csv`): for every produced answer mark `answer_supported` (yes / partial / no) and `citation_correct` (yes / no). Your labels are preserved when evaluation is re-run.
- **Threshold:** `python -m src.evaluate` also writes a `MIN_SCORE` sweep and a score plot. The threshold is examined on the same small question set, so treat it as a development estimate.
- **Honesty rules:** all numbers come from `results/` written by the code; nothing is typed by hand.

## 9. Results

All numbers below come from actual runs and are inserted by `src/make_report.py`.

<!-- RESULTS:START -->
### Knowledge base

| Statistic | Value |
|---|---|
| Documents indexed | 10 |
| Chunks | 543 |
| Mean chunk length (chars) | 728.0 |
| Embedding model | `BAAI/bge-small-en-v1.5` |

### Evaluation (real run)

| Metric | Value |
|---|---|
| Questions (answerable / unanswerable) | 21 (14 / 7) |
| Retrieval hit rate @k (document) | 92.9% |
| Retrieval MRR | 0.821 |
| Answerable questions answered | 85.7% |
| Unanswerable questions correctly refused | 100.0% |
| Decision accuracy (answer vs refuse) | 90.5% |
| Answers citing the expected source | 83.3% |
| Answers with valid citations | 100.0% |
| Manual review: answers fully supported | 91.7% of 12 |
| Manual review: citation correct | 100.0% of 12 |
| Settings | top-k 4, MIN_SCORE 0.72, LLM `gemini-3.5-flash-lite` |

### Per-question results

| ID | Type | Expected source | Top score | Source retrieved | Outcome |
|---|---|---|---|---|---|
| Q01 | answerable | cisa_phishing_guidance | 0.8031 | yes | answered |
| Q02 | answerable | cisa_sow_recognize_report_phishing | 0.7983 | yes | answered |
| Q03 | answerable | cisa_sow_strong_passwords | 0.7751 | yes | answered |
| Q04 | answerable | cisa_sow_strong_passwords | 0.7793 | yes | answered |
| Q05 | answerable | cisa_sow_4_easy_ways | 0.7519 | no | abstained |
| Q06 | answerable | cisa_sow_turn_on_mfa | 0.7885 | yes | answered |
| Q07 | answerable | cisa_sow_update_software | 0.8194 | yes | answered |
| Q08 | answerable | cisa_phishing_resistant_mfa | 0.8823 | yes | answered |
| Q09 | answerable | cisa_require_strong_passwords | 0.812 | yes | answered |
| Q10 | answerable | nist_sp_800_63b_4 | 0.78 | yes | answered |
| Q11 | answerable | nist_sp_800_63b_4 | 0.8262 | yes | abstained |
| Q12 | answerable | cisa_phishing_guidance | 0.8936 | yes | answered |
| Q13 | answerable | cisa_phishing_guidance | 0.8037 | yes | answered |
| Q14 | answerable | cisa_secure_your_business | 0.7666 | yes | answered |
| Q15 | unanswerable | - | 0.4604 | - | abstained |
| Q16 | unanswerable | - | 0.4929 | - | abstained |
| Q17 | unanswerable | - | 0.5729 | - | abstained |
| Q18 | unanswerable | - | 0.5954 | - | abstained |
| Q19 | unanswerable | - | 0.661 | - | abstained |
| Q20 | unanswerable | - | 0.6917 | - | abstained |
| Q21 | unanswerable | - | 0.4615 | - | abstained |

![Retrieval scores](results/retrieval_scores.png)

<!-- RESULTS:END -->

### App screenshots

After `streamlit run app.py`, take screenshots of (a) a cited answer and (b) a refusal, save them as `results/app_answer.png` and `results/app_refusal.png`, and reference them here:

```markdown
![Cited answer](results/app_answer.jpg)
![Refusal](results/app_refusal.jpg)
```

## 10. Testing

- `python -m src.run_tests` runs the unit tests (chunking, ingestion, downloads, index, LLM client, RAG logic, evaluation, report) and stores the output in `results/pytest_output.txt`, which the report includes as evidence.
- Tests use tiny synthetic documents, a hashing embedder and a scripted fake LLM, so they need no internet or API key. They check code correctness only and are **not** evaluation results.

## 11. Security, privacy and LLM disclosure

- **Secrets:** the Gemini key lives only in `.env` (git-ignored). `.env.example` contains placeholders. Never paste a key into code, notebooks or screenshots.
- **LLM disclosure:** answers are generated by a hosted Google Gemini model on the free tier. Questions and retrieved passages are sent to Google. On the free tier Google states that content may be used to improve its products, so **do not enter confidential or personal information**. Only public documents and evaluation questions are sent in this project. Free-tier limits and model availability can change and may slow or block runs.
- **Local parts:** embeddings and the vector index run locally; documents are public CISA and NIST guidance.
- **Prompt injection:** passages are passed to the model as quoted data and the prompt forbids following instructions inside them, but this is not a complete defence.
- This is awareness guidance, **not professional security advice**.

## 12. Assignment requirements checklist

| Requirement | Where it is met |
|---|---|
| Ingestion of PDF / text / HTML | `src/ingest.py`, `src/sources.py` |
| Chunking + embeddings with FAISS or equivalent | `src/chunking.py`, `src/embeddings.py`, `src/index.py` |
| Top-k retrieval, assembled context | `src/rag.py` |
| LLM answers grounded in passages | `src/llm.py`, `src/prompts.py` |
| Show references; abstain when evidence is insufficient | citations in `RAGResult`, two-stage abstention in `src/rag.py` |
| At least 15 evaluation questions incl. unanswerable | `eval/questions.csv`, `src/evaluate.py` |
| Citation correctness | automatic source match + manual review sheet |
| Interface | `app.py` (Streamlit) |
| Individual work, separate repo per category | own repository for the GenAI project |
| Reproducible setup, pinned/specified dependencies | section 6, `requirements.txt`, `requirements-lock.txt` |
| Clean modular code, error handling | `src/` modules, explicit errors (missing key, index, documents) |
| No secrets; `.env.example` | section 11, `.env.example`, `.gitignore` |
| Authorised / licensed data; cite sources | public CISA / NIST documents, `data/sources.csv`, section 16 |
| Avoid leakage; real metrics only | evaluation questions separate from the corpus, report built from `results/` |
| No fabricated results or screenshots | numbers inserted by script; screenshots are yours |
| Disclose free / hosted models and limits | section 11 |
| Project report PDF, 8 to 12 pages, 12 sections | `reports/project_report.pdf` |

## 13. Troubleshooting

| Problem | Fix |
|---|---|
| `No Gemini API key found` | create the key at aistudio.google.com and set `GEMINI_API_KEY` in `.env` |
| `model not found` / 404 | set `GEMINI_MODEL` to a current free-tier model from the Gemini models page |
| 429 / quota errors | wait, raise `LLM_MIN_INTERVAL` (for example 10), or use `--retrieval-only` while developing |
| A document download failed | save it manually into `data/raw/<doc_id>.pdf` or `.html`, then `python -m src.build_index` |
| `No index found` | run `python -m src.build_index` |
| Everything is refused | lower `MIN_SCORE` (see `results/threshold_sweep.csv`) |
| Off-topic questions get answers | raise `MIN_SCORE` |
| Low disk space | the venv and model need roughly 1 GB; delete old virtual environments you no longer use |
| LF/CRLF warnings from Git on Windows | harmless |

## 14. Limitations

- Small knowledge base (about ten documents): many valid security questions are legitimately unanswerable.
- Small, author-written question set: metrics have wide uncertainty; threshold examined on the same questions.
- PDF extraction can lose tables and layout; web pages contain boilerplate.
- Hosted free-tier LLM: availability, limits and data-use terms can change; questions leave the machine.
- Awareness guidance only; not a security monitoring tool.

## 15. Future improvements

- Larger independent question set, page-level labels, more reviewers.
- Hybrid retrieval (keyword + embeddings), re-ranking, query rewriting.
- Automatic faithfulness checks; calibrated abstention score.
- Scheduled corpus refresh, more documents, optional local LLM for full privacy.

## 16. References

- CISA, NSA, FBI, MS-ISAC (2023). *Phishing Guidance: Stopping the Attack Cycle at Phase One.* https://www.cisa.gov/resources-tools/resources/phishing-guidance-stopping-attack-cycle-phase-one
- CISA. *Secure Our World* (strong passwords, recognize and report phishing, turn on MFA, update software, 4 easy ways). https://www.cisa.gov/secure-our-world
- CISA. *Fact Sheet: Implementing Phishing-Resistant MFA.* https://www.cisa.gov/sites/default/files/publications/fact-sheet-implementing-phishing-resistant-mfa-508c.pdf
- CISA. *Require Strong Passwords*; *Secure Your Business.* https://www.cisa.gov/secure-your-business
- Temoshok et al. (2025). *NIST SP 800-63B-4: Digital Identity Guidelines, Authentication and Authenticator Management.* https://doi.org/10.6028/NIST.SP.800-63B-4
- Lewis et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. NeurIPS.
- Xiao et al. (2023). C-Pack: Packaged resources to advance general Chinese embedding (BGE). arXiv:2309.07597.
- Johnson, Douze, Jegou (2019). Billion-scale similarity search with GPUs (FAISS). IEEE Trans. Big Data.
- Google. Gemini API documentation. https://ai.google.dev/gemini-api/docs
- Documentation: FastEmbed, pypdf, BeautifulSoup, Streamlit, ReportLab. No external code was copied.

## 17. Acknowledgments

CISA and NIST for publishing public guidance, Google for the Gemini free tier, and the maintainers of the open-source libraries used.
