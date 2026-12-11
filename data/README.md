# Data folder

Holds the knowledge-base manifest and (after download) the source documents. For setup, method and results see the [root README](../README.md).

## Files

| File | Purpose | In Git? |
|---|---|---|
| `sources.csv` | list of documents: `doc_id`, title, publisher, URL, type (pdf / html), notes | yes |
| `raw/` | the downloaded PDF and HTML files | **no** (git-ignored, re-created by the download script) |

## Knowledge base

Public guidance from CISA (including joint CISA / NSA / FBI / MS-ISAC publications) and NIST:

| doc_id | Document | Publisher |
|---|---|---|
| `cisa_phishing_guidance` | Phishing Guidance: Stopping the Attack Cycle at Phase One | CISA / NSA / FBI / MS-ISAC |
| `cisa_sow_4_easy_ways` | Secure Our World: 4 Easy Ways to Stay Safe Online | CISA |
| `cisa_phishing_resistant_mfa` | Fact Sheet: Implementing Phishing-Resistant MFA | CISA |
| `cisa_sow_strong_passwords` | Secure Our World: Use Strong Passwords | CISA |
| `cisa_sow_recognize_report_phishing` | Secure Our World: Recognize and Report Phishing | CISA |
| `cisa_sow_turn_on_mfa` | Secure Our World: Turn on MFA | CISA |
| `cisa_sow_update_software` | Secure Our World: Update Software | CISA |
| `cisa_require_strong_passwords` | Require Strong Passwords | CISA |
| `cisa_secure_your_business` | Secure Your Business | CISA |
| `nist_sp_800_63b_4` | NIST SP 800-63B-4: Authentication and Authenticator Management | NIST |

## How to get the documents

**Automatic (recommended):** `python -m src.fetch_sources`. It saves each file as `data/raw/<doc_id>.pdf` or `.html` and writes `results/fetch_log.csv` (status, size, SHA-256, retrieval time).

**Manual fallback:** if a download fails (some sites block scripts), open the URL from `sources.csv` in a browser, save the page or PDF as `data/raw/<doc_id>.pdf` (or `.html`; for web pages use *Save as, Webpage HTML only*), then run `python -m src.build_index`.

## Adding or changing documents

1. Add a row to `sources.csv` (unique `doc_id`, `type` = `pdf` or `html`, a public URL you are allowed to use).
2. `python -m src.fetch_sources`, then `python -m src.build_index`.
3. Add evaluation questions for it in `eval/questions.csv`.

## Terms of use and citation

These are public government documents. Each publisher's page states its own terms of use; check them before redistributing, and do not commit the raw files. Every document is cited in the root README (section 16) and in the project report. No personal or private data is included.

## Quick check

After building the index: `results/kb_sources.csv` lists pages and chunks per document and `results/kb_stats.json` gives totals. A document with 0 chunks was skipped (scanned PDF, blocked download or empty page).
