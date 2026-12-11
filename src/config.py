"""Central configuration. Everything can be overridden with environment variables / .env."""
import os
from pathlib import Path

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parents[1]


def _path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return float(default)


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return int(default)


# ---- paths
SOURCES_CSV = ROOT / "data" / "sources.csv"
RAW_DIR = _path("RAW_DIR", ROOT / "data" / "raw")
INDEX_DIR = _path("INDEX_DIR", ROOT / "index")
RESULTS_DIR = _path("RESULTS_DIR", ROOT / "results")
REPORTS_DIR = _path("REPORTS_DIR", ROOT / "reports")
EVAL_QUESTIONS = _path("EVAL_QUESTIONS", ROOT / "eval" / "questions.csv")
MODEL_CACHE_DIR = _path("MODEL_CACHE_DIR", ROOT / ".model_cache")

# ---- indexing / retrieval
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
CHUNK_CHARS = _int("CHUNK_CHARS", 900)
CHUNK_OVERLAP = _int("CHUNK_OVERLAP", 150)
TOP_K = _int("TOP_K", 4)
MIN_SCORE = _float("MIN_SCORE", 0.50)  # best-passage cosine similarity below this => abstain

# ---- LLM (Gemini)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
LLM_MAX_OUTPUT_TOKENS = _int("LLM_MAX_OUTPUT_TOKENS", 2048)
LLM_MIN_INTERVAL = _float("LLM_MIN_INTERVAL", 6.0)  # seconds between calls (free-tier friendly)
LLM_MAX_RETRIES = _int("LLM_MAX_RETRIES", 3)

# ---- report front page
AUTHOR_NAME = os.getenv("AUTHOR_NAME", "Joel Mathew")
AUTHOR_AFFILIATION = os.getenv("AUTHOR_AFFILIATION", "AI Internship Final Project - Week 3 (Generative AI / RAG)")

ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"
