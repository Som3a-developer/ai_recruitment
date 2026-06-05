"""
config.py
---------
Central configuration for the AI Recruitment System.
Change PROVIDER, API keys, and model names here — affects the entire app.
"""

import os
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
RESUME_DIR = BASE_DIR / "resumes"
FAISS_DIR  = BASE_DIR / "faiss_index"

RESUME_DIR.mkdir(exist_ok=True)
FAISS_DIR.mkdir(exist_ok=True)

# ── API Keys — paste yours here ───────────────────────────────────────────────
GEMINI_API_KEY  = "AIza..."          # ← from aistudio.google.com/app/apikey
PINECONE_API_KEY = "pcsk_..."        # ← from app.pinecone.io
PINECONE_INDEX_NAME = "recruitment"  # ← will be auto-created if not exists

# Auto-override from .env file if present
_env_file = BASE_DIR / ".env"
if _env_file.exists():
    for _line in _env_file.read_text().splitlines():
        _line = _line.strip()
        if "=" not in _line or _line.startswith("#"):
            continue
        _k, _v = _line.split("=", 1)
        _v = _v.strip().strip('"').strip("'")
        if _k == "GEMINI_API_KEY"    and _v: GEMINI_API_KEY     = _v
        if _k == "PINECONE_API_KEY"  and _v: PINECONE_API_KEY   = _v
        if _k == "PINECONE_INDEX_NAME" and _v: PINECONE_INDEX_NAME = _v

# Auto-override from system environment (highest priority)
if os.getenv("GEMINI_API_KEY"):     GEMINI_API_KEY     = os.getenv("GEMINI_API_KEY")
if os.getenv("PINECONE_API_KEY"):   PINECONE_API_KEY   = os.getenv("PINECONE_API_KEY")
if os.getenv("PINECONE_INDEX_NAME"):PINECONE_INDEX_NAME= os.getenv("PINECONE_INDEX_NAME")

# ── Models ───────────────────────────────────────────────────────────────────
EMBEDDING_MODEL  = "models/gemini-embedding-001"   # free Gemini embedding (768-dim)
LLM_MODEL        = "gemini-2.5-flash"            # ← updated to 2.5-flash
LLM_TEMPERATURE  = 0.2
MAX_TOKENS       = 2000
PINECONE_DIM     = 3072                           # matches text-embedding-004

# ── SQLite ───────────────────────────────────────────────────────────────────
DB_PATH = str(BASE_DIR / "recruitment.db")

# ── RAG / Pinecone ───────────────────────────────────────────────────────────
DEFAULT_TOP_K                = 3
DEFAULT_SIMILARITY_THRESHOLD = 0.30

# ── Scoring weights (must sum to 1.0) ────────────────────────────────────────
SCORING_WEIGHTS = {
    "skill_match":       0.35,
    "experience":        0.25,
    "education":         0.20,
    "certifications":    0.10,
    "keyword_relevance": 0.10,
}

# ── LangGraph routing options ────────────────────────────────────────────────
ROUTE_OPTIONS = ["rank", "report", "shortlist"]
DEFAULT_ROUTE  = "rank"
