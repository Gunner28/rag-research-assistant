"""Central configuration for the RAG assistant.

All tunables live here so the rest of the codebase stays declarative.
Secrets come from the environment — never hardcode an API key.
"""
from __future__ import annotations

import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path = _PROJECT_ROOT / ".env") -> None:
    """Populate os.environ from a .env file, if one exists.

    Written by hand rather than pulling in python-dotenv: it is a dozen
    lines and keeps the dependency list honest. Real environment variables
    always win, so `GEMINI_API_KEY=... python cli.py ask` still overrides
    the file.
    """
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv()

# --- Generation (Google Gemini, free tier) ---
# Gemini's "flash" models are fast, strong, and covered by a generous free
# tier — a good default for RAG answer synthesis. If this exact model ID is
# ever retired, override it with the GEMINI_MODEL env var (see the model list
# at https://ai.google.dev/gemini-api/docs/models).
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
MAX_TOKENS = 4096

# --- Embeddings (local, no API key needed) ---
# all-MiniLM-L6-v2: 384-dim, fast, runs on CPU. Good baseline for retrieval.
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DIM = 384

# --- Chunking ---
CHUNK_SIZE = 1000          # characters per chunk (approximate)
CHUNK_OVERLAP = 150        # characters of overlap between adjacent chunks

# --- Retrieval ---
TOP_K = 5                  # number of chunks to retrieve per query

# --- Persistence ---
DATA_DIR = Path(os.environ.get("RAG_DATA_DIR", _PROJECT_ROOT / "data"))
INDEX_PATH = DATA_DIR / "faiss.index"
STORE_PATH = DATA_DIR / "store.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)


def require_api_key() -> str:
    """Return the Gemini API key or raise a clear error.

    Get a free key at https://aistudio.google.com/apikey and set it in the
    environment before launching the app. Both GEMINI_API_KEY and the older
    GOOGLE_API_KEY are accepted.
    """
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Get a free key at "
            "https://aistudio.google.com/apikey, then set it:\n"
            '  PowerShell:  $env:GEMINI_API_KEY = "your-key"\n'
            "  bash/zsh:    export GEMINI_API_KEY=your-key"
        )
    return key
