"""Settings. Every value can be overridden with an environment variable or a .env file."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data" / "courses"))   # one sub-folder per course
INDEX_DIR = Path(os.getenv("INDEX_DIR", ROOT / "index"))            # vector DB + chunk store

# ---- Embeddings ----
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # bge query instruction

# ---- LLM ----
# "local": Hugging Face model on your own GPU/CPU, no API key.
# "api":   any OpenAI-compatible endpoint (Groq, OpenAI, Ollama, LM Studio).
LLM_API_KEY = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY", "")
LLM_BACKEND = os.getenv("LLM_BACKEND", "api" if LLM_API_KEY else "local")
LOCAL_MODEL = os.getenv("LOCAL_MODEL", "Qwen/Qwen2.5-3B-Instruct")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
API_MODEL = os.getenv("API_MODEL", "openai/gpt-oss-120b")

# ---- Chunking ----
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 120))       # words per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 20))  # words shared by neighbouring chunks

# ---- Agent limits ----
MAX_TOOL_CALLS = int(os.getenv("MAX_TOOL_CALLS", 6))
MAX_REFINE_ROUNDS = int(os.getenv("MAX_REFINE_ROUNDS", 1))
TOP_K = int(os.getenv("TOP_K", 5))
