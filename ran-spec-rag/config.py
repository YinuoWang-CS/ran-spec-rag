"""All project settings in one place.

Values come from the .env file (copy .env.example to .env).
A value set on the command line, e.g. `TOP_K=8 python ask.py`, wins over .env.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Folder that contains this file. All paths are built from it, so the scripts
# work no matter which folder you start them from (needed for the MCP server).
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# ---- Folders and files ----
RAW_DIR = BASE_DIR / "data" / "raw"            # downloaded 3GPP .zip / .docx files
CHROMA_DIR = BASE_DIR / "data" / "chroma"      # the vector database lives here
INDEX_INFO = CHROMA_DIR / "index_info.json"    # how the index was built
EVAL_FILE = BASE_DIR / "eval" / "questions.json"                  # hand-written test set
SYNTHETIC_FILE = BASE_DIR / "eval" / "synthetic_questions.json"    # LLM-generated test set (v3)
RESULTS_DIR = BASE_DIR / "results"

# ---- Which 3GPP specifications to use ----
# TS 38.300 = NR and NG-RAN overall description (the "big picture" of 5G RAN)
# TS 38.401 = NG-RAN architecture (gNB-CU / gNB-DU split, F1 and E1 interfaces)
SPECS = [s.strip() for s in os.getenv("SPECS", "38.300,38.401").split(",") if s.strip()]

# ---- Embedding model (always local, through Ollama) ----
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# ---- LLM that writes the answer ----
# "ollama"  = free, runs on your Mac (default)
# "openai"  = any OpenAI-compatible API (OpenAI, DeepSeek, Groq, ...)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# ---- Chunking and retrieval ----
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))        # characters per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))   # characters shared by neighbours
TOP_K = int(os.getenv("TOP_K", "4"))                     # chunks sent to the LLM
COLLECTION = os.getenv("COLLECTION", "ran_specs")        # table name inside Chroma

# ---- Retrieval method ----
# "vector"  = meaning-based search with embeddings (v1 behaviour)
# "keyword" = BM25 word-matching search (v2)
# "hybrid"  = both, merged with Reciprocal Rank Fusion (v2, default)
# "rerank"  = both, then a cross-encoder model re-scores every candidate (v3)
RETRIEVER = os.getenv("RETRIEVER", "hybrid").lower()
HYBRID_POOL = int(os.getenv("HYBRID_POOL", "20"))   # candidates taken from each method
RRF_K = 60                                          # standard constant in the RRF formula
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")

# ---- Model that writes the generated test questions (v3, make_synthetic.py) ----
GEN_MODEL = os.getenv("GEN_MODEL", "qwen2.5:7b" if LLM_PROVIDER == "ollama" else LLM_MODEL)
