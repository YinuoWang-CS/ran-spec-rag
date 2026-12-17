"""Step 0: check that everything is installed. Run it whenever something fails.

Usage:
    python check_setup.py
"""
import importlib
import json
import platform
import sys
import urllib.request

import config

ok = True


def report(passed: bool, message: str, fix: str = "") -> None:
    global ok
    ok = ok and passed
    print(("✅ " if passed else "❌ ") + message)
    if not passed and fix:
        print("   👉 " + fix)


# 1. Python version (Chroma needs onnxruntime; on Intel Macs it only exists for <= 3.12)
v = sys.version_info
intel_mac = sys.platform == "darwin" and platform.machine() == "x86_64"
newest = (3, 12) if intel_mac else (3, 13)
report((3, 10) <= (v.major, v.minor) <= newest, f"Python {v.major}.{v.minor}",
       "Use Python 3.11: brew install python@3.11, then make the .venv again with python3.11")

# 2. Packages
for module in ["langchain_core", "langchain_text_splitters", "langchain_chroma",
               "langchain_ollama", "chromadb", "rank_bm25", "docx", "dotenv", "mcp"]:
    try:
        importlib.import_module(module)
        report(True, f"package {module}")
    except ImportError:
        report(False, f"package {module} missing", "pip install -r requirements.txt")

# 2b. Optional: re-ranker (only needed for --retriever rerank)
try:
    importlib.import_module("sentence_transformers")
    print("✅ optional: sentence-transformers (rerank mode available)")
except ImportError:
    print("ℹ️  optional: sentence-transformers not installed (only needed for rerank mode: "
          "pip install -r requirements-rerank.txt)")

# 3. Ollama running, models pulled
try:
    with urllib.request.urlopen(config.OLLAMA_BASE_URL + "/api/tags", timeout=5) as response:
        models = [m["name"] for m in json.load(response)["models"]]
    report(True, f"Ollama running at {config.OLLAMA_BASE_URL}")
    needed = [config.EMBED_MODEL] + ([config.LLM_MODEL] if config.LLM_PROVIDER == "ollama" else [])
    for name in needed:
        found = any(m == name or m == name + ":latest" for m in models)
        report(found, f"Ollama model {name}", f"ollama pull {name}")
except OSError:
    report(False, "Ollama not reachable", "Open the Ollama app (or run: ollama serve)")

# 4. API key, only if an online LLM is chosen
if config.LLM_PROVIDER == "openai":
    report(bool(config.OPENAI_API_KEY), f"API key for {config.LLM_MODEL}",
           "Put OPENAI_API_KEY=... in .env")

# 5. Data and index
docx_files = sorted(p.name for p in config.RAW_DIR.glob("*.docx")) if config.RAW_DIR.exists() else []
report(bool(docx_files), f"spec files: {', '.join(docx_files) or 'none'}",
       "python download_specs.py")
report(config.INDEX_INFO.exists(), "vector index built", "python ingest.py")

print("\n🎉 All good!" if ok else "\nFix the ❌ items above, then run this check again.")
