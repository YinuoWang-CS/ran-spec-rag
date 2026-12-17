"""Core RAG logic: embeddings, vector store, retrieval and answer generation.

RAG = Retrieval-Augmented Generation:
  1. Retrieval:  find the spec passages that best match the question.
  2. Generation: give those passages to an LLM and ask it to answer from them only.

Retrieval has four modes:
  vector   meaning-based search with embeddings in Chroma (v1)
  keyword  BM25: classic word-matching search, good for exact terms like "LDPC" (v2)
  hybrid   run both and merge the two rankings with Reciprocal Rank Fusion (v2)
  rerank   run both, then a cross-encoder reads the question with each candidate
           and scores it; the best-scored chunks win (v3)
"""
import json
import re
import time
from functools import lru_cache

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from rank_bm25 import BM25Okapi

import config

RETRIEVERS = ("vector", "keyword", "hybrid", "rerank")

# Common English words that carry no meaning for search
STOPWORDS = set("""a an and are as at be by can do does for from has have how in is it its
of on or that the their there these this to was what when where which who why will with
you your into than then them they not no yes about between used use""".split())

NOT_FOUND = "Not found in the provided 3GPP documents."

SYSTEM_PROMPT = f"""You are an assistant for 3GPP Radio Access Network (RAN) specifications.
Answer the question using ONLY the numbered context passages.
Rules:
- Cite the passages you used, like [1] or [2][3].
- If the passages do not contain the answer, reply exactly: "{NOT_FOUND}"
- Be concise: at most 5 sentences or a short list.
- Use the exact technical terms from the specifications."""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "Context passages:\n{context}\n\nQuestion: {question}"),
])


class PrefixedEmbeddings(Embeddings):
    """Adds the task prefixes that nomic-embed-text was trained with.

    The model expects "search_document: " in front of stored texts and
    "search_query: " in front of questions. Without them retrieval gets worse.
    """

    def __init__(self, base: Embeddings, doc_prefix: str, query_prefix: str):
        self.base = base
        self.doc_prefix = doc_prefix
        self.query_prefix = query_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.base.embed_documents([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.base.embed_query(self.query_prefix + text)


def get_embeddings() -> Embeddings:
    base = OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL)
    if "nomic" in config.EMBED_MODEL:
        return PrefixedEmbeddings(base, "search_document: ", "search_query: ")
    return base


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    """Open (or create) the Chroma collection stored in data/chroma/."""
    return Chroma(
        collection_name=config.COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},  # cosine distance: 0 = same meaning
        client_settings=chromadb.config.Settings(anonymized_telemetry=False),
    )


def get_chat_model(model: str, temperature: float = 0, json_mode: bool = False):
    """A chat model from .env's provider: local Ollama or an OpenAI-compatible API.
    json_mode asks the model to reply with JSON only (used by make_synthetic.py)."""
    if config.LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        return ChatOpenAI(model=model, base_url=config.OPENAI_BASE_URL or None,
                          api_key=config.OPENAI_API_KEY, temperature=temperature,
                          model_kwargs=extra)
    # num_ctx: how many tokens the model can read at once; 4096 fits 4-6 chunks.
    return ChatOllama(model=model, base_url=config.OLLAMA_BASE_URL, temperature=temperature,
                      num_ctx=4096, format="json" if json_mode else None)


@lru_cache(maxsize=1)
def get_llm():
    """The chat model that writes the answers (LLM_MODEL in .env)."""
    return get_chat_model(config.LLM_MODEL)


def index_info() -> dict:
    """Settings saved by ingest.py (chunk size, specs, ...). Empty if not built yet."""
    if config.INDEX_INFO.exists():
        return json.loads(config.INDEX_INFO.read_text())
    return {}


def tokenize(text: str) -> list[str]:
    """Split text into lowercase words for BM25. Keeps 3GPP terms whole
    (gNB-DU, RRC_IDLE) and removes a plural 's' so 'states' matches 'state'."""
    words = []
    for word in re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower()):
        if word in STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 2 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    return words


@lru_cache(maxsize=1)
def get_bm25() -> tuple[BM25Okapi | None, list[Document]]:
    """Build the BM25 keyword index from all chunks stored in Chroma (takes ~1 s)."""
    data = get_vectorstore().get(include=["documents", "metadatas"])
    docs = [Document(page_content=text, metadata=meta, id=doc_id)
            for doc_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"])]
    if not docs:
        return None, []
    return BM25Okapi([tokenize(doc.page_content) for doc in docs]), docs


def vector_search(question: str, n: int) -> list[tuple[Document, float]]:
    hits = get_vectorstore().similarity_search_with_score(question, k=n)
    # Chroma returns a cosine *distance*; similarity = 1 - distance is easier to read.
    return [(doc, 1 - distance) for doc, distance in hits]


def keyword_search(question: str, n: int) -> list[tuple[Document, float]]:
    bm25, docs = get_bm25()
    if bm25 is None:
        return []
    scores = bm25.get_scores(tokenize(question))
    best = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:n]
    return [(docs[i], float(scores[i])) for i in best if scores[i] > 0]


def hybrid_search(question: str, n: int) -> list[tuple[Document, float]]:
    """Reciprocal Rank Fusion: a chunk gets 1 / (60 + rank) from each list it is in.
    Chunks ranked high by both methods win. Only ranks are used, so the two very
    different score scales (cosine vs BM25) never have to be compared."""
    pool = max(config.HYBRID_POOL, n)
    fused, chunks = {}, {}
    for results in (vector_search(question, pool), keyword_search(question, pool)):
        for rank, (doc, _) in enumerate(results, start=1):
            key = doc.id or doc.page_content
            chunks[key] = doc
            fused[key] = fused.get(key, 0.0) + 1 / (config.RRF_K + rank)
    best = sorted(fused, key=fused.get, reverse=True)[:n]
    return [(chunks[key], fused[key]) for key in best]


@lru_cache(maxsize=1)
def get_reranker():
    """Load the cross-encoder once (downloads ~1 GB the first time)."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as error:
        raise SystemExit("❌ The rerank mode needs sentence-transformers: "
                         "pip install -r requirements-rerank.txt") from error
    return CrossEncoder(config.RERANK_MODEL, max_length=512)


def rerank_search(question: str, n: int) -> list[tuple[Document, float]]:
    """Re-ranking: take the top candidates of BOTH searches, then let a cross-encoder
    read the question together with each candidate and score how well it answers it.
    Every candidate is judged on its own, so a chunk found by only one search is not
    pushed out just because the other search missed it (the RRF problem seen in v2)."""
    pool = max(config.HYBRID_POOL, n)
    candidates = {}
    for results in (vector_search(question, pool), keyword_search(question, pool)):
        for doc, _ in results:
            candidates.setdefault(doc.id or doc.page_content, doc)
    docs = list(candidates.values())
    if not docs:
        return []
    scores = get_reranker().predict([(question, doc.page_content) for doc in docs],
                                    show_progress_bar=False)
    best = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:n]
    return [(docs[i], float(scores[i])) for i in best]


def retrieve(question: str, k: int | None = None,
             mode: str | None = None) -> list[tuple[Document, float]]:
    """Return the k best chunks as (document, score) pairs, best first.
    The score depends on the mode: cosine similarity, BM25, RRF or cross-encoder score."""
    k = k or config.TOP_K
    mode = mode or config.RETRIEVER
    if mode == "vector":
        return vector_search(question, k)
    if mode == "keyword":
        return keyword_search(question, k)
    if mode == "hybrid":
        return hybrid_search(question, k)
    if mode == "rerank":
        return rerank_search(question, k)
    raise ValueError(f"RETRIEVER must be one of {', '.join(RETRIEVERS)}, not {mode!r}")


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(f"[{i}] {doc.page_content}" for i, doc in enumerate(docs, start=1))


def generate(question: str, docs: list[Document]) -> str:
    """Ask the LLM to answer from the given chunks (LangChain LCEL: prompt | llm | parser)."""
    chain = PROMPT | get_llm() | StrOutputParser()
    return chain.invoke({"context": format_context(docs), "question": question}).strip()


def answer(question: str, k: int | None = None, mode: str | None = None) -> dict:
    """Full RAG: retrieve, then generate. Returns the answer, its sources and the time taken."""
    start = time.time()
    hits = retrieve(question, k, mode)
    docs = [doc for doc, _ in hits]
    text = generate(question, docs)
    return {
        "answer": text,
        "sources": [{"source": doc.metadata["source"], "score": score, "text": doc.page_content}
                    for doc, score in hits],
        "seconds": round(time.time() - start, 1),
    }
