"""Core RAG logic: embeddings, vector store, retrieval and answer generation.

RAG = Retrieval-Augmented Generation:
  1. Retrieval:  find the spec passages most similar to the question (Chroma).
  2. Generation: give those passages to an LLM and ask it to answer from them only.
"""
import json
import time
from functools import lru_cache

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

import config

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


@lru_cache(maxsize=1)
def get_llm():
    """Return the chat model chosen in .env (local Ollama or an OpenAI-compatible API)."""
    if config.LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=config.LLM_MODEL,
            base_url=config.OPENAI_BASE_URL or None,
            api_key=config.OPENAI_API_KEY,
            temperature=0,
        )
    # num_ctx: how many tokens the model can read at once; 4096 fits 4-6 chunks.
    return ChatOllama(model=config.LLM_MODEL, base_url=config.OLLAMA_BASE_URL,
                      temperature=0, num_ctx=4096)


def index_info() -> dict:
    """Settings saved by ingest.py (chunk size, specs, ...). Empty if not built yet."""
    if config.INDEX_INFO.exists():
        return json.loads(config.INDEX_INFO.read_text())
    return {}


def retrieve(question: str, k: int | None = None) -> list[tuple[Document, float]]:
    """Return the k most similar chunks as (document, similarity) pairs, best first."""
    hits = get_vectorstore().similarity_search_with_score(question, k=k or config.TOP_K)
    # Chroma returns a cosine *distance*; similarity = 1 - distance is easier to read.
    return [(doc, 1 - distance) for doc, distance in hits]


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(f"[{i}] {doc.page_content}" for i, doc in enumerate(docs, start=1))


def generate(question: str, docs: list[Document]) -> str:
    """Ask the LLM to answer from the given chunks (LangChain LCEL: prompt | llm | parser)."""
    chain = PROMPT | get_llm() | StrOutputParser()
    return chain.invoke({"context": format_context(docs), "question": question}).strip()


def answer(question: str, k: int | None = None) -> dict:
    """Full RAG: retrieve, then generate. Returns the answer, its sources and the time taken."""
    start = time.time()
    hits = retrieve(question, k)
    docs = [doc for doc, _ in hits]
    text = generate(question, docs)
    return {
        "answer": text,
        "sources": [{"source": doc.metadata["source"], "similarity": sim, "text": doc.page_content}
                    for doc, sim in hits],
        "seconds": round(time.time() - start, 1),
    }
