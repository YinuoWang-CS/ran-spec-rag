"""Step 5 (optional): offer the 3GPP search as an MCP tool.

MCP (Model Context Protocol) is a standard way to give an AI app new tools.
Once this server is added to Claude Desktop, Claude can call `search_3gpp_specs`
by itself whenever you ask about 5G RAN, and quote the spec clauses it found.

Claude Desktop starts this file itself (see README), so you don't run it by hand.
Test run: `python mcp_server.py` should wait silently; press Ctrl+C to stop.
Note: an MCP server talks through stdout, so nothing in this file may print().
"""
from mcp.server.fastmcp import FastMCP

import rag

mcp = FastMCP("3gpp-ran-docs")


@mcp.tool()
def search_3gpp_specs(query: str, k: int = 5) -> str:
    """Search the indexed 3GPP RAN specifications (by default TS 38.300 NR overall
    description and TS 38.401 NG-RAN architecture) and return the most relevant
    passages with their spec and clause numbers. Uses the search method set in
    .env (hybrid by default: keywords + meaning). Write the query in English, e.g.
    "gNB-DU functions" or "RRC_INACTIVE state".
    """
    hits = rag.retrieve(query, k=max(1, min(k, 10)))
    if not hits:
        return "The index is empty. Run ingest.py first."
    return "\n\n---\n\n".join(
        f"[{i}] (score {score:.3f})\n{doc.page_content}" for i, (doc, score) in enumerate(hits, 1)
    )


@mcp.tool()
def ask_3gpp_assistant(question: str) -> str:
    """Answer a question with this project's own RAG pipeline (retrieval + the
    local LLM set in .env). Slower than search_3gpp_specs; use it to show the
    project's own answer."""
    result = rag.answer(question)
    sources = "\n".join(f"[{i}] {s['source']}" for i, s in enumerate(result["sources"], 1))
    return f"{result['answer']}\n\nSources:\n{sources}"


if __name__ == "__main__":
    mcp.run()  # stdio transport: Claude Desktop sends requests through stdin/stdout
