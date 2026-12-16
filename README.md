# RAN Spec Assistant: RAG over 3GPP 5G Specifications

A question-answering assistant for 5G Radio Access Network (RAN) specifications.
It indexes the official 3GPP documents (TS 38.300 *NR overall description* and
TS 38.401 *NG-RAN architecture*), retrieves the relevant clauses for a question,
and has an LLM answer **only from those clauses, with citations**.
It also ships a test set with metrics and an **MCP server**, so Claude Desktop can
search the specs as a tool.

<!-- Replace this block with a real run of: python ask.py "Which protocol layers does the gNB-DU host?" -->
```
$ python ask.py "Which protocol layers does the gNB-DU host?"

💬 Answer:
<answer with citations like [1]>

📚 Sources:
  [1] TS 38.401 §<clause> <title>  (similarity <score>)
  ...
```

## How it works

```mermaid
flowchart LR
    A[3GPP archive<br/>.zip → .docx] -->|download_specs.py| B[Parse by clause<br/>Heading styles]
    B -->|ingest.py| C[Chunks with labels<br/>TS 38.300 §6.3 ...]
    C -->|nomic-embed-text| D[(Chroma<br/>vector DB)]
    Q[Question] -->|embed| D
    D -->|top-k chunks| P[Prompt: answer only<br/>from context, cite n]
    P --> L[LLM<br/>qwen2.5 local or API]
    L --> R[Answer + sources]
    D -.->|search tool| M[MCP server → Claude Desktop]
```

| Part | Tool |
|---|---|
| Orchestration | LangChain (LCEL: `prompt \| llm \| parser`) |
| Vector database | Chroma (persistent, cosine distance) |
| Embeddings | `nomic-embed-text` via Ollama, with its task prefixes |
| LLM | `qwen2.5:3b` via Ollama (local, free) or any OpenAI-compatible API |
| Document parsing | python-docx (paragraphs + tables, in document order) |
| Tool interface | MCP Python SDK (FastMCP, stdio) |

## Quick start

Requirements: Python 3.11 or 3.12, [Ollama](https://ollama.com/download).

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:3b

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

python check_setup.py        # checks Python, packages, Ollama, data
python download_specs.py     # newest TS 38.300 and TS 38.401 from 3gpp.org
python ingest.py             # parse, chunk, embed, store in Chroma
python ask.py "What is the F1 interface?"
```

### Or run it on Google Colab (free GPU)

Open `colab_run.ipynb` in Colab, choose a **T4 GPU** runtime, run the cells from top to
bottom and upload `ran-spec-rag.zip` when asked. The notebook installs Ollama, builds
the index, runs the evaluation and the experiments, and tests the MCP server with an
MCP client.

## Evaluation

`eval/questions.json` holds 20 questions with reference answers, written from the
specs, plus 2 trap questions whose answers are not in the specs.

| Metric | Meaning |
|---|---|
| Hit@k | Share of questions where a chunk containing all `context_keywords` is in the top k |
| MRR | Mean reciprocal rank of the first relevant chunk |
| Answer accuracy | Share of answers containing all `answer_keywords` (synonyms allowed) |
| Refusal rate | Share of trap questions answered with "Not found" instead of a made-up answer |

```bash
python evaluate.py --check-keywords   # validate the labels against the whole index
python evaluate.py --retrieval-only   # retrieval metrics only, fast
python evaluate.py                    # full run with the LLM
```

Every run writes per-question results to `results/eval_<time>.csv` and appends one
line to `results/experiments.csv`, so settings can be compared
(e.g. `python ingest.py --chunk-size 500`, then `python evaluate.py --k 8`).

### Results

Run on Google Colab (T4 GPU) with the newest TS 38.300 and TS 38.401 versions in the
3GPP archive (December 2026). Embeddings: `nomic-embed-text`.

| Run | Chunk size | k | LLM | Hit@k | MRR | Answer accuracy | Traps refused | s / question |
|---|---|---|---|---|---|---|---|---|
| Baseline | 1000 | 4 | qwen2.5:3b | 75% | 0.69 | 75% (15/20) | 2/2 | 0.9 |
| Larger LLM | 1000 | 4 | qwen2.5:7b | 75% | 0.69 | 75% (15/20) | 2/2 | 2.3 |
| Fewer chunks | 1000 | 1 | – | 65% | 0.65 | – | – | – |
| More chunks | 1000 | 8 | – | 85% | 0.70 | – | – | – |
| Smaller chunks | 500 | 4 | – | 80% | 0.70 | – | – | – |

**What the numbers say**

1. **Retrieval is the bottleneck.** When a relevant chunk was retrieved, the answer was
   correct 15 out of 15 times. All 5 wrong answers came from retrieval misses.
2. **A bigger LLM did not raise accuracy, but it was more faithful.** On one question
   (Q18) the 3B model guessed an answer the passages did not support; the 7B model
   replied "Not found". Both refused both trap questions. The 7B model was ~2.5× slower.
3. **More context raises recall.** Hit rate goes 65% → 75% → 85% for k = 1, 4, 8.
4. **Smaller chunks help definitions.** TS 38.401 §3.1 lists many terms in one clause;
   in a 1000-character chunk the gNB-DU definition is diluted by its neighbours. With
   500-character chunks it is found (Q17), and Hit@4 rises to 80%.

**Retrieval misses at the baseline**

| Question | What was retrieved instead |
|---|---|
| Q06 three RRC states | Procedures for state *transitions* (RRC_INACTIVE → RRC_CONNECTED) |
| Q10 channel coding | Uplink control channel and transport channel clauses; LDPC sits in the "physical-layer processing" steps |
| Q17 gNB-DU layers | Inter-gNB-DU mobility procedures; the definition in §3.1 ranked lower |
| Q18 gNB-CU protocols | Session setup procedures that mention the gNB-CU many times |
| Q20 one cell, one gNB-DU | Architecture overview (§6.1.1) and F1 setup; the sentence is part of the gNB-DU definition in §3.1 |

## Use it from Claude Desktop (MCP)

Claude Desktop → Settings → Developer → Edit Config, then add (use your own paths):

```json
{
  "mcpServers": {
    "3gpp-ran-docs": {
      "command": "/Users/YOU/ran-spec-rag/.venv/bin/python",
      "args": ["/Users/YOU/ran-spec-rag/mcp_server.py"]
    }
  }
}
```

Restart Claude Desktop. It gets two tools: `search_3gpp_specs` (returns cited
clauses) and `ask_3gpp_assistant` (runs this project's full RAG pipeline).

## Design decisions

- **Clause-aware chunking.** 3GPP specs are organised by numbered clauses. The text is
  split by Word heading styles first, then into ~1000-character chunks inside each
  clause. Chunks never mix two clauses.
- **Labelled chunks.** Each chunk starts with `[TS 38.300 §6.3.1 Radio Link Control (RLC) >
  Services and Functions]`. The parent title adds context that a bare "Services and
  Functions" lacks, and the label lets the LLM cite the exact clause.
- **Noise removed.** Cover page, table of contents, Foreword, References and Change
  history are skipped; Word's non-breaking hyphens are normalised (`gNB‑CU` → `gNB-CU`).
- **Embedding prefixes.** `nomic-embed-text` is trained with `search_document:` /
  `search_query:` prefixes; a small wrapper adds them.
- **Grounded prompt.** The LLM must answer only from the passages, cite them, and say
  "Not found in the provided 3GPP documents." otherwise; the trap questions test this.
- **Local first.** Everything runs on a laptop CPU with no API key. Switching to an
  API model is one line in `.env`.

## Project structure

```
config.py           settings (read from .env)
download_specs.py   step 1: download specs from the 3GPP archive
ingest.py           step 2: parse .docx → chunks → Chroma
rag.py              retrieval + generation (used by every other script)
ask.py              step 3: ask in the terminal
evaluate.py         step 4: metrics on eval/questions.json
mcp_server.py       step 5: MCP tool for Claude Desktop
check_setup.py      environment check
colab_run.ipynb     run everything on Google Colab (GPU)
```

## Limitations and next steps

- Keyword-based answer scoring is strict and simple; the `manual_check` column in the
  CSV is for a human review.
- Figures (architecture diagrams) are not read; only their captions.
- English questions work best, since the embedding model is English-only.
- Clause numbers with a letter suffix (e.g. `8.15.1.1a`) are not parsed into the label.
- Planned, each measured against the baseline above:
  one chunk per term in the *Definitions* and *Abbreviations* clauses;
  hybrid search (BM25 keyword search + vectors, merged with reciprocal rank fusion),
  since 3GPP questions are full of exact terms such as `LDPC` or `RRC_IDLE`;
  a cross-encoder re-ranker; more specs (TS 36.300 for LTE, TS 38.331 for RRC).

The 3GPP specifications are downloaded from the public 3GPP archive at run time and are
not stored in this repository.
