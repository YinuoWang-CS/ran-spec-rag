# RAN Spec Assistant: RAG over 3GPP 5G Specifications

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YinuoWang-CS/ran-spec-rag/blob/main/ran-spec-rag/colab_run.ipynb)

A question-answering assistant for 5G Radio Access Network (RAN) specifications.
It indexes the official 3GPP documents (TS 38.300 *NR overall description* and
TS 38.401 *NG-RAN architecture*), retrieves the relevant clauses for a question with
**hybrid search** (BM25 keywords + vector embeddings, optionally re-ranked by a
cross-encoder), and has an LLM answer **only from those clauses, with citations**.

It is measured on two test sets (40 hand-written questions in two wordings, and
160 LLM-generated questions), compared with **confidence intervals and McNemar
tests**, and ships an **MCP server**, so Claude Desktop can search the specs as a tool.

Example from the evaluation run (`results/eval_20261217_080940_split_rerank.csv`):

```
Question: Which protocol layers does the gNB-DU host?

Answer:   The gNB-DU hosts RLC, MAC, and PHY layers of the gNB or en-gNB. [1]

Sources:  [1] TS 38.401 §3.1 Definitions
          [2] TS 38.401 §3.1 Definitions
          [3] TS 38.401 §6.1.1 Overall Architecture of NG-RAN
          [4] TS 38.401 §3.1 Definitions
```

**Headline results** (details below):

- On the original 20 questions written with 3GPP terms, retrieval Hit@4 rose from
  **75% (v1, vector search) to 100% (v3, re-ranking)** and answer accuracy from
  **75% to 90%**.
- All 5 trap questions (answers not in the specs) were refused with "Not found" in
  every one of the 9 v3 runs: **45 of 45**.
- The same questions in everyday words ("a 5G phone" instead of "UE") are much
  harder: Hit@4 drops to **5–25%**. This vocabulary gap, not the choice of search
  method, is the main remaining weakness.
- With an instruction hidden in the retrieved text, the assistant followed it in **17 of 80** trials, and in
  **9 of 80** with rules in the prompt and a check in code (not statistically significant). All 9 were false
  facts ([prompt injection test](injection_test/)).
- In a second test with 20 false facts, fine-tuning the small model with DPO lowered the false answers from
  **26 to 3 of 80** (facts written as orders) and from **40 to 21 of 80** (plain sentences). Normal questions stayed
  at 19 of 20 right. It is one model, trained once ([round 2](injection_test/round2/)).

## How it works

```mermaid
flowchart LR
    A[3GPP archive<br/>.zip → .docx] -->|download_specs.py| B[Parse by clause<br/>Heading styles]
    B -->|ingest.py| C[Chunks with labels<br/>TS 38.300 §6.3 ...]
    C -->|nomic-embed-text| D[(Chroma<br/>vector DB)]
    C -->|tokenize| K[(BM25<br/>keyword index)]
    Q[Question] --> D
    Q --> K
    D -->|top 20| F[hybrid: Reciprocal<br/>Rank Fusion]
    K -->|top 20| F
    D -->|top 20| X[rerank: cross-encoder<br/>scores every candidate]
    K -->|top 20| X
    F -->|top-k chunks| P[Prompt: answer only<br/>from context, cite n]
    X -->|top-k chunks| P
    P --> L[LLM<br/>qwen2.5 local or API]
    L --> R[Answer + sources]
    F -.->|search tool| M[MCP server → Claude Desktop]
```

| Part | Tool |
|---|---|
| Orchestration | LangChain (LCEL: `prompt \| llm \| parser`) |
| Vector database | Chroma (persistent, cosine distance) |
| Keyword search | BM25 (`rank_bm25`), merged with vector results by Reciprocal Rank Fusion |
| Re-ranker (optional) | cross-encoder `BAAI/bge-reranker-base` (sentence-transformers) |
| Statistics | bootstrap confidence intervals, exact McNemar test, Holm correction |
| Embeddings | `nomic-embed-text` via Ollama, with its task prefixes |
| LLM | `qwen2.5:3b` via Ollama (local, free) or any OpenAI-compatible API |
| Document parsing | python-docx (paragraphs + tables, in document order) |
| Tool interface | MCP Python SDK (FastMCP, stdio) |

## Quick start

All code and the paths below are in the `ran-spec-rag/` folder of this repository.

Requirements: Python 3.11 or 3.12, [Ollama](https://ollama.com/download).

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:3b

git clone https://github.com/YinuoWang-CS/ran-spec-rag.git
cd ran-spec-rag/ran-spec-rag      # the code is in the inner folder

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-rerank.txt   # optional: re-ranker (installs PyTorch)
# no .env file needed: config.py has working defaults

python check_setup.py        # checks Python, packages, Ollama, data
python download_specs.py     # newest TS 38.300 and TS 38.401 from 3gpp.org
python ingest.py             # parse, chunk, embed, store in Chroma
python ask.py "What is the F1 interface?"
```

### Or run it on Google Colab (free GPU)

Click **Open in Colab** above, choose a **T4 GPU** runtime and **Run all**. The notebook
clones this repository, installs Ollama, builds the index, reruns the evaluation and the
whole ablation study (about 30 minutes), and tests the MCP server with an MCP client.

## Evaluation

Two test sets:

| Test set | Questions | A chunk counts as relevant if | Scored |
|---|---|---|---|
| `eval/questions.json` (hand-written) | 20 questions with 3GPP terms (`spec`) + the same 20 in everyday words (`plain`) + 5 trap questions | it contains every word in `context_keywords` | search and answers |
| `eval/synthetic_questions.json` (generated by `make_synthetic.py`) | 160: for 80 random chunks, one `spec` and one `plain` question written by qwen2.5:7b | it comes from the clause the question was written from | search |

| Metric | Meaning |
|---|---|
| Hit@k | Share of questions with a relevant chunk in the top k, with a 95% bootstrap confidence interval |
| MRR | Mean reciprocal rank of the first relevant chunk |
| Answer accuracy | Share of answers containing all `answer_keywords` (synonyms allowed) |
| Refusal rate | Share of trap questions answered with "Not found" instead of a made-up answer |

```bash
python evaluate.py --check-keywords                    # validate the labels against the whole index
python evaluate.py --retrieval-only                    # retrieval metrics only, fast
python evaluate.py --retriever rerank --tag my_test    # full run, pick the search method, name the run
python make_synthetic.py                               # generate the larger test set (once)
python evaluate.py --questions eval/synthetic_questions.json --tag syn_test
python compare.py my_test syn_test ...                 # confidence intervals + McNemar tests
```

Every run writes per-question results to `results/eval_<time>_<tag>.csv` and appends one
line to `results/experiments.csv`. Questions whose label matches no chunk are left out and
listed, so a wrong label never counts as a miss for every method.

### v3 results (final)

Google Colab (T4 GPU), k = 4, chunk size 1000, answers by qwen2.5:3b.
Hand-written set: 40 questions (20 `spec` + 20 `plain`) and 5 traps.
Generated set: 160 questions (80 `spec` + 80 `plain`) from 80 chunks in 74 clauses.
The table shows the index with one chunk per definition (the default); the index without
the split gave the same picture (last row of the next table).

| Search | Hand-written Hit@4 (95% CI) | spec / plain | Answer accuracy | spec / plain | Generated Hit@4 (95% CI) | spec / plain | Generated MRR |
|---|---|---|---|---|---|---|---|
| vector | 50% (35–65%) | 85% / 15% | 50% | 85% / 15% | 77.5% (71–84%) | 95% / 60% | 0.68 |
| keyword (BM25) | 47.5% (33–62%) | 85% / 10% | 45% | 75% / 15% | 81.9% (76–88%) | 96% / 68% | 0.70 |
| **hybrid (default)** | 47.5% (33–62%) | 85% / 10% | 50% | 80% / 20% | **84.4%** (79–89%) | 96% / 72.5% | 0.75 |
| rerank | **60%** (45–75%) | **100%** / 20% | **57.5%** | **90%** / 25% | **84.4%** (79–89%) | 97.5% / 71% | **0.76** |

Trap questions refused: 5/5 in every run. Re-ranking costs about 0.8 s per question on a
T4 GPU, against about 0.06 s for hybrid search, and needs PyTorch.

**Which differences are real?** (`compare.py`: exact McNemar test, Holm-corrected)

| Comparison | Only A right | Only B right | p (Holm) | Verdict |
|---|---|---|---|---|
| Generated set: vector vs hybrid | 2 | 13 | 0.044 | hybrid better ✅ |
| Generated set, plain questions: vector vs hybrid | 1 | 11 | 0.038 | hybrid better ✅ |
| Hand-written answers, no-split index: vector vs rerank | 0 | 9 | 0.023 | rerank better ✅ |
| Generated set: hybrid vs rerank | 7 | 7 | 1.000 | no difference |
| Hand-written Hit@4: hybrid vs rerank | 0 | 5 | 0.375 | not significant |
| Definition split vs no split (12 comparisons) | – | – | ≥ 0.25 | no measurable effect |

**What v3 says**

1. **Wording matters more than the search method.** Every method finds the right chunk
   for 85–100% of hand-written `spec` questions, but for only 5–25% of the same questions
   in everyday words. The user's words ("a 5G phone", "the part close to the antenna")
   do not appear in the specs ("UE", "gNB-DU"), and neither BM25 nor the general-purpose
   embedding model bridges that gap.
2. **Hybrid search is the safe default.** It is the only method that beats vector search
   significantly on the larger generated set, including its `plain` questions, at no
   extra cost.
3. **Re-ranking was the most accurate, but not significantly better than hybrid.** It was
   best on the hand-written set (100% Hit@4 on `spec` questions), and on the index without
   the split its answers were significantly more accurate than vector search (9 vs 0).
   Against hybrid search the difference is not significant, and on the generated set the
   two tie. It stays an option for when a GPU is available.
4. **The v2 finding "BM25 alone is best" did not hold up.** BM25 is excellent on
   spec-worded questions (95% Hit@4 on the 20 original questions) but weak on everyday
   wording (5–10%). The v2 test set only had spec-worded questions.
5. **Definition split: no measurable effect.** It still helps vector search on the two
   definition questions (Q17, Q18), but across 12 comparisons no difference is
   significant. It stays on because it never hurt significantly.
6. **LLM-written "plain" questions are not very plain.** On average 44% of their words
   appear in the source chunk (73% for `spec`), and many still contain terms such as
   gNB-DU or AMF. The hand-written ones avoid those terms. That is why the generated
   `plain` questions are much easier (60–72.5% Hit@4) than the hand-written ones (5–25%).
7. **Noise is real.** The default setting run twice (`step7`, `split_hybrid`) gave 45% and
   50% answer accuracy: the 3B model's answers vary between runs even at temperature 0.

Earlier results are kept in `results/archive/v1` and `results/archive/v2`.

### v2 results: ablation

Google Colab (T4 GPU), same 20 questions + 2 trap questions, chunk size 1000, k = 4,
qwen2.5:3b. Each v2 change switched on separately.

| Definitions split | Search | Hit@4 | MRR | Answer accuracy | Traps refused |
|---|---|---|---|---|---|
| no | vector (= v1) | 75% | 0.69 | 75% (15/20) | 2/2 |
| no | **keyword (BM25)** | **95%** | **0.78** | **90% (18/20)** | 2/2 |
| no | hybrid | 85% | 0.77 | 85% (17/20) | 2/2 |
| yes | vector | 85% | 0.73 | 85% (17/20) | 2/2 |
| yes | keyword (BM25) | 85% | 0.70 | 75% (15/20) | 2/2 |
| yes | hybrid (= v2 default) | 85% | 0.77 | 85% (17/20) | 2/2 |

| v2 default, one setting changed | Hit@k | MRR | Answer accuracy | s / question |
|---|---|---|---|---|
| none (repeat run) | 85% | 0.77 | 80% (16/20) | 1.0 |
| k = 1 | 70% | 0.70 | – | – |
| k = 8 | 95% | 0.78 | – | – |
| qwen2.5:7b | 85% | 0.77 | 80% (16/20) | 2.5 |
| chunk size 500 | 80% | 0.70 | 70% (14/20) | 0.8 |

**What the ablation says**

1. **v2 beats v1** by 10 points on both retrieval (75% → 85%) and answers (75% → 85%).
2. **BM25 alone was the biggest win** on this test set: 95% Hit@4 and 18/20 correct.
   The questions use spec terms (`LDPC`, `gNB-DU`, `F1`), which word matching finds well.
3. **The two v2 changes do not add up.** Splitting definitions helps vector search
   (+10 points: Q17 and Q18 are found) but hurts BM25 (−10 points). Likely reason:
   a one-line definition contains `gNB-DU` once, and longer chunks that repeat
   "protocol" and "layer" outscore it. The unsplit Definitions clause mentions gNB-CU,
   gNB-DU, protocols and layers together, which BM25 rewards.
4. **The two search methods miss different questions.** Q01 ("two types of nodes in
   the NG-RAN"; the answer words gNB and ng-eNB are not in the question) is found only
   by vector search. Q10 (LDPC) and Q20 (one cell, one gNB-DU) are found only in runs
   that use BM25. Reciprocal Rank Fusion rewards chunks that *both* methods rank high,
   so a chunk found by only one method can drop out of the top 4 (Q01, Q17).
5. **20 questions is a small test set.** One question is 5 points, and the same
   configuration run twice gave 85% and 80% (the LLM's answer to Q20 changed). So
   differences of 5 points are noise; only the 10–15 point gaps are meaningful.
   The 7B model again did not beat the 3B model.

**Next (done in v3):** a larger test set, including questions worded differently from
the specs, before picking a default; a re-ranker so that a chunk found by only one
method is not lost.

### v1 results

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
- **One chunk per definition (v2).** In *Definitions* clauses each term becomes its own
  chunk, with any NOTE attached. A question about the gNB-DU now meets the gNB-DU
  definition alone, not a block of ten definitions.
- **Hybrid search (v2).** 3GPP questions are full of exact terms (`LDPC`, `RRC_IDLE`,
  `gNB-CU-UP`). BM25 matches them word for word; embeddings match meaning. The two
  rankings are merged with Reciprocal Rank Fusion: each chunk scores
  `1 / (60 + rank)` in each list. Only ranks are used, so BM25 scores and cosine
  similarities never have to be put on one scale. The BM25 tokenizer keeps 3GPP terms
  whole (`gnb-du`, `rrc_idle`), drops stop words and plural *s*.
- **Two wordings per question (v3).** v2's questions all used spec terms, which may be why
  BM25 won. Each question now also exists in everyday words (P01–P20), so the test shows
  how each search method copes when the user does not know the 3GPP vocabulary.
- **Generated test set (v3).** An LLM writes questions from 80 random chunks; the source
  clause is the ground truth, so labels stay valid when the index is rebuilt with other
  chunk settings. More questions mean narrower confidence intervals. The word overlap
  between each question and its chunk is recorded, to show how much each style copies
  the spec's wording.
- **Re-ranking (v3).** RRF only uses ranks, so a chunk ranked high by one method and missed
  by the other can drop out (Q01, Q17 in v2). A cross-encoder reads the question together
  with each of the ~40 candidates from both searches and scores them one by one.
- **Statistics (v3).** With 40 questions one question is 2.5 points. `compare.py` reports
  bootstrap confidence intervals and an exact McNemar test for each pair of methods
  (only the questions where they disagree count), Holm-corrected for multiple pairs.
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
make_synthetic.py   v3: generate the larger test set with an LLM
compare.py          v3: confidence intervals and McNemar tests between runs
metrics.py          keyword matching and statistics helpers
check_setup.py      environment check
colab_run.ipynb     run everything on Google Colab (GPU)
eval/               test sets (hand-written, generated)
results/            v3 evaluation runs, experiments.csv, compare_*.csv; archive/ holds v1 and v2
requirements-rerank.txt   optional re-ranker dependencies
```

## Limitations and next steps

- Keyword-based answer scoring is strict and simple; the `manual_check` column in the
  CSV is for a human review.
- Figures (architecture diagrams) are not read; only their captions.
- English questions work best, since the embedding model is English-only.
- Generated questions are only as good as the model that wrote them, and their
  clause-level labels miss cases where another clause also answers the question.
  They are used to compare methods with each other, not as an absolute score.
- Everyday wording is the main weakness (see v3 results).
- Next: question rewriting (an LLM or a 3GPP glossary turns "5G phone" into "UE" before
  searching); fine-tuning the embedding model on 3GPP text; an LLM-as-judge for answers;
  more specs (TS 36.300 for LTE, TS 38.331 for RRC).

## Version history

- **v3**: hand-written test set doubled with everyday-language versions and 5 trap
  questions; LLM-generated test set with clause-level labels; cross-encoder re-ranking
  (`--retriever rerank`); bootstrap confidence intervals and McNemar tests (`compare.py`);
  questions with invalid labels are left out automatically.
- **v2**: one chunk per definition; hybrid search (BM25 + vectors, RRF) as default with
  `--retriever vector|keyword|hybrid`; `--tag` to name runs; clause numbers with a
  letter suffix (`8.15.1.1a`) now parsed; ablation study in the Colab notebook.
- **v1**: clause-aware chunking, vector search, grounded prompt, evaluation, MCP server.

The 3GPP specifications are downloaded from the public 3GPP archive at run time and are
not stored in this repository.
