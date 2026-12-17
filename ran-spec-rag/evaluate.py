"""Step 4: measure how well the assistant works on a test set.

Usage:
    python evaluate.py --check-keywords      # 1) check the test set itself (fast, no LLM)
    python evaluate.py --retrieval-only      # 2) score the search part only (fast)
    python evaluate.py                       # 3) full test: search + LLM answers
    python evaluate.py --questions eval/synthetic_questions.json --retrieval-only
                                             # the larger LLM-generated test set (v3)
Options: --retriever vector|keyword|hybrid|rerank, --k 8, --limit 5, --tag my_run

Two test sets:
  eval/questions.json             hand-written. A chunk is relevant if it contains every word
                                  in context_keywords; answers are scored with answer_keywords.
  eval/synthetic_questions.json   written by an LLM (make_synthetic.py). A chunk is relevant if
                                  it comes from the clause the question was written from.
                                  Only the search is scored.
Every question has a style: "spec" (uses 3GPP terms), "plain" (everyday words) or "trap"
(the answer is not in the specs; the assistant should say "Not found").

Metrics:
  Hit@k     share of questions with a relevant chunk in the top k, with a 95% confidence interval
  MRR       mean of 1/rank of the first relevant chunk (1.0 = always ranked first)
  Accuracy  share of answers that contain every item in answer_keywords
  Refusal   share of trap questions answered with "Not found"

A question whose label matches no chunk in the index is left out and listed: it would
count as a miss for every method and only hide real differences.

Each run writes results/eval_<time>_<tag>.csv (one row per question) and adds one
summary line to results/experiments.csv. compare.py runs statistics on these files.
"""
import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path

from langchain_core.documents import Document

import config
import rag
from metrics import bootstrap_ci, has_all, keyword_coverage, mean

# Columns that runs from older versions do not have, and the value they implicitly used
OLD_RUN_DEFAULTS = {"split_definitions": False, "retriever": "vector",
                    "question_set": "questions (20, v1/v2)"}


def style_of(question: dict) -> str:
    if question.get("expect_not_found"):
        return "trap"
    return question.get("style", "spec")


def is_relevant(doc: Document, question: dict) -> bool:
    """Generated questions: same clause. Hand-written questions: all context keywords present."""
    if "relevant" in question:
        return any(doc.metadata.get("spec") == r["spec"] and doc.metadata.get("section") == r["section"]
                   for r in question["relevant"])
    return has_all(doc.page_content, question["context_keywords"])


def all_chunks() -> list[Document]:
    data = rag.get_vectorstore().get(include=["documents", "metadatas"])
    return [Document(page_content=t, metadata=m) for t, m in zip(data["documents"], data["metadatas"])]


def count_relevant(question: dict, chunks: list[Document]) -> int:
    return sum(is_relevant(chunk, question) for chunk in chunks)


def check_keywords(questions: list[dict], chunks: list[Document]) -> None:
    """How many chunks in the whole index are relevant for each question.
    0 means the label is wrong (or the spec does not cover it): fix or delete the question."""
    print(f"Checking {len(questions)} questions against all {len(chunks)} chunks\n")
    bad = 0
    for q in questions:
        if style_of(q) == "trap":
            continue
        n = count_relevant(q, chunks)
        bad += n == 0
        label = q.get("context_keywords") or q.get("source")
        print(f"{'✅' if n else '⚠️ '} {q['id']:<11} {n:4d} relevant chunks   {label}")
    print("\nAll questions can be found." if bad == 0 else
          f"\n{bad} question(s) have no relevant chunk. evaluate.py leaves them out; "
          "fix their words in the question file (ask.py ... --show-context helps).")


def append_log(log_file: Path, summary: dict) -> None:
    """Add one line to experiments.csv. If the columns changed (a file from an older
    version), rewrite the file with all columns so every run stays in one table."""
    rows, fields = [], list(summary)
    if log_file.exists():
        with log_file.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            old_fields = reader.fieldnames or []
        fields = old_fields + [c for c in summary if c not in old_fields]
        for row in rows:
            for column, old_value in OLD_RUN_DEFAULTS.items():
                if not row.get(column):
                    row[column] = old_value
    rows.append(summary)
    with log_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def ci_text(values: list) -> str:
    low, high = bootstrap_ci(values)
    return f"{low:.2f}-{high:.2f}" if values else ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG assistant")
    parser.add_argument("--questions", default=str(config.EVAL_FILE), help="question file")
    parser.add_argument("--k", type=int, default=config.TOP_K, help="chunks retrieved per question")
    parser.add_argument("--retriever", choices=rag.RETRIEVERS, default=config.RETRIEVER,
                        help="search method (default from .env)")
    parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM (fast)")
    parser.add_argument("--check-keywords", action="store_true", help="validate the test set")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--tag", default="", help="short name for this run, e.g. v1_baseline")
    args = parser.parse_args()
    tag = re.sub(r"[^A-Za-z0-9_-]", "_", args.tag)

    info = rag.index_info()
    if not info:
        raise SystemExit("❌ No index yet. Run: python ingest.py")
    question_file = Path(args.questions)
    if not question_file.exists():
        raise SystemExit(f"❌ {question_file} not found"
                         + (" (make it with: python make_synthetic.py)" if "synthetic" in question_file.name else ""))
    questions = json.loads(question_file.read_text())[: args.limit]
    chunks = all_chunks()

    if args.check_keywords:
        check_keywords(questions, chunks)
        return

    excluded = [q["id"] for q in questions if style_of(q) != "trap" and count_relevant(q, chunks) == 0]
    questions = [q for q in questions if q["id"] not in excluded]
    use_llm = not args.retrieval_only
    has_answer_labels = any("answer_keywords" in q for q in questions)
    if use_llm and not has_answer_labels:
        print("ℹ️  This test set has no answer labels, so only the search is scored.")
        use_llm = False

    rows = []
    for q in questions:
        style = style_of(q)
        hits = rag.retrieve(q["question"], k=args.k, mode=args.retriever)
        docs = [doc for doc, _ in hits]
        row = {"id": q["id"], "style": style, "topic": q.get("topic") or q.get("source", ""),
               "question": q["question"], "hit_rank": "", "answer_correct": "",
               "keyword_coverage": "", "seconds": "", "answer": "",
               "top_sources": " || ".join(d.metadata["source"] for d in docs),
               "manual_check": ""}   # empty column for your own judgement in Excel
        if style != "trap":
            row["hit_rank"] = next((rank for rank, d in enumerate(docs, 1) if is_relevant(d, q)), 0)

        if use_llm and (style == "trap" or "answer_keywords" in q):
            start = datetime.now()
            text = rag.generate(q["question"], docs)
            row["seconds"] = round((datetime.now() - start).total_seconds(), 1)
            row["answer"] = text
            if style == "trap":
                row["answer_correct"] = int("not found" in text.lower())
            else:
                coverage = keyword_coverage(text, q["answer_keywords"])
                row["keyword_coverage"] = round(coverage, 2)
                row["answer_correct"] = int(coverage == 1.0)

        status = f"rank={row['hit_rank'] or '-'}" if style != "trap" else "trap"
        if row["answer_correct"] != "":
            status += "  answer=" + ("✅" if row["answer_correct"] else "❌") + f"  {row['seconds']}s"
        print(f"{q['id']:<11} {style:<6} {status}")
        rows.append(row)

    if not rows:
        raise SystemExit("❌ No usable questions left. Run with --check-keywords to see why.")

    # ---- Summary ----
    normal = [r for r in rows if r["style"] != "trap"]
    traps = [r for r in rows if r["style"] == "trap"]
    hits = [int(r["hit_rank"] > 0) for r in normal]
    ranks = [1 / r["hit_rank"] if r["hit_rank"] else 0 for r in normal]
    by_style = {s: [int(r["hit_rank"] > 0) for r in normal if r["style"] == s] for s in ("spec", "plain")}
    answered = [r["answer_correct"] for r in normal if r["answer_correct"] != ""]
    refused = [r["answer_correct"] for r in traps if r["answer_correct"] != ""]
    timed = [r["seconds"] for r in rows if r["seconds"] != ""]

    summary = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "tag": tag,
        "question_set": question_file.stem,
        "embed_model": info.get("embed_model"),
        "chunk_size": info.get("chunk_size"),
        "chunk_overlap": info.get("chunk_overlap"),
        "split_definitions": info.get("split_definitions", False),
        "retriever": args.retriever,
        "k": args.k,
        "llm": config.LLM_MODEL if answered else "-",
        "n_questions": len(normal),
        "n_excluded": len(excluded),
        "hit_at_k": round(mean(hits), 3) if hits else "",
        "hit_ci": ci_text(hits),
        "hit_spec": round(mean(by_style["spec"]), 3) if by_style["spec"] else "",
        "hit_plain": round(mean(by_style["plain"]), 3) if by_style["plain"] else "",
        "mrr": round(mean(ranks), 3) if ranks else "",
        "answer_accuracy": round(mean(answered), 3) if answered else "",
        "acc_ci": ci_text(answered),
        "refusal_rate": round(mean(refused), 3) if refused else "",
        "avg_seconds": round(mean(timed), 1) if timed else "",
    }

    print(f"\n📊 Summary  ({question_file.name}, {args.retriever} search, "
          f"chunk {info.get('chunk_size')}, definitions split: {info.get('split_definitions', False)})")
    if hits:
        print(f"   Hit@{args.k}: {mean(hits):.0%}  (95% CI {summary['hit_ci']})   "
              f"MRR: {mean(ranks):.2f}   ({len(normal)} questions)")
    for style, values in by_style.items():
        if values and len(by_style["plain"]) > 0:
            print(f"     {style:<5} questions: Hit@{args.k} {mean(values):.0%}  ({len(values)})")
    if answered:
        print(f"   Answer accuracy: {sum(answered)}/{len(answered)} = {mean(answered):.0%}  "
              f"(95% CI {summary['acc_ci']})")
    if refused:
        print(f"   Trap questions refused: {sum(refused)}/{len(refused)}")
    if timed:
        print(f"   Average time per question: {summary['avg_seconds']} s")
    if excluded:
        print(f"   ⚠️  Left out (label matches no chunk): {', '.join(excluded)}")
    missed = [r["id"] for r in normal if r["hit_rank"] == 0]
    if missed:
        shown = ", ".join(missed[:15]) + (" ..." if len(missed) > 15 else "")
        print(f"   Retrieval missed ({len(missed)}): {shown}")
    wrong = [r["id"] for r in rows if r["answer_correct"] == 0]
    if wrong:
        print(f"   Wrong answers: {', '.join(wrong)}  (open the CSV to see why)")

    # ---- Save ----
    config.RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    detail_file = config.RESULTS_DIR / f"eval_{stamp}{'_' + tag if tag else ''}.csv"
    with detail_file.open("w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig opens well in Excel
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    append_log(config.RESULTS_DIR / "experiments.csv", summary)
    print(f"\n💾 Saved {detail_file.relative_to(config.BASE_DIR)} and results/experiments.csv")


if __name__ == "__main__":
    main()
