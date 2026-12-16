"""Step 4: measure how well the assistant works on the test questions in eval/questions.json.

Usage:
    python evaluate.py --check-keywords     # 1) check the test set itself (fast, no LLM)
    python evaluate.py --retrieval-only     # 2) score the search part only (fast)
    python evaluate.py                      # 3) full test: search + LLM answers (slow on CPU)
    python evaluate.py --k 8 --limit 5      # options: chunks per question, first N questions
    python evaluate.py --retriever vector   # compare search methods: vector / keyword / hybrid
    python evaluate.py --tag v2_default     # give the run a name (used in file names and the log)

Metrics:
  Hit@k        share of questions where a relevant chunk is in the top k results.
               "Relevant" = the chunk contains every word in context_keywords.
  MRR          mean of 1/rank of the first relevant chunk (1.0 = always ranked first).
  Accuracy     share of answers that contain every item in answer_keywords
               (an item that is a list means "any one of these words is fine").
  Refusal      trap questions whose answer is not in the specs: the assistant should
               say "Not found ..." instead of inventing an answer.

Each run writes one CSV with every question (results/eval_<time>.csv) and adds one
summary line to results/experiments.csv, so you can compare settings later.
"""
import argparse
import csv
import json
import re
from datetime import datetime

import config
import rag


def normalise(text: str) -> str:
    return text.replace(" ", " ").replace("‑", "-").replace("‐", "-")


def has_term(text: str, term: str) -> bool:
    """Whole-word match. Short all-caps acronyms (AM, MAC) are case-sensitive,
    so 'AM' does not match the word 'am'. A plural 's' is allowed (gNB -> gNBs)."""
    flags = 0 if (term.isupper() and len(term) <= 5) else re.IGNORECASE
    pattern = r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?:s|es)?(?![A-Za-z0-9])"
    return re.search(pattern, normalise(text), flags) is not None


def group_matches(text: str, group) -> bool:
    """A group is one word, or a list of words where any one is enough."""
    options = [group] if isinstance(group, str) else group
    return any(has_term(text, option) for option in options)


def keyword_coverage(text: str, groups: list) -> float:
    if not groups:
        return 1.0
    return sum(group_matches(text, g) for g in groups) / len(groups)


def first_relevant_rank(docs, keywords: list) -> int | None:
    for rank, doc in enumerate(docs, start=1):
        if keyword_coverage(doc.page_content, keywords) == 1.0:
            return rank
    return None


V1_DEFAULTS = {"split_definitions": False, "retriever": "vector"}   # how v1 always worked


def append_log(log_file, summary: dict) -> None:
    """Add one line to experiments.csv. If the columns changed (e.g. a file from v1),
    rewrite the file with all columns so old and new runs stay in one table."""
    rows, fields = [], list(summary)
    if log_file.exists():
        with log_file.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            old_fields = reader.fieldnames or []
        fields = old_fields + [c for c in summary if c not in old_fields]
        for row in rows:                       # rows written by v1 lack the v2 columns
            for column, v1_value in V1_DEFAULTS.items():
                if not row.get(column):
                    row[column] = v1_value
    rows.append(summary)
    with log_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


def check_keywords(questions: list[dict]) -> None:
    """Count, for each question, how many chunks in the whole index contain all its
    context_keywords. 0 means the keywords are wrong (or the spec does not cover it)."""
    data = rag.get_vectorstore().get(include=["documents"])
    chunks = data["documents"]
    print(f"Checking {len(questions)} questions against all {len(chunks)} chunks\n")
    bad = 0
    for q in questions:
        if q.get("expect_not_found"):
            continue
        n = sum(keyword_coverage(c, q["context_keywords"]) == 1.0 for c in chunks)
        mark = "✅" if n else "⚠️ "
        bad += n == 0
        print(f"{mark} {q['id']}  {n:3d} matching chunks   {q['context_keywords']}")
    print("\nAll questions can be found." if bad == 0 else
          f"\n{bad} question(s) have no matching chunk. Search the spec text for the right "
          "words (python ask.py ... --show-context helps) and edit eval/questions.json.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG assistant")
    parser.add_argument("--k", type=int, default=config.TOP_K, help="chunks retrieved per question")
    parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM (fast)")
    parser.add_argument("--check-keywords", action="store_true", help="validate the test set")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--retriever", choices=["vector", "keyword", "hybrid"],
                        default=config.RETRIEVER, help="search method (default: hybrid)")
    parser.add_argument("--tag", default="", help="short name for this run, e.g. v1_baseline")
    args = parser.parse_args()
    tag = re.sub(r"[^A-Za-z0-9_-]", "_", args.tag)

    info = rag.index_info()
    if not info:
        raise SystemExit("❌ No index yet. Run: python ingest.py")
    questions = json.loads(config.EVAL_FILE.read_text())[: args.limit]

    if args.check_keywords:
        check_keywords(questions)
        return

    use_llm = not args.retrieval_only
    rows = []
    for q in questions:
        trap = q.get("expect_not_found", False)
        hits = rag.retrieve(q["question"], k=args.k, mode=args.retriever)
        docs = [doc for doc, _ in hits]
        row = {"id": q["id"], "topic": q["topic"], "question": q["question"],
               "hit_rank": "", "answer_correct": "", "keyword_coverage": "", "seconds": "",
               "answer": "", "top_sources": " || ".join(d.metadata["source"] for d in docs),
               "manual_check": ""}   # empty column for your own judgement in Excel
        if not trap:
            rank = first_relevant_rank(docs, q["context_keywords"])
            row["hit_rank"] = rank or 0

        if use_llm:
            start = datetime.now()
            text = rag.generate(q["question"], docs)
            row["seconds"] = round((datetime.now() - start).total_seconds(), 1)
            row["answer"] = text
            if trap:
                row["answer_correct"] = int("not found" in text.lower())
            else:
                coverage = keyword_coverage(text, q["answer_keywords"])
                row["keyword_coverage"] = round(coverage, 2)
                row["answer_correct"] = int(coverage == 1.0)

        status = f"rank={row['hit_rank'] or '-'}" if not trap else "trap"
        if use_llm:
            status += "  answer=" + ("✅" if row["answer_correct"] else "❌") + f"  {row['seconds']}s"
        print(f"{q['id']}  {status}")
        rows.append(row)

    # ---- Summary ----
    normal = [r for r in rows if r["hit_rank"] != ""]
    traps = [r for r in rows if r["hit_rank"] == ""]
    hit_rate = sum(r["hit_rank"] > 0 for r in normal) / len(normal) if normal else 0
    mrr = sum(1 / r["hit_rank"] for r in normal if r["hit_rank"] > 0) / len(normal) if normal else 0
    summary = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "tag": tag,
        "embed_model": info.get("embed_model"),
        "chunk_size": info.get("chunk_size"),
        "chunk_overlap": info.get("chunk_overlap"),
        "split_definitions": info.get("split_definitions", False),
        "retriever": args.retriever,
        "k": args.k,
        "llm": config.LLM_MODEL if use_llm else "-",
        "n_questions": len(normal),
        "hit_at_k": round(hit_rate, 3),
        "mrr": round(mrr, 3),
        "answer_accuracy": "",
        "refusal_rate": "",
        "avg_seconds": "",
    }
    if use_llm:
        summary["answer_accuracy"] = round(sum(r["answer_correct"] for r in normal) / len(normal), 3) if normal else ""
        summary["refusal_rate"] = round(sum(r["answer_correct"] for r in traps) / len(traps), 3) if traps else ""
        summary["avg_seconds"] = round(sum(r["seconds"] for r in rows) / len(rows), 1)

    print(f"\n📊 Summary  ({args.retriever} search, chunk {info.get('chunk_size')}, "
          f"definitions split: {info.get('split_definitions', False)})")
    print(f"   Hit@{args.k}: {hit_rate:.0%}   MRR: {mrr:.2f}   ({len(normal)} questions)")
    if use_llm:
        correct = sum(r["answer_correct"] for r in normal)
        print(f"   Answer accuracy: {correct}/{len(normal)} = {summary['answer_accuracy']:.0%}")
        if traps:
            refused = sum(r["answer_correct"] for r in traps)
            print(f"   Trap questions refused: {refused}/{len(traps)}")
        print(f"   Average time per question: {summary['avg_seconds']} s")
    missed = [r["id"] for r in normal if r["hit_rank"] == 0]
    if missed:
        print(f"   Retrieval missed: {', '.join(missed)}")
    if use_llm:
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
