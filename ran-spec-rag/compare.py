"""Step 6 (v3): compare runs with statistics, the same way as an A/B test.

Usage:
    python compare.py split_vector split_keyword split_hybrid split_rerank
    python compare.py syn_vector syn_rerank --style plain      # only the plain-language questions
    python compare.py split_vector split_rerank --metric answer

The names are the --tag values given to evaluate.py; the newest file of each tag is used.

1. Each run: Hit@k (or answer accuracy) with a 95% bootstrap confidence interval,
   overall and for each question style.
2. Each pair of runs, on the questions both answered: how many only A got right,
   how many only B got right, and an exact McNemar test. The p-values are
   Holm-corrected, because testing several pairs at once makes lucky results likely.

Why not just compare the percentages? With 40 questions one question is 2.5 points.
A difference is only worth reporting when it is larger than chance would explain.
"""
import argparse
import csv
import itertools
import re
from datetime import datetime

import config
from metrics import bootstrap_ci, holm, mcnemar_exact, mean


def load_run(tag: str) -> dict[str, dict]:
    """Newest results/eval_<date>_<time>_<tag>.csv, as {question id: row}."""
    pattern = re.compile(r"eval_\d{8}_\d{6}_" + re.escape(tag) + r"\.csv$")
    files = sorted(p for p in config.RESULTS_DIR.glob("eval_*.csv") if pattern.match(p.name))
    if not files:
        raise SystemExit(f"❌ No results for tag {tag!r}. Run: python evaluate.py --tag {tag}")
    with files[-1].open(newline="", encoding="utf-8-sig") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def outcome(row: dict, metric: str) -> int | None:
    """1 = success, 0 = failure, None = not measured for this question.
    Trap questions are left out: they have no relevant chunk, and their refusals are
    reported separately by evaluate.py (refusal rate)."""
    if row.get("style") == "trap":
        return None
    value = row["hit_rank"] if metric == "hit" else row["answer_correct"]
    if value in ("", None):
        return None
    return int(float(value) > 0) if metric == "hit" else int(float(value) == 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare evaluation runs with statistics")
    parser.add_argument("tags", nargs="+", help="run names (--tag values of evaluate.py)")
    parser.add_argument("--metric", choices=["hit", "answer"], default="hit",
                        help="hit = relevant chunk retrieved; answer = answer correct")
    parser.add_argument("--style", choices=["spec", "plain"], default=None,
                        help="only questions of this style")
    args = parser.parse_args()

    runs = {tag: load_run(tag) for tag in args.tags}
    label = "Hit@k" if args.metric == "hit" else "Accuracy"

    def results(tag: str) -> dict[str, int]:
        out = {}
        for qid, row in runs[tag].items():
            if args.style and row.get("style") != args.style:
                continue
            value = outcome(row, args.metric)
            if value is not None:
                out[qid] = value
        return out

    scored = {tag: results(tag) for tag in args.tags}
    styles = sorted({row.get("style", "spec") for run in runs.values() for row in run.values()} - {"trap"})

    # ---- 1. Each run ----
    print(f"\n📊 {label} per run" + (f" ({args.style} questions only)" if args.style else ""))
    header = f"{'run':<22} {'n':>4} {label:>9}  {'95% CI':<11}"
    if not args.style and len(styles) > 1:
        header += "".join(f" {s:>7}" for s in styles)
    print(header)
    run_rows = []
    for tag in args.tags:
        values = list(scored[tag].values())
        low, high = bootstrap_ci(values)
        line = f"{tag:<22} {len(values):>4} {mean(values):>9.1%}  {low:.2f}-{high:.2f}"
        row = {"run": tag, "n": len(values), "rate": round(mean(values), 3),
               "ci_low": round(low, 3), "ci_high": round(high, 3)}
        if not args.style and len(styles) > 1:
            for s in styles:
                part = [v for qid, v in scored[tag].items() if runs[tag][qid].get("style") == s]
                line += f" {mean(part):>7.0%}" if part else f" {'-':>7}"
                row[s] = round(mean(part), 3) if part else ""
        print(line)
        run_rows.append(row)

    # ---- 2. Each pair ----
    pair_rows = []
    for a, b in itertools.combinations(args.tags, 2):
        common = sorted(set(scored[a]) & set(scored[b]))
        only_a = sum(scored[a][q] == 1 and scored[b][q] == 0 for q in common)
        only_b = sum(scored[a][q] == 0 and scored[b][q] == 1 for q in common)
        pair_rows.append({"run_a": a, "run_b": b, "n_common": len(common),
                          "rate_a": round(mean([scored[a][q] for q in common]), 3) if common else "",
                          "rate_b": round(mean([scored[b][q] for q in common]), 3) if common else "",
                          "only_a": only_a, "only_b": only_b,
                          "p_value": mcnemar_exact(only_a, only_b)})
    if pair_rows:
        for row, p_holm in zip(pair_rows, holm([r["p_value"] for r in pair_rows])):
            row["p_value"] = round(row["p_value"], 4)
            row["p_holm"] = round(p_holm, 4)
        print("\n⚖️  Pairs (exact McNemar test, Holm-corrected)")
        print(f"{'A':<22} {'B':<22} {'only A':>6} {'only B':>6} {'p':>7} {'p Holm':>7}")
        for r in pair_rows:
            mark = "  ✅ significant" if r["p_holm"] < 0.05 else ""
            print(f"{r['run_a']:<22} {r['run_b']:<22} {r['only_a']:>6} {r['only_b']:>6} "
                  f"{r['p_value']:>7.3f} {r['p_holm']:>7.3f}{mark}")
        print("\n'only A' = questions A got right and B got wrong. p Holm < 0.05 means the "
              "difference is unlikely to be luck.")

    # ---- Save ----
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = "-".join(args.tags)[:100]          # run names in the file name: no two compares collide
    base = config.RESULTS_DIR / f"compare_{stamp}_{args.metric}{'_' + args.style if args.style else ''}_{name}"
    for suffix, rows in (("runs", run_rows), ("pairs", pair_rows)):
        if rows:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            with open(f"{base}_{suffix}.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields, restval="")
                writer.writeheader()
                writer.writerows(rows)
    print(f"\n💾 Saved {base.name}_runs.csv and _pairs.csv in results/")


if __name__ == "__main__":
    main()
