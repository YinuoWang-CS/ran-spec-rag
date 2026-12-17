"""Step 4b (v3): build a larger test set with an LLM.

Usage:
    python make_synthetic.py                # 80 chunks -> up to 160 questions
    python make_synthetic.py --n 120 --force

How it works:
  1. Pick N random chunks from the index (fixed seed: the same chunks every time).
  2. For each chunk the LLM writes two questions that the chunk answers:
       spec   uses the specification's own terms
       plain  asks the same thing in everyday words, the way a newcomer would
  3. Bad questions are dropped: no "?", too short or long, or they point at
     "the passage" / "this section" (they would make no sense on their own).
  4. The right answer for retrieval is the clause the chunk came from (spec + section).
     Clause labels stay valid when the index is rebuilt with other chunk settings.

The set is generated once and then kept (commit it to GitHub), so every experiment
uses the same questions. Generated questions can be odd: read a sample yourself.
"""
import argparse
import json
import random
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import config
import rag

PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You write test questions for a search engine over 3GPP 5G specifications. "
               "Reply with JSON only."),
    ("human", '''Passage from a 3GPP specification, section "{title}":
"""
{text}
"""

Write two questions that this passage answers, and a short answer taken from the passage.
- "spec": a question that uses the technical terms of the passage.
- "plain": the same question in everyday words, as someone new to telecoms would ask it.
  Avoid the passage's abbreviations and technical terms where possible.
- Each question must make sense on its own. Do not refer to "the passage", "this section",
  "the text", "the document" or clause numbers.
JSON format: {{"spec": "...", "plain": "...", "answer": "..."}}'''),
])

# Words that show a question depends on seeing the passage
META = re.compile(r"\b(passage|this section|the section|the text|this text|the document|"
                  r"this document|clause|above|following|mentioned)\b|§|\bTS \d", re.IGNORECASE)


def good_question(question: str) -> bool:
    question = question.strip()
    return 15 <= len(question) <= 250 and question.endswith("?") and not META.search(question)


def parse_json(reply: str) -> dict | None:
    """Find the JSON object in the reply, even if the model added text around it."""
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def word_overlap(question: str, text: str) -> float:
    """Share of the question's words that also appear in the chunk (0 = none, 1 = all).
    Shows how much a question copies the spec's wording, which helps keyword search."""
    q_words = set(rag.tokenize(question))
    return len(q_words & set(rag.tokenize(text))) / len(q_words) if q_words else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate test questions with an LLM")
    parser.add_argument("--n", type=int, default=80, help="number of chunks to write questions from")
    parser.add_argument("--min-chars", type=int, default=400, help="skip chunks shorter than this")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="replace an existing set")
    args = parser.parse_args()

    out = config.SYNTHETIC_FILE
    if out.exists() and not args.force:
        print(f"✅ {out.relative_to(config.BASE_DIR)} already exists, keeping it "
              "(use --force to make a new one)")
        return

    data = rag.get_vectorstore().get(include=["documents", "metadatas"])
    pool = sorted(
        (doc_id, text, meta)
        for doc_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
        if len(text) >= args.min_chars and meta.get("section") and text.count("|") <= 10  # skip tables
    )
    if not pool:
        raise SystemExit("❌ No suitable chunks. Run ingest.py first.")
    random.Random(args.seed).shuffle(pool)
    pool = pool[: args.n]

    chain = PROMPT | rag.get_chat_model(config.GEN_MODEL, temperature=0.2, json_mode=True) | StrOutputParser()
    print(f"✍️  Writing questions for {len(pool)} chunks with {config.GEN_MODEL} ...")
    questions, seen, dropped = [], set(), 0
    for n, (_, text, meta) in enumerate(pool, start=1):
        header, _, body = text.partition("\n")
        title = re.sub(r"^\[TS [\d.]+ (?:§\S+ )?", "", header).rstrip("]")
        item = parse_json(chain.invoke({"title": title, "text": body}))
        if item is None:
            dropped += 2
            continue
        for style in ("spec", "plain"):
            question = str(item.get(style, "")).strip()
            if not good_question(question) or question.lower() in seen:
                dropped += 1
                continue
            seen.add(question.lower())
            questions.append({
                "id": f"S{n:03d}-{style}", "pair": f"S{n:03d}", "style": style,
                "question": question,
                "reference_answer": str(item.get("answer", "")).strip(),
                "relevant": [{"spec": meta["spec"], "section": meta["section"]}],
                "source": meta["source"],
                "overlap": round(word_overlap(question, body), 2),
                "gen_model": config.GEN_MODEL,
                "source_text": body,
            })
        print(f"   {n}/{len(pool)} chunks -> {len(questions)} questions", end="\r", flush=True)

    out.write_text(json.dumps(questions, indent=2, ensure_ascii=False) + "\n")
    print(f"\n✅ Saved {len(questions)} questions to {out.relative_to(config.BASE_DIR)} "
          f"({dropped} dropped)")
    for style in ("spec", "plain"):
        values = [q["overlap"] for q in questions if q["style"] == style]
        if values:
            print(f"   {style:<5}: {len(values)} questions, on average "
                  f"{sum(values) / len(values):.0%} of their words appear in the source chunk")
    print("Next: python evaluate.py --questions eval/synthetic_questions.json --retrieval-only")


if __name__ == "__main__":
    main()
