"""Step 3: ask questions about the 3GPP specs in the terminal.

Usage:
    python ask.py "What is the F1 interface?"        # one question
    python ask.py                                     # chat mode, empty line to quit
    python ask.py "What is SDAP?" --show-context      # also print the retrieved chunks
    python ask.py "What is LDPC?" --retriever vector  # compare search methods
    python ask.py "What is LDPC?" --retriever rerank  # v3: re-ranked results
"""
import argparse

import config
import rag


def show(result: dict, show_context: bool) -> None:
    print("\n💬 Answer:\n" + result["answer"])
    print("\n📚 Sources:")
    for i, source in enumerate(result["sources"], start=1):
        print(f"  [{i}] {source['source']}  (score {source['score']:.3f})")
        if show_context:
            print("      " + source["text"][:600].replace("\n", "\n      ") + "\n")
    print(f"\n⏱️  {result['seconds']} s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the 3GPP RAN assistant")
    parser.add_argument("question", nargs="*", help="your question (English works best)")
    parser.add_argument("--k", type=int, default=config.TOP_K, help="how many chunks to retrieve")
    parser.add_argument("--show-context", action="store_true", help="print the retrieved chunks")
    parser.add_argument("--retriever", choices=rag.RETRIEVERS, default=config.RETRIEVER,
                        help="search method (default from .env)")
    args = parser.parse_args()

    if not rag.index_info():
        raise SystemExit("❌ No index yet. Run: python ingest.py")

    if args.question:
        show(rag.answer(" ".join(args.question), k=args.k, mode=args.retriever), args.show_context)
        return

    print(f"📡 3GPP RAN assistant ({config.LLM_MODEL}, {args.retriever} search). Empty line to quit.")
    while True:
        question = input("\n❓ Question: ").strip()
        if not question:
            break
        show(rag.answer(question, k=args.k, mode=args.retriever), args.show_context)


if __name__ == "__main__":
    main()
