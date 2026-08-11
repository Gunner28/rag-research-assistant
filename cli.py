"""Minimal CLI for indexing sources and asking questions without the UI.

Examples:
  python cli.py add https://en.wikipedia.org/wiki/Retrieval-augmented_generation
  python cli.py add 2005.11401
  python cli.py ask "What problem does RAG solve?"
  python cli.py sources
  python cli.py eval evals/rag_paper.jsonl
  python cli.py sweep evals/rag_paper.jsonl --ks 1 3 5 10
  python cli.py clear
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys

from rag.chunk import chunk_document
from rag.config import DATA_DIR, TOP_K
from rag.evaluate import evaluate, load_cases, sweep_k
from rag.generate import stream_answer
from rag.ingest import ingest
from rag.store import VectorStore


def cmd_add(store: VectorStore, ref: str) -> None:
    doc = ingest(ref)
    added = store.add_chunks(chunk_document(doc))
    store.save()
    print(f"Indexed “{doc.title}” — {added} chunks.")


def cmd_ask(store: VectorStore, question: str) -> None:
    hits = store.search(question, k=TOP_K)
    for text in stream_answer(question, hits):
        sys.stdout.write(text)
        sys.stdout.flush()
    print()
    if hits:
        print("\nSources:")
        for i, h in enumerate(hits, start=1):
            print(f"  [{i}] {h.title} ({h.url}) — score {h.score:.2f}")


def cmd_sources(store: VectorStore) -> None:
    sources = store.sources()
    if not sources:
        print("No sources indexed yet.")
        return
    for s in sources:
        print(f"- {s['title']} ({s['url']}) — {s['chunks']} chunks")
    print(f"Total chunks: {store.size}")


def cmd_eval(store: VectorStore, path: str, k: int, as_json: bool) -> None:
    """Score retrieval against a golden set — no API call, no cost."""
    if store.size == 0:
        print("Index is empty. Add the source the golden set expects first.")
        return

    cases = load_cases(path)
    report = evaluate(store, cases, k=k)

    if as_json:
        print(json.dumps(report.to_dict(), indent=2))
        return

    print(report.summary())
    if report.failures:
        print(
            "\nMisses usually mean the wording of the question and the wording "
            "of the chunk share too little vocabulary. Try a larger k, a "
            "different chunk size, or a stronger embedding model."
        )


def cmd_sweep(store: VectorStore, path: str, ks: list[int]) -> None:
    """Show how retrieval quality changes with k."""
    if store.size == 0:
        print("Index is empty. Add the source the golden set expects first.")
        return

    cases = load_cases(path)
    reports = sweep_k(store, cases, ks)

    print(f"Retrieval sweep — {len(cases)} questions\n")
    print(f"  {'k':>4}  {'Hit Rate':>9}  {'MRR':>6}  {'Recall':>7}")
    print(f"  {'-' * 4}  {'-' * 9}  {'-' * 6}  {'-' * 7}")
    for k in sorted(reports):
        r = reports[k]
        print(f"  {k:>4}  {r.hit_rate:>8.1%}  {r.mrr:>6.3f}  {r.recall:>6.1%}")
    print("\nPick the smallest k where hit rate plateaus — extra chunks past")
    print("that point cost tokens and dilute the prompt without adding signal.")


def cmd_clear() -> None:
    """Delete the persisted index so the corpus can be rebuilt."""
    if not DATA_DIR.exists():
        print("Nothing to clear.")
        return
    shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Index cleared.")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG Research Assistant CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_add = sub.add_parser("add", help="index a URL or arXiv reference")
    p_add.add_argument("reference")

    p_ask = sub.add_parser("ask", help="ask a question")
    p_ask.add_argument("question")

    sub.add_parser("sources", help="list indexed sources")

    p_eval = sub.add_parser("eval", help="score retrieval against a golden set")
    p_eval.add_argument("path")
    p_eval.add_argument("-k", type=int, default=TOP_K)
    p_eval.add_argument("--json", action="store_true", dest="as_json")

    p_sweep = sub.add_parser("sweep", help="evaluate across several k values")
    p_sweep.add_argument("path")
    p_sweep.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10])

    sub.add_parser("clear", help="delete the persisted index")

    args = parser.parse_args()

    if args.command == "clear":
        cmd_clear()
        return

    store = VectorStore.load()

    if args.command == "add":
        cmd_add(store, args.reference)
    elif args.command == "ask":
        cmd_ask(store, args.question)
    elif args.command == "sources":
        cmd_sources(store)
    elif args.command == "eval":
        cmd_eval(store, args.path, args.k, args.as_json)
    elif args.command == "sweep":
        cmd_sweep(store, args.path, args.ks)


if __name__ == "__main__":
    main()
