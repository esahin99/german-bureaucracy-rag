"""Command line: `bureaucracy-rag ingest` and `bureaucracy-rag ask "..."`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anthropic

from .pipeline import RagPipeline


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="bureaucracy-rag")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="Index the files in a folder")
    ing.add_argument("raw_dir", type=Path, nargs="?", default=Path("data/raw"))
    ing.add_argument("--manifest", type=Path, default=Path("data/sources.yaml"))
    ing.add_argument("--rebuild", action="store_true", help="Empty the index first")

    ask = sub.add_parser("ask", help="Ask a question")
    ask.add_argument("question")
    ask.add_argument("--show-context", action="store_true", help="Print retrieved chunks")

    args = parser.parse_args(argv)
    pipe = RagPipeline.from_settings()

    if args.cmd == "ingest":
        n = pipe.ingest(args.raw_dir, args.manifest, rebuild=args.rebuild)
        print(f"Indexed {n} chunks. Store now holds {pipe.store.count()}.")
        return

    try:
        answer = pipe.ask(args.question)
    except anthropic.AuthenticationError:
        sys.exit("Anthropic API key missing or invalid. Put ANTHROPIC_API_KEY in .env.")
    except anthropic.APIStatusError as exc:
        sys.exit(f"Anthropic API error ({exc.status_code}): {exc.message}")
    print(answer.text)
    if answer.citations:
        print("\nSources:")
        for i, c in enumerate(answer.citations, 1):
            where = f", p. {c.page}" if c.page else ""
            print(f"  [{i}] {c.title}{where} {c.url}\n      \"{c.quote[:160]}\"")
    if args.show_context:
        print("\nRetrieved:")
        for r in answer.retrieved:
            print(f"  {r.score:.3f}  {r.chunk.label}")


if __name__ == "__main__":
    main()
