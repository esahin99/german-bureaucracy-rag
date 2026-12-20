"""Compare retrieval setups on eval/questions.jsonl and write a results table.

Runs fully locally (no API calls, no cost): every setup is built in memory from
data/raw, so the Chroma index used by the app is not touched.

    python eval/experiments.py            # runs all setups, updates README table
    python eval/experiments.py --quick    # skip the reranker setups
    python eval/experiments.py --no-api   # skip setups that call the API (query translation)

The query-translation setups make one short API call per Turkish question (< $0.05 total).

Results go to eval/results/experiments.md and between the results markers in README.md.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bureaucracy_rag.chunking import chunk_documents
from bureaucracy_rag.config import Settings
from bureaucracy_rag.evaluation import answerable, first_relevant_rank, load_questions, summarize
from bureaucracy_rag.loaders import load_directory
from bureaucracy_rag.retrieval import Retriever
from bureaucracy_rag.store import InMemoryStore

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- results:start -->", "<!-- results:end -->"


@dataclass(frozen=True)
class Setup:
    name: str
    mode: str
    chunk_size: int
    rerank: bool = False
    translate: bool = False
    embed_model: str | None = None  # None = the configured EMBED_MODEL


SETUPS = [
    Setup("Vector search (baseline)", "dense", 1200),
    Setup("Vector search, smaller chunks", "dense", 600),
    Setup("Keyword search (BM25)", "bm25", 1200),
    Setup("Hybrid (BM25 + vector, RRF)", "hybrid", 1200),
    Setup("Hybrid, smaller chunks", "hybrid", 600),
    Setup("Vector + reranker", "dense", 1200, rerank=True),
    Setup("Hybrid + reranker", "hybrid", 1200, rerank=True),
    Setup(
        "Vector + reranker, larger embeddings (e5-base)",
        "dense",
        1200,
        rerank=True,
        embed_model="intfloat/multilingual-e5-base",
    ),
    Setup("Vector + reranker + query translation", "dense", 1200, rerank=True, translate=True),
    Setup("Hybrid + reranker + query translation", "hybrid", 1200, rerank=True, translate=True),
]


class CachedEmbedder:
    """Embeds each distinct text once, so setups that share chunks don't re-encode."""

    def __init__(self, inner) -> None:
        self.inner, self.cache = inner, {}

    def embed_documents(self, texts):
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if todo:
            self.cache.update(zip(todo, self.inner.embed_documents(todo), strict=True))
        return np.stack([self.cache[t] for t in texts])

    def embed_query(self, text):
        return self.inner.embed_query(text)


def run(args) -> list[dict]:
    settings = Settings()
    questions = load_questions(args.questions)
    docs = load_directory(args.raw_dir, args.raw_dir.parent / "sources.yaml")
    if not docs:
        raise SystemExit(f"No documents in {args.raw_dir}. Run scripts/download_sources.py first.")

    embedders: dict[str, CachedEmbedder] = {}

    def get_embedder(model: str | None) -> CachedEmbedder:
        model = model or settings.embed_model
        if args.embedder == "hashing":
            model = "hashing"
        if model not in embedders:
            if model == "hashing":
                from bureaucracy_rag.embeddings import HashingEmbedder

                embedders[model] = CachedEmbedder(HashingEmbedder())
            else:
                from bureaucracy_rag.embeddings import E5Embedder

                embedders[model] = CachedEmbedder(E5Embedder(model))
        return embedders[model]

    translator = None
    if not args.no_api and os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic

        from bureaucracy_rag.translate import QueryTranslator

        translator = QueryTranslator(anthropic.Anthropic(), settings.model)
        # Translate every question up front, so the API latency isn't charged to
        # whichever translation setup happens to run first. ms / query = retrieval only.
        for q in questions:
            translator(q["question"])

    reranker = None
    stores: dict[tuple, InMemoryStore] = {}
    rows = []
    for setup in SETUPS:
        if setup.rerank and args.quick:
            continue
        if setup.translate and translator is None:
            print(f"{setup.name:48} skipped (needs ANTHROPIC_API_KEY; or --no-api was set)")
            continue
        if setup.embed_model and args.embedder == "hashing":
            continue
        embedder = get_embedder(setup.embed_model)
        key = (setup.embed_model, setup.chunk_size)
        if key not in stores:
            chunks = chunk_documents(docs, setup.chunk_size, min(200, setup.chunk_size // 4))
            store = InMemoryStore()
            store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
            stores[key] = store
        store = stores[key]
        if setup.rerank and reranker is None:
            from bureaucracy_rag.rerank import DEFAULT_RERANKER, CrossEncoderReranker

            name = settings.reranker if settings.reranker.lower() != "none" else DEFAULT_RERANKER
            reranker = CrossEncoderReranker(name or DEFAULT_RERANKER)

        corpus = store.all_chunks()
        scored = [q for q in questions if answerable(q, corpus)]
        retriever = Retriever(
            embedder,
            store,
            setup.mode,
            reranker if setup.rerank else None,
            translator=translator if setup.translate else None,
        )
        start = time.perf_counter()
        ranks = [first_relevant_rank(retriever.retrieve(q["question"], 10), q) for q in scored]
        ms = (time.perf_counter() - start) * 1000 / max(len(scored), 1)

        metrics = summarize(ranks, [q["lang"] for q in scored])
        rows.append(
            {
                "setup": setup.name,
                "mode": setup.mode,
                "chunk_size": setup.chunk_size,
                "rerank": setup.rerank,
                "chunks": store.count(),
                "questions": len(scored),
                "ms_per_query": round(ms, 1),
                **{k: round(v, 3) for k, v in metrics.items()},
                "misses": [q["id"] for q, r in zip(scored, ranks, strict=True) if not r or r > 3],
            }
        )
        print(f"{setup.name:48} hit@3={metrics['hit@3']:.2f} mrr={metrics['mrr']:.2f} {ms:.0f} ms")

    skipped = [q["id"] for q in questions if not answerable(q, stores[(None, 1200)].all_chunks())]
    if skipped:
        print(f"\nNot scored (evidence not found in the corpus): {', '.join(skipped)}")
    return rows


def to_markdown(rows: list[dict]) -> str:
    pct = lambda v: f"{v * 100:.0f}%"  # noqa: E731
    best = max(rows, key=lambda r: (r["hit@3"], r["mrr"]))
    n = rows[0]["questions"]
    lines = [
        f"Retrieval on {n} questions (English + Turkish). "
        "A hit means a top-ranked passage contains the answer, not just the right file.",
        "",
        "| Setup | Hit@1 | Hit@3 | Hit@6 | MRR | Hit@3 EN | Hit@3 TR | ms / query |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        name = f"**{r['setup']}**" if r is best else r["setup"]
        lines.append(
            f"| {name} | {pct(r['hit@1'])} | {pct(r['hit@3'])} | {pct(r['hit@6'])} | "
            f"{r['mrr']:.2f} | {pct(r.get('hit@3_en', 0))} | {pct(r.get('hit@3_tr', 0))} | "
            f"{r['ms_per_query']:.0f} |"
        )
    lines += ["", f"Best: **{best['setup']}**. Generated by `python eval/experiments.py`."]
    return "\n".join(lines)


def update_readme(table: str, readme: Path) -> bool:
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        return False
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(f"{head}{START}\n{table}\n{END}{tail}", encoding="utf-8")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=ROOT / "eval/questions.jsonl")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--embedder", choices=["e5", "hashing"], default="e5")
    parser.add_argument("--quick", action="store_true", help="Skip reranker setups")
    parser.add_argument("--no-api", action="store_true", help="Skip setups that call the API")
    parser.add_argument("--out", type=Path, default=ROOT / "eval/results")
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    parser.add_argument("--no-readme", action="store_true")
    args = parser.parse_args()

    rows = run(args)
    table = to_markdown(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "experiments.md").write_text(table + "\n", encoding="utf-8")
    (args.out / "experiments.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("\n" + table)
    if not args.no_readme and update_readme(table, args.readme):
        print(f"\nUpdated the results table in {args.readme.name}")


if __name__ == "__main__":
    main()
