"""Evaluate retrieval (and optionally answers) on eval/questions.jsonl.

Retrieval metrics (free, no API calls):
  hit@k  share of questions where a chunk from an expected source is in the top k
  MRR    mean reciprocal rank of the first chunk from an expected source

With --answers, also calls Claude for each question and reports:
  cited          share of answers with at least one citation
  cited_correct  share of answers citing at least one expected source

Usage:
  python eval/run_eval.py              # retrieval only
  python eval/run_eval.py --answers    # retrieval + answers, saved to eval/results/
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from bureaucracy_rag.pipeline import RagPipeline

HERE = Path(__file__).resolve().parent


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def retrieval_metrics(pipe: RagPipeline, questions: list[dict], k: int) -> tuple[dict, list]:
    rows = []
    for q in questions:
        hits = pipe.retrieve(q["question"], k)
        rank = next(
            (i for i, r in enumerate(hits, 1) if r.chunk.source in q["expected_sources"]), None
        )
        rows.append({**q, "rank": rank, "retrieved": [r.chunk.source for r in hits]})
    n = len(rows) or 1
    metrics = {
        f"hit@{k}": sum(r["rank"] is not None for r in rows) / n,
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
    }
    for lang in sorted({r["lang"] for r in rows}):
        sub = [r for r in rows if r["lang"] == lang]
        metrics[f"hit@{k}_{lang}"] = sum(r["rank"] is not None for r in sub) / len(sub)
    return metrics, rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=HERE / "questions.jsonl")
    parser.add_argument("-k", type=int, default=6)
    parser.add_argument(
        "--answers", action="store_true", help="Also generate answers (costs API calls)"
    )
    args = parser.parse_args()

    pipe = RagPipeline.from_settings()
    questions = load_questions(args.questions)
    metrics, rows = retrieval_metrics(pipe, questions, args.k)

    if args.answers:
        for row in rows:
            ans = pipe.ask(row["question"])
            titles = {r.chunk.title: r.chunk.source for r in ans.retrieved}
            cited_sources = {titles.get(c.title) for c in ans.citations}
            row["answer"] = ans.text
            row["cited"] = bool(ans.citations)
            row["cited_correct"] = bool(cited_sources & set(row["expected_sources"]))
        n = len(rows) or 1
        metrics["cited"] = sum(r["cited"] for r in rows) / n
        metrics["cited_correct"] = sum(r["cited_correct"] for r in rows) / n

    print(json.dumps(metrics, indent=2))
    for r in rows:
        mark = "✓" if r["rank"] else "✗"
        print(f"{mark} {r['id']:8} rank={r['rank']}  {r['question'][:70]}")

    out = HERE / "results" / f"run-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"metrics": metrics, "rows": rows}, ensure_ascii=False, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
