"""Evaluate the configured pipeline (the one the app uses) on eval/questions.jsonl.

Retrieval metrics are free. With --answers it also asks Claude every question
(about $0.04 each) and checks that each answer cites a passage containing the answer.

Usage:
  python eval/run_eval.py              # retrieval only
  python eval/run_eval.py --answers    # retrieval + answers, saved to eval/results/

To compare retrieval setups side by side, use eval/experiments.py instead.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from bureaucracy_rag.evaluation import (
    answerable,
    first_relevant_rank,
    load_questions,
    normalize,
    summarize,
)
from bureaucracy_rag.pipeline import RagPipeline

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=HERE / "questions.jsonl")
    parser.add_argument("-k", type=int, default=6)
    parser.add_argument(
        "--answers", action="store_true", help="Also generate answers (costs API calls)"
    )
    args = parser.parse_args()

    pipe = RagPipeline.from_settings()
    corpus = pipe.store.all_chunks()
    questions = [q for q in load_questions(args.questions) if answerable(q, corpus)]

    rows = []
    for q in questions:
        hits = pipe.retrieve(q["question"], max(args.k, 10))
        rows.append({**q, "rank": first_relevant_rank(hits, q)})
    metrics = summarize([r["rank"] for r in rows], [r["lang"] for r in rows])

    if args.answers:
        for row in rows:
            ans = pipe.ask(row["question"])
            quotes = [normalize(c.quote) for c in ans.citations]
            row["answer"] = ans.text
            row["cited"] = bool(ans.citations)
            # The answer cites a passage that contains the evidence phrase.
            row["cited_evidence"] = any(
                normalize(e) in qt for e in row.get("evidence", []) for qt in quotes
            )
        n = len(rows) or 1
        metrics["answers_with_citations"] = sum(r["cited"] for r in rows) / n
        metrics["answers_citing_evidence"] = sum(r["cited_evidence"] for r in rows) / n

    print(json.dumps({k: round(v, 3) for k, v in metrics.items()}, indent=2))
    for r in rows:
        mark = "✓" if r["rank"] and r["rank"] <= 3 else "✗"
        print(f"{mark} {r['id']:10} rank={r['rank']}  {r['question'][:70]}")

    out = HERE / "results" / f"run-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"metrics": metrics, "rows": rows}, ensure_ascii=False, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
