"""Generate the saved example answers that the hosted demo shows for free.

Runs the full pipeline (with your ANTHROPIC_API_KEY from .env) once for each question in
bureaucracy_rag.demo.DEMO_QUESTIONS and writes data/demo_answers.json. Build the index
first with `bureaucracy-rag ingest`. Costs roughly $0.04 per question.

    python scripts/generate_demo_answers.py            # all questions
    python scripts/generate_demo_answers.py --missing  # only questions not saved yet
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bureaucracy_rag.demo import (  # noqa: E402
    DEMO_QUESTIONS,
    answer_to_dict,
    load_demo_answers,
    save_demo_answers,
)
from bureaucracy_rag.pipeline import RagPipeline  # noqa: E402

OUT = ROOT / "data/demo_answers.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--missing", action="store_true", help="skip questions already saved")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    pipe = RagPipeline.from_settings()
    if pipe.store.count() == 0:
        print("The index is empty. Run `bureaucracy-rag ingest` first.")
        return 1

    saved, _ = load_demo_answers(args.out) if args.missing else ({}, {})
    lang_of = dict((q, lang) for lang, q in DEMO_QUESTIONS)

    def write() -> None:
        # Keep the DEMO_QUESTIONS order; save after every answer so an interruption
        # doesn't lose paid-for work.
        entries = [answer_to_dict(q, lang_of[q], saved[q]) for _, q in DEMO_QUESTIONS if q in saved]
        save_demo_answers(args.out, entries, pipe.settings.model)

    for i, (_, question) in enumerate(DEMO_QUESTIONS, 1):
        if question in saved:
            print(f"[{i}/{len(DEMO_QUESTIONS)}] kept         {question}")
            continue
        answer = pipe.ask(question)
        saved[question] = answer
        status = "REFUSED" if answer.refused else f"{len(answer.citations)} citations"
        print(f"[{i}/{len(DEMO_QUESTIONS)}] {status:<12} {question}")
        write()

    write()
    entries = [q for _, q in DEMO_QUESTIONS if q in saved]
    print(f"Wrote {len(entries)} answers to {args.out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
