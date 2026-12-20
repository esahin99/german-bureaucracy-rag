"""Retrieval metrics shared by eval/run_eval.py and eval/experiments.py.

A retrieved chunk counts as relevant when it comes from one of the question's
expected sources AND contains one of its evidence phrases (e.g. "14 days"). Matching
on the passage, not just the file, matters: with only a handful of source files,
"right file somewhere in the top 6" is almost always true and tells you little.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .types import Chunk, RetrievedChunk

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "\u00a0": " "})


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_QUOTES).casefold())


def load_questions(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def is_relevant(chunk: Chunk, question: dict) -> bool:
    if chunk.source not in question["expected_sources"]:
        return False
    evidence = question.get("evidence")
    if not evidence:
        return True
    text = normalize(chunk.text)
    return any(normalize(e) in text for e in evidence)


def answerable(question: dict, corpus: list[Chunk]) -> bool:
    """Is the evidence present anywhere in the indexed corpus? If not, the question
    can't be scored fairly (source missing, or the page changed its wording)."""
    return any(is_relevant(c, question) for c in corpus)


def first_relevant_rank(hits: list[RetrievedChunk], question: dict) -> int | None:
    return next((i for i, r in enumerate(hits, 1) if is_relevant(r.chunk, question)), None)


def summarize(ranks: list[int | None], langs: list[str], ks=(1, 3, 6)) -> dict[str, float]:
    n = len(ranks) or 1
    out = {f"hit@{k}": sum(r is not None and r <= k for r in ranks) / n for k in ks}
    out["mrr"] = sum(1 / r for r in ranks if r) / n
    for lang in sorted(set(langs)):
        sub = [r for r, lg in zip(ranks, langs, strict=True) if lg == lang]
        out[f"hit@3_{lang}"] = sum(r is not None and r <= 3 for r in sub) / len(sub)
    return out
