"""Settings read from environment variables, with sensible defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

# Read ANTHROPIC_API_KEY and the settings below from a .env file in the working directory.
load_dotenv()


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    model: str = field(default_factory=lambda: _env("RAG_MODEL", "claude-opus-5-5"))
    embed_model: str = field(
        default_factory=lambda: _env("EMBED_MODEL", "intfloat/multilingual-e5-small")
    )
    chroma_dir: str = field(default_factory=lambda: _env("CHROMA_DIR", ".chroma"))
    collection: str = field(default_factory=lambda: _env("CHROMA_COLLECTION", "bureaucracy"))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "6")))
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "1200")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "200")))
    # dense | bm25 | hybrid. Pick the best one from eval/experiments.py.
    retrieval_mode: str = field(default_factory=lambda: _env("RETRIEVAL_MODE", "dense"))
    # Cross-encoder model name, or "none" to skip reranking. Reranking won the
    # retrieval experiments (hit@3 94% -> 100%, MRR 0.80 -> 0.91), so it's on by default.
    reranker: str = field(
        default_factory=lambda: _env("RERANKER", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    )
    # Translate non-English questions to English before searching (one short API call).
    translate_queries: bool = field(
        default_factory=lambda: _env("TRANSLATE_QUERIES", "false").lower() in {"1", "true", "yes"}
    )
    # Effort controls how much the model thinks. Q&A over short context does well at low/medium.
    effort: str = field(default_factory=lambda: _env("RAG_EFFORT", "medium"))
