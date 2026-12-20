"""Retrieval strategies: dense (vectors), bm25 (keywords), hybrid (both), plus reranking.

Hybrid merges the two ranked lists with reciprocal rank fusion (RRF): each chunk
scores sum(1 / (60 + rank)) over the lists it appears in. RRF uses ranks only, so it
needs no tuning to make BM25 scores and cosine similarities comparable.
"""

from __future__ import annotations

from typing import Protocol

from .bm25 import BM25Index
from .embeddings import Embedder
from .store import VectorStore
from .types import Chunk, RetrievedChunk

MODES = ("dense", "bm25", "hybrid")
RRF_K = 60


class Reranker(Protocol):
    def rerank(
        self, question: str, candidates: list[RetrievedChunk], k: int
    ) -> list[RetrievedChunk]: ...


def reciprocal_rank_fusion(
    ranked_lists: list[list[Chunk]], k: int, rrf_k: int = RRF_K
) -> list[RetrievedChunk]:
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (rrf_k + rank)
            by_id[chunk.id] = chunk
    best = sorted(scores, key=lambda cid: -scores[cid])[:k]
    return [RetrievedChunk(by_id[cid], scores[cid]) for cid in best]


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        mode: str = "dense",
        reranker: Reranker | None = None,
        candidates: int = 20,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.embedder, self.store, self.mode = embedder, store, mode
        self.reranker, self.candidates = reranker, candidates
        self._bm25: BM25Index | None = None
        self._bm25_size = -1

    def _bm25_index(self) -> BM25Index:
        # Rebuild lazily whenever the store has grown (e.g. after another ingest).
        if self._bm25 is None or self._bm25_size != self.store.count():
            self._bm25 = BM25Index(self.store.all_chunks())
            self._bm25_size = self.store.count()
        return self._bm25

    def _dense(self, question: str, n: int) -> list[RetrievedChunk]:
        return self.store.query(self.embedder.embed_query(question), n)

    def _keyword(self, question: str, n: int) -> list[RetrievedChunk]:
        return [RetrievedChunk(c, s) for c, s in self._bm25_index().search(question, n)]

    def retrieve(self, question: str, k: int) -> list[RetrievedChunk]:
        n = max(k, self.candidates) if self.reranker or self.mode == "hybrid" else k
        if self.mode == "dense":
            hits = self._dense(question, n)
        elif self.mode == "bm25":
            hits = self._keyword(question, n)
        else:
            dense = [r.chunk for r in self._dense(question, n)]
            keyword = [r.chunk for r in self._keyword(question, n)]
            hits = reciprocal_rank_fusion([dense, keyword], n)
        if self.reranker:
            return self.reranker.rerank(question, hits, k)
        return hits[:k]
