"""Cross-encoder reranking: score each (question, passage) pair jointly.

Retrieval fetches a wider candidate list cheaply; the cross-encoder then reads the
question and each passage together, which is slower but much better at judging
whether a passage actually answers the question.
"""

from __future__ import annotations

from .types import RetrievedChunk

DEFAULT_RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # small, multilingual


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_RERANKER) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def rerank(
        self, question: str, candidates: list[RetrievedChunk], k: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        scores = self.model.predict([(question, r.chunk.text) for r in candidates])
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda x: -float(x[1]))
        return [RetrievedChunk(r.chunk, float(s)) for r, s in ranked[:k]]
