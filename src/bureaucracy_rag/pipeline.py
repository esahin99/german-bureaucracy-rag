"""Glue: ingest documents into a store, and answer questions against it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .chunking import chunk_documents
from .config import Settings
from .embeddings import Embedder
from .generate import answer_question
from .loaders import load_directory
from .retrieval import Reranker, Retriever
from .store import VectorStore
from .translate import QueryTranslator
from .types import Answer, RetrievedChunk


class RagPipeline:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        client: Any = None,
        settings: Settings | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.client = client
        self.settings = settings or Settings()
        translator = None
        if self.settings.translate_queries and client is not None:
            translator = QueryTranslator(client, self.settings.model)
        self.retriever = Retriever(
            embedder, store, self.settings.retrieval_mode, reranker, translator=translator
        )

    @classmethod
    def from_settings(
        cls, settings: Settings | None = None, with_client: bool = True
    ) -> RagPipeline:
        """Build the real pipeline: E5 embeddings, Chroma store, Anthropic client.

        With `with_client=False` no client is created, so no server-side API key is ever
        used; pass a client to `ask()` instead (the hosted demo does this with the
        visitor's own key).
        """
        import anthropic

        from .embeddings import E5Embedder
        from .store import ChromaStore

        s = settings or Settings()
        reranker = None
        if s.reranker and s.reranker.lower() != "none":
            from .rerank import CrossEncoderReranker

            reranker = CrossEncoderReranker(s.reranker)
        return cls(
            E5Embedder(s.embed_model),
            ChromaStore(s.chroma_dir, s.collection),
            anthropic.Anthropic() if with_client else None,
            s,
            reranker,
        )

    def ingest(self, raw_dir: Path, manifest: Path | None = None, rebuild: bool = False) -> int:
        if rebuild:
            self.store.clear()
        docs = load_directory(raw_dir, manifest)
        chunks = chunk_documents(docs, self.settings.chunk_size, self.settings.chunk_overlap)
        if chunks:
            self.store.add(chunks, self.embedder.embed_documents([c.text for c in chunks]))
        return len(chunks)

    def retrieve(
        self, question: str, k: int | None = None, client: Any = None
    ) -> list[RetrievedChunk]:
        translator = None
        if client is not None and self.settings.translate_queries:
            translator = QueryTranslator(client, self.settings.model)
        return self.retriever.retrieve(question, k or self.settings.top_k, translator)

    def ask(self, question: str, client: Any = None) -> Answer:
        """Answer with `client` if given (e.g. a visitor's own key), else the default one."""
        api = client or self.client
        if api is None:
            raise RuntimeError("No Anthropic client configured")
        return answer_question(
            api,
            question,
            # client=None keeps the default translator (and its cache).
            self.retrieve(question, client=client),
            model=self.settings.model,
            effort=self.settings.effort,
        )
