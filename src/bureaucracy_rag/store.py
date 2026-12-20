"""Vector stores: Chroma for real use, an in-memory numpy store for tests."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .types import Chunk, RetrievedChunk


class VectorStore(Protocol):
    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...

    def query(self, vector: np.ndarray, k: int) -> list[RetrievedChunk]: ...

    def count(self) -> int: ...

    def all_chunks(self) -> list[Chunk]: ...

    def clear(self) -> None: ...


class InMemoryStore:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        known = {c.id for c in self.chunks}
        keep = [i for i, c in enumerate(chunks) if c.id not in known]
        if not keep:
            return
        self.chunks.extend(chunks[i] for i in keep)
        new = np.asarray(vectors)[keep]
        self.vectors = new if self.vectors is None else np.vstack([self.vectors, new])

    def query(self, vector: np.ndarray, k: int) -> list[RetrievedChunk]:
        if self.vectors is None:
            return []
        scores = self.vectors @ np.asarray(vector)  # vectors are L2-normalised
        top = np.argsort(-scores)[:k]
        return [RetrievedChunk(self.chunks[i], float(scores[i])) for i in top]

    def count(self) -> int:
        return len(self.chunks)

    def all_chunks(self) -> list[Chunk]:
        return list(self.chunks)

    def clear(self) -> None:
        self.chunks, self.vectors = [], None


class ChromaStore:
    def __init__(self, path: str, collection: str) -> None:
        import chromadb

        self.client = chromadb.PersistentClient(path=path)
        self.col = self.client.get_or_create_collection(
            collection, metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        self.col.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=np.asarray(vectors).tolist(),
            metadatas=[c.metadata() for c in chunks],
        )

    def query(self, vector: np.ndarray, k: int) -> list[RetrievedChunk]:
        res = self.col.query(query_embeddings=[np.asarray(vector).tolist()], n_results=k)
        out = []
        for cid, text, meta, dist in zip(
            res["ids"][0],
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
            strict=True,
        ):
            out.append(RetrievedChunk(_to_chunk(cid, text, meta), 1.0 - float(dist)))
        return out

    def clear(self) -> None:
        name, meta = self.col.name, self.col.metadata
        self.client.delete_collection(name)
        self.col = self.client.get_or_create_collection(name, metadata=meta)

    def all_chunks(self) -> list[Chunk]:
        res = self.col.get(include=["documents", "metadatas"])
        return [
            _to_chunk(cid, text, meta)
            for cid, text, meta in zip(
                res["ids"], res["documents"], res["metadatas"], strict=True
            )
        ]

    def count(self) -> int:
        return self.col.count()


def _to_chunk(cid: str, text: str, meta: dict) -> Chunk:
    page = meta.get("page", -1)
    return Chunk(
        id=cid,
        text=text,
        source=meta.get("source", ""),
        title=meta.get("title", ""),
        url=meta.get("url", ""),
        page=None if page == -1 else int(page),
        topic=meta.get("topic", ""),
    )
