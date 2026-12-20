"""Split documents into overlapping chunks along paragraph and sentence boundaries."""

from __future__ import annotations

import hashlib
import re

from .types import Chunk, Document

_SENTENCE_END = re.compile(r"(?<=[.!?:])\s+")


def _pieces(text: str, max_chars: int) -> list[str]:
    """Paragraphs, with any paragraph longer than max_chars split into sentences."""
    out: list[str] = []
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        if len(para) <= max_chars:
            out.append(para)
            continue
        for sent in _SENTENCE_END.split(para):
            # A single huge "sentence" (tables, lists) gets hard-wrapped.
            while len(sent) > max_chars:
                out.append(sent[:max_chars])
                sent = sent[max_chars:]
            if sent.strip():
                out.append(sent.strip())
    return out


def _chunk_id(doc: Document, index: int, text: str) -> str:
    digest = hashlib.sha1(f"{doc.source}|{doc.page}|{index}|{text}".encode()).hexdigest()
    return digest[:16]


def chunk_document(doc: Document, size: int = 1200, overlap: int = 200) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[Chunk] = []
    current = ""
    for piece in _pieces(doc.text, size):
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) <= size:
            current = candidate
            continue
        chunks.append(current)
        # Carry the tail of the previous chunk forward so facts split across a
        # boundary still appear together in at least one chunk.
        tail = current[-overlap:] if overlap else ""
        current = f"{tail}\n\n{piece}" if tail else piece
    if current:
        chunks.append(current)

    return [
        Chunk(_chunk_id(doc, i, text), text, doc.source, doc.title, doc.url, doc.page, doc.topic)
        for i, text in enumerate(chunks)
    ]


def chunk_documents(docs: list[Document], size: int = 1200, overlap: int = 200) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, size, overlap)]
