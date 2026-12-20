"""Small data classes shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    """One page (PDF) or one whole file (HTML/text) of source material."""

    text: str
    source: str  # file name, e.g. "eu-blue-card.pdf"
    title: str
    url: str = ""
    page: int | None = None
    topic: str = ""  # visa | anmeldung | tax | ...


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str
    title: str
    url: str = ""
    page: int | None = None
    topic: str = ""

    @property
    def label(self) -> str:
        return f"{self.title} (p. {self.page})" if self.page else self.title

    def metadata(self) -> dict:
        return {
            "source": self.source,
            "title": self.title,
            "url": self.url,
            "page": self.page if self.page is not None else -1,
            "topic": self.topic,
        }


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Citation:
    title: str
    url: str
    page: int | None
    quote: str


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    refused: bool = False
