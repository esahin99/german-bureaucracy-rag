"""Load PDFs, HTML and text files from data/raw into Documents.

Each file can have an entry in data/sources.yaml giving its title, URL and topic,
so answers can link back to the official page.
"""

from __future__ import annotations

import re
import warnings
from html.parser import HTMLParser
from pathlib import Path

import yaml

from .types import Document

SUPPORTED = {".pdf", ".html", ".htm", ".txt", ".md"}

# Phrases that mark a bot-protection or challenge page instead of real content.
_BLOCKED_MARKERS = (
    "captcha",
    "bot protection",
    "bot manager",
    "radware page",
    "verify you are human",
    "enable javascript and cookies",
    "access denied",
)


def is_blocked_page(raw: str | bytes) -> bool:
    """True for CAPTCHA / bot-challenge pages, which must never be indexed as content."""
    if isinstance(raw, bytes):
        if raw[:5] == b"%PDF-":
            return False
        raw = raw.decode("utf-8", errors="ignore")
    head = raw[:20000].casefold()
    title = re.search(r"<title[^>]*>(.*?)</title>", head, re.S)
    if title and any(m in title.group(1) for m in _BLOCKED_MARKERS):
        return True
    # Small pages dominated by a challenge message
    return len(html_to_text(raw)) < 2000 and any(m in head for m in _BLOCKED_MARKERS)


class _TextExtractor(HTMLParser):
    """Very small HTML-to-text converter that skips scripts, styles and navigation."""

    SKIP = frozenset({"script", "style", "nav", "header", "footer", "noscript", "svg"})
    BLOCK = frozenset(
        {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "tr", "br", "section", "article"}
    )

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip_depth += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip_depth:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    return clean_text("".join(parser.parts))


def clean_text(text: str) -> str:
    text = text.replace("\u00ad", "")  # soft hyphens are common in German PDFs
    text = re.sub(r"-\n(?=[a-zäöüß])", "", text)  # re-join hyphenated line breaks
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\n\s*\n\s*", "\n\n", text)
    return text.strip()


def load_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {entry["file"]: entry for entry in data.get("sources", [])}


def load_file(path: Path, meta: dict | None = None) -> list[Document]:
    meta = meta or {}
    title = meta.get("title", path.stem.replace("-", " ").replace("_", " ").title())
    url = meta.get("url", "")
    topic = meta.get("topic", "")
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        from pypdf import PdfReader

        docs = []
        for i, page in enumerate(PdfReader(str(path)).pages, start=1):
            text = clean_text(page.extract_text() or "")
            if text:
                docs.append(Document(text, path.name, title, url, i, topic))
        return docs

    raw = path.read_text(encoding="utf-8", errors="ignore")
    if suffix in {".html", ".htm"} and is_blocked_page(raw):
        warnings.warn(
            f"Skipping {path.name}: it is a bot-protection page, not content", stacklevel=2
        )
        return []
    text = html_to_text(raw) if suffix in {".html", ".htm"} else clean_text(raw)
    return [Document(text, path.name, title, url, None, topic)] if text else []


def load_directory(raw_dir: Path, manifest_path: Path | None = None) -> list[Document]:
    manifest = load_manifest(manifest_path) if manifest_path else {}
    docs: list[Document] = []
    for path in sorted(raw_dir.iterdir()):
        if path.suffix.lower() in SUPPORTED:
            docs.extend(load_file(path, manifest.get(path.name)))
    return docs
