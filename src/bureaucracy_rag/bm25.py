"""A small BM25 keyword index (Okapi BM25), written out so the scoring is easy to read.

Keyword search is strong where embeddings are weak: exact terms such as
"Wohnungsgeberbestätigung", form names and numbers. It cannot match across
languages, which is why it is combined with vector search rather than replacing it.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .types import Chunk

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    # casefold handles German ß and Turkish dotted/dotless i better than lower()
    return _TOKEN.findall(text.casefold())


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = [t for t in tokenize(query) if t in self.idf]
        out = []
        for doc, length in zip(self.docs, self.lengths, strict=True):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1))
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
            out.append(s)
        return out

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        scored = sorted(zip(self.chunks, self.scores(query), strict=True), key=lambda x: -x[1])
        return [(c, s) for c, s in scored[:k] if s > 0]
