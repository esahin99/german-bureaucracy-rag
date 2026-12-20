"""Query translation: rewrite a non-English question in English before searching.

The sources are in English and German. Multilingual embeddings match Turkish questions
to them, but less reliably than English ones (see the Hit@3 TR column in the README).
Translating the question is one short LLM call; the original question is still what
the answer is written for, so the reply stays in the user's language.
"""

from __future__ import annotations

import re
from typing import Any

import anthropic

PROMPT = (
    "Translate this question about German bureaucracy into English for a document search. "
    "Keep German official terms (e.g. Anmeldung, Steuer-ID, Blaue Karte) and add their "
    "English name in brackets. If it is already in English, return it unchanged. "
    "Reply with the translated question only."
)


_ENGLISH_WORDS = frozenset(
    "the a an is are do does did can could how what when where which who why my i to "
    "for of in on after before need have has must should will with without".split()
)


def looks_english(text: str) -> bool:
    """Cheap check to skip the API call for English questions. Turkish typed without
    special letters is still caught, because it has no common English words."""
    if not text.isascii():
        return False
    words = re.findall(r"[a-z]+", text.lower())
    return sum(w in _ENGLISH_WORDS for w in words) >= 2


class QueryTranslator:
    def __init__(self, client: Any, model: str = "claude-opus-5-5") -> None:
        self.client, self.model = client, model
        self.cache: dict[str, str] = {}

    def __call__(self, question: str) -> str:
        if looks_english(question):
            return question
        if question not in self.cache:
            self.cache[question] = self._translate(question)
        return self.cache[question]

    def _translate(self, question: str) -> str:
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1000,
                system=PROMPT,
                messages=[{"role": "user", "content": question}],
                output_config={"effort": "low"},
            )
        except anthropic.APIError:
            return question  # search still works with the original question
        if response.stop_reason == "refusal":
            return question
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        return text or question
