"""Answer a question from retrieved chunks with Claude, using the API's built-in citations.

Each retrieved chunk is sent as its own `document` block with citations enabled.
Claude's answer comes back as text blocks, and every cited claim points at the exact
passage (document_index + cited_text) it came from. That is stronger than asking the
model to write "[1]" markers itself, because the quotes are guaranteed to be real.
"""

from __future__ import annotations

from typing import Any

from .types import Answer, Citation, RetrievedChunk

SYSTEM_PROMPT = """\
You help newcomers in Germany understand bureaucracy: visas and residence permits,
address registration (Anmeldung) and taxes.

Rules:
- Answer only from the provided documents. Cite them for every factual claim.
- Reply in the language of the question (English, Turkish or German). Keep German
  official terms in German and explain them once, e.g. "Anmeldung (address registration)".
- If the documents don't answer the question, say so plainly and name the office or
  website that would know (Ausländerbehörde, Bürgeramt, Finanzamt). Do not guess.
- Be concrete: deadlines, required documents, fees and where to go.
- End with one short line saying this is general information, not legal or tax advice.
"""

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def build_documents(retrieved: list[RetrievedChunk]) -> list[dict[str, Any]]:
    blocks = []
    for r in retrieved:
        c = r.chunk
        context = f"Source: {c.url}" if c.url else f"Source file: {c.source}"
        blocks.append(
            {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": c.text},
                "title": c.label,
                "context": context,
                "citations": {"enabled": True},
            }
        )
    return blocks


def parse_response(response: Any, retrieved: list[RetrievedChunk]) -> Answer:
    if response.stop_reason == "refusal":
        return Answer(
            text="Sorry, I can't help with that request.", retrieved=retrieved, refused=True
        )

    parts: list[str] = []
    citations: list[Citation] = []
    seen: set[tuple[int, str]] = set()
    for block in response.content:
        if block.type != "text":
            continue
        parts.append(block.text)
        for cit in getattr(block, "citations", None) or []:
            idx = cit.document_index
            key = (idx, cit.cited_text)
            if key in seen or not 0 <= idx < len(retrieved):
                continue
            seen.add(key)
            chunk = retrieved[idx].chunk
            citations.append(Citation(chunk.title, chunk.url, chunk.page, cit.cited_text.strip()))
            parts.append(f" [{len(citations)}]")
    return Answer("".join(parts).strip(), citations, retrieved)


def answer_question(
    client: Any,
    question: str,
    retrieved: list[RetrievedChunk],
    model: str = "claude-opus-5-5",
    effort: str = "medium",
) -> Answer:
    if not retrieved:
        return Answer(
            "I couldn't find anything about this in the indexed documents. "
            "Try rephrasing, or check the official office directly."
        )

    content = build_documents(retrieved) + [{"type": "text", "text": question}]
    # The beta endpoint is only needed for server-side fallbacks: if the main model
    # declines a request, the API retries it on a fallback model in the same call.
    response = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
        output_config={"effort": effort},
        betas=[FALLBACK_BETA],
        fallbacks="default",
    )
    return parse_response(response, retrieved)
