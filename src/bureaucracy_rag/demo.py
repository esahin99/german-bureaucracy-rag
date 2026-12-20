"""Saved example answers for the hosted demo, so visitors can try it at no API cost.

`scripts/generate_demo_answers.py` runs the real pipeline once for each question in
DEMO_QUESTIONS and writes the answers, citations and retrieved passages to a JSON file.
The app shows them without calling any API.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from .types import Answer, Chunk, Citation, RetrievedChunk

# (language, question): a spread over visas, Anmeldung and taxes, in English and Turkish.
DEMO_QUESTIONS: list[tuple[str, str]] = [
    ("en", "How many days do I have to register my address after moving into a new flat?"),
    ("en", "Which documents do I need to bring for the Anmeldung appointment?"),
    ("en", "What is the minimum salary for an EU Blue Card?"),
    ("en", "How soon can a Blue Card holder get a settlement permit if they speak B1 German?"),
    ("en", "How many points do I need for the Opportunity Card?"),
    ("en", "How can I file my tax return online?"),
    ("tr", "Adres kaydı (Anmeldung) ücretli mi?"),
    ("tr", "Üniversite diplomam yok ama BT alanında çalışıyorum. Mavi Kart alabilir miyim?"),
    ("tr", "Mavi Kart sahipleri anne ve babalarını Almanya'ya getirebilir mi?"),
    ("tr", "Fırsat Kartı (Chancenkarte) ne kadar süre geçerli?"),
    ("tr", "Adres kaydından sonra vergi kimlik numaramı (Steuer-ID) ne zaman alırım?"),
    ("tr", "Serbest çalışmaya (freelance) başlarsam vergi dairesine bildirmem gerekir mi?"),
]


def answer_to_dict(question: str, lang: str, answer: Answer) -> dict:
    return {
        "question": question,
        "lang": lang,
        "text": answer.text,
        "refused": answer.refused,
        "citations": [
            {"title": c.title, "url": c.url, "page": c.page, "quote": c.quote}
            for c in answer.citations
        ],
        "retrieved": [
            {
                "score": r.score,
                "chunk": {
                    "id": r.chunk.id,
                    "text": r.chunk.text,
                    "source": r.chunk.source,
                    "title": r.chunk.title,
                    "url": r.chunk.url,
                    "page": r.chunk.page,
                    "topic": r.chunk.topic,
                },
            }
            for r in answer.retrieved
        ],
    }


def answer_from_dict(d: dict) -> Answer:
    return Answer(
        text=d["text"],
        citations=[Citation(**c) for c in d.get("citations", [])],
        retrieved=[RetrievedChunk(Chunk(**r["chunk"]), r["score"]) for r in d.get("retrieved", [])],
        refused=d.get("refused", False),
    )


def save_demo_answers(path: Path, entries: list[dict], model: str) -> None:
    payload = {
        "generated": dt.date.today().isoformat(),
        "model": model,
        "answers": entries,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_demo_answers(path: Path) -> tuple[dict[str, Answer], dict]:
    """Saved answers by question, plus the file's metadata. Missing file → nothing saved."""
    if not path.exists():
        return {}, {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    answers = {e["question"]: answer_from_dict(e) for e in payload.get("answers", [])}
    meta = {k: v for k, v in payload.items() if k != "answers"}
    return answers, meta
