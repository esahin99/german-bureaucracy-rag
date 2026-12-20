import json
from types import SimpleNamespace as NS

import pytest

from bureaucracy_rag.demo import (
    DEMO_QUESTIONS,
    answer_from_dict,
    answer_to_dict,
    load_demo_answers,
    save_demo_answers,
)
from bureaucracy_rag.types import Answer, Citation


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def visitor_client():
    """Fake client for both the answer (beta.messages) and translation (messages) calls."""
    answer = FakeMessages(
        NS(
            stop_reason="end_turn",
            content=[NS(type="text", text="Within 14 days.", citations=None)],
        )
    )
    translate = FakeMessages(
        NS(stop_reason="end_turn", content=[NS(type="text", text="register address 14 days")])
    )
    return NS(beta=NS(messages=answer), messages=translate), answer, translate


def test_answer_round_trips_through_json(pipeline):
    retrieved = pipeline.retrieve("register address", k=2)
    answer = Answer(
        text="Within 14 days [1].",
        citations=[Citation("Anmeldung", "https://example.org", None, "within 14 days")],
        retrieved=retrieved,
    )
    d = json.loads(json.dumps(answer_to_dict("q", "en", answer)))
    assert answer_from_dict(d) == answer


def test_save_and_load(tmp_path, pipeline):
    path = tmp_path / "demo.json"
    answer = Answer("Within 14 days.", retrieved=pipeline.retrieve("register", k=1))
    save_demo_answers(path, [answer_to_dict("Kaç gün?", "tr", answer)], model="m")

    answers, meta = load_demo_answers(path)
    assert answers == {"Kaç gün?": answer}
    assert meta["model"] == "m" and "generated" in meta
    assert "Kaç gün?" in path.read_text(encoding="utf-8")  # readable, not \u-escaped


def test_missing_file_means_no_saved_answers(tmp_path):
    assert load_demo_answers(tmp_path / "nope.json") == ({}, {})


def test_demo_questions_cover_both_languages():
    langs = [lang for lang, _ in DEMO_QUESTIONS]
    assert 10 <= len(DEMO_QUESTIONS) <= 15
    assert {"en", "tr"} <= set(langs)
    assert len({q for _, q in DEMO_QUESTIONS}) == len(DEMO_QUESTIONS)


def test_without_any_client_ask_refuses(pipeline):
    assert pipeline.client is None
    with pytest.raises(RuntimeError):
        pipeline.ask("How long to register?")


def test_ask_uses_the_visitors_client(pipeline):
    client, answer_calls, translate_calls = visitor_client()
    answer = pipeline.ask("Adresimi kaç gün içinde kaydettirmeliyim?", client=client)
    assert answer.text.startswith("Within 14 days")
    assert len(answer_calls.calls) == 1
    assert len(translate_calls.calls) == 1  # the Turkish question was translated with it
