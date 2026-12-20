from types import SimpleNamespace as NS

from bureaucracy_rag.generate import SYSTEM_PROMPT, answer_question, build_documents


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def fake_client(response):
    messages = FakeMessages(response)
    return NS(beta=NS(messages=messages)), messages


def cited_response(doc_index, quote):
    return NS(
        stop_reason="end_turn",
        content=[
            NS(type="text", text="You have 14 days", citations=[
                NS(document_index=doc_index, cited_text=quote)
            ]),
            NS(type="text", text=". General information, not legal advice.", citations=None),
        ],
    )


def test_build_documents_enables_citations(pipeline):
    retrieved = pipeline.retrieve("register address", k=2)
    blocks = build_documents(retrieved)
    assert len(blocks) == 2
    assert all(b["type"] == "document" and b["citations"] == {"enabled": True} for b in blocks)
    assert blocks[0]["source"]["data"] == retrieved[0].chunk.text


def test_answer_maps_citations_back_to_chunks(pipeline):
    retrieved = pipeline.retrieve("register address Bürgeramt 14 days", k=2)
    client, messages = fake_client(cited_response(0, "within 14 days after moving in"))

    answer = answer_question(client, "How long to register?", retrieved)

    assert answer.text.startswith("You have 14 days [1]")
    assert answer.citations[0].title == retrieved[0].chunk.title
    assert answer.citations[0].url == retrieved[0].chunk.url
    call = messages.calls[0]
    assert call["system"] == SYSTEM_PROMPT
    assert call["messages"][0]["content"][-1] == {"type": "text", "text": "How long to register?"}
    assert call["fallbacks"] == "default"


def test_out_of_range_citation_is_ignored(pipeline):
    retrieved = pipeline.retrieve("register", k=1)
    client, _ = fake_client(cited_response(99, "nope"))
    assert answer_question(client, "q", retrieved).citations == []


def test_refusal_is_reported(pipeline):
    client, _ = fake_client(NS(stop_reason="refusal", content=[]))
    answer = answer_question(client, "q", pipeline.retrieve("q", k=1))
    assert answer.refused


def test_no_context_skips_the_api():
    client, messages = fake_client(None)
    answer = answer_question(client, "q", [])
    assert messages.calls == [] and "couldn't find" in answer.text
