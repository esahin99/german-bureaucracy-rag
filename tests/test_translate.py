from types import SimpleNamespace as NS

import anthropic
import httpx2 as httpx

from bureaucracy_rag.embeddings import HashingEmbedder
from bureaucracy_rag.retrieval import Retriever
from bureaucracy_rag.translate import QueryTranslator, looks_english


class FakeMessages:
    def __init__(self, reply="How many days to register my address?", error=None):
        self.reply, self.error, self.calls = reply, error, 0

    def create(self, **kwargs):
        self.calls += 1
        if self.error:
            raise self.error
        return NS(stop_reason="end_turn", content=[NS(type="text", text=self.reply)])


def test_english_questions_skip_the_api():
    msgs = FakeMessages()
    t = QueryTranslator(NS(messages=msgs))
    assert looks_english("How long is the Opportunity Card valid?")
    assert not looks_english("Adres kaydı ücretli mi?")
    assert not looks_english("Adresimi ne zaman kaydettirmeliyim?")  # Turkish, ASCII only
    assert t("How long is the Opportunity Card valid?") == "How long is the Opportunity Card valid?"
    assert msgs.calls == 0


def test_translation_is_cached():
    msgs = FakeMessages()
    t = QueryTranslator(NS(messages=msgs))
    assert t("Adresimi kaç gün içinde kaydettirmeliyim?") == msgs.reply
    t("Adresimi kaç gün içinde kaydettirmeliyim?")
    assert msgs.calls == 1


def test_api_error_falls_back_to_the_original_question():
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    msgs = FakeMessages(error=anthropic.APIConnectionError(request=request))
    q = "Adres kaydı ücretli mi?"
    assert QueryTranslator(NS(messages=msgs))(q) == q


def test_retriever_searches_with_the_translation(pipeline):
    # The hashing embedder has no cross-lingual ability, so only the translation can match.
    translator = QueryTranslator(NS(messages=FakeMessages("register address Bürgeramt 14 days")))
    plain = Retriever(HashingEmbedder(), pipeline.store, "bm25")
    assert plain.retrieve("Adresimi ne zaman kaydettirmeliyim?", 1) == []
    translated = Retriever(HashingEmbedder(), pipeline.store, "bm25", translator=translator)
    hits = translated.retrieve("Adresimi ne zaman kaydettirmeliyim?", 1)
    assert hits[0].chunk.source == "anmeldung.html"
