from bureaucracy_rag.bm25 import BM25Index, tokenize
from bureaucracy_rag.embeddings import HashingEmbedder
from bureaucracy_rag.retrieval import Retriever, reciprocal_rank_fusion
from bureaucracy_rag.types import Chunk, RetrievedChunk


def chunk(cid, text, source="a.txt"):
    return Chunk(cid, text, source, "A")


def test_tokenize_casefolds_german():
    assert tokenize("Straße WOHNUNGSGEBERBESTÄTIGUNG") == ["strasse", "wohnungsgeberbestätigung"]


def test_bm25_prefers_rare_exact_terms():
    idx = BM25Index([
        chunk("1", "You need the Wohnungsgeberbestätigung from your landlord."),
        chunk("2", "You need a passport and you need patience."),
        chunk("3", "Taxes are withheld by your employer."),
    ])
    assert idx.search("what is the Wohnungsgeberbestätigung", 1)[0][0].id == "1"
    assert idx.search("completely unrelated words", 3) == []


def test_rrf_rewards_agreement():
    a, b, c = chunk("a", "a"), chunk("b", "b"), chunk("c", "c")
    fused = reciprocal_rank_fusion([[a, b, c], [b, c, a]], k=3)
    assert fused[0].chunk.id == "b"  # ranked 2nd and 1st beats 1st and 3rd
    assert len(fused) == 3


def test_all_modes_find_the_answer(pipeline):
    for mode in ("dense", "bm25", "hybrid"):
        r = Retriever(HashingEmbedder(), pipeline.store, mode)
        assert r.retrieve("Bürgeramt within 14 days", 1)[0].chunk.source == "anmeldung.html"


def test_reranker_reorders_candidates(pipeline):
    class PreferBlueCard:
        def rerank(self, question, candidates, k):
            ranked = sorted(candidates, key=lambda r: "Blue Card" not in r.chunk.text)
            return [RetrievedChunk(r.chunk, 1.0) for r in ranked[:k]]

    r = Retriever(HashingEmbedder(), pipeline.store, "dense", reranker=PreferBlueCard())
    assert r.retrieve("register address Bürgeramt", 1)[0].chunk.source == "blue-card.txt"


def test_bm25_index_refreshes_after_ingest(pipeline, tmp_path):
    r = Retriever(HashingEmbedder(), pipeline.store, "bm25")
    assert r.retrieve("Opportunity Card points", 1)[0].chunk.source != "chance.txt"
    (tmp_path / "new").mkdir()
    (tmp_path / "new" / "chance.txt").write_text("The Opportunity Card needs six points.")
    pipeline.ingest(tmp_path / "new")
    assert r.retrieve("Opportunity Card points", 1)[0].chunk.source == "chance.txt"
