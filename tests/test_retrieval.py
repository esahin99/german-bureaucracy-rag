def test_retrieves_the_right_document(pipeline):
    top = pipeline.retrieve("How many days to register address at the Bürgeramt?", k=1)
    assert top[0].chunk.source == "anmeldung.html"

    top = pipeline.retrieve("Blue Card settlement permit after 21 months", k=1)
    assert top[0].chunk.source == "blue-card.txt"


def test_reingest_does_not_duplicate(pipeline, corpus):
    before = pipeline.store.count()
    pipeline.ingest(*corpus)
    assert pipeline.store.count() == before


def test_rebuild_empties_the_store_first(pipeline, corpus):
    before = pipeline.store.count()
    raw, manifest = corpus
    (raw / "blue-card.txt").unlink()
    pipeline.ingest(raw, manifest, rebuild=True)
    assert 0 < pipeline.store.count() < before
