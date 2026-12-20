import pytest

from bureaucracy_rag.config import Settings
from bureaucracy_rag.embeddings import HashingEmbedder
from bureaucracy_rag.pipeline import RagPipeline
from bureaucracy_rag.store import InMemoryStore


@pytest.fixture
def corpus(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "anmeldung.html").write_text(
        "<html><head><script>var x=1;</script></head><body><nav>Menu</nav>"
        "<h1>Anmeldung einer Wohnung</h1>"
        "<p>You must register your address at the Bürgeramt within 14 days after moving in.</p>"
        "<p>Bring your passport and the Wohnungsgeberbestätigung from your landlord.</p>"
        "</body></html>",
        encoding="utf-8",
    )
    (raw / "blue-card.txt").write_text(
        "EU Blue Card\n\nThe EU Blue Card is a residence permit for university graduates "
        "with a job offer above a minimum salary threshold.\n\n"
        "Blue Card holders can apply for a settlement permit after 21 months with B1 German.",
        encoding="utf-8",
    )
    (tmp_path / "sources.yaml").write_text(
        "sources:\n"
        "  - file: anmeldung.html\n"
        "    title: Service Berlin Anmeldung\n"
        "    url: https://service.berlin.de/dienstleistung/120686/\n"
        "    topic: anmeldung\n",
        encoding="utf-8",
    )
    return raw, tmp_path / "sources.yaml"


@pytest.fixture
def pipeline(corpus):
    raw, manifest = corpus
    pipe = RagPipeline(
        HashingEmbedder(), InMemoryStore(), client=None, settings=Settings(top_k=3)
    )
    pipe.ingest(raw, manifest)
    return pipe
