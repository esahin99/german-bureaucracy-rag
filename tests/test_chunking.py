import pytest

from bureaucracy_rag.chunking import chunk_document
from bureaucracy_rag.types import Document


def doc(text):
    return Document(text=text, source="a.txt", title="A")


def test_short_text_is_one_chunk():
    chunks = chunk_document(doc("One paragraph.\n\nAnother one."), size=500, overlap=50)
    assert len(chunks) == 1


def test_chunks_respect_size_and_overlap():
    paras = [f"Paragraph {i} " + "word " * 40 for i in range(20)]
    chunks = chunk_document(doc("\n\n".join(paras)), size=600, overlap=100)
    assert len(chunks) > 1
    # every chunk fits: size plus the carried-over tail
    assert all(len(c.text) <= 600 + 100 + 2 for c in chunks)
    # consecutive chunks share text
    assert chunks[0].text[-50:] in chunks[1].text


def test_very_long_paragraph_is_split():
    chunks = chunk_document(doc("x" * 5000), size=1000, overlap=0)
    assert len(chunks) == 5


def test_ids_are_stable_and_unique():
    d = doc("\n\n".join(f"Para {i} " + "w " * 100 for i in range(10)))
    a, b = chunk_document(d, 400, 50), chunk_document(d, 400, 50)
    assert [c.id for c in a] == [c.id for c in b]
    assert len({c.id for c in a}) == len(a)


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_document(doc("text"), size=100, overlap=100)
