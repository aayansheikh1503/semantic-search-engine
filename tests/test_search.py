import hashlib

import numpy as np
import pytest

from search_engine import Chunk, SearchIndex, chunk_text, load_pdf


def fake_embedder(texts):
    """Deterministic bag-of-words hashing embedder, so tests need no model download."""
    out = np.zeros((len(texts), 256), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
    return out


def test_chunk_text_overlap_and_coverage():
    words = [f"w{i}" for i in range(250)]
    chunks = chunk_text(" ".join(words), size=100, overlap=20)
    assert [len(c.split()) for c in chunks] == [100, 100, 90]
    assert chunks[1].split()[0] == "w80"  # starts 20 words before the end of chunk 0
    assert chunks[-1].split()[-1] == "w249"


def test_chunk_text_edge_cases():
    assert chunk_text("") == []
    assert chunk_text("one two", size=10, overlap=2) == ["one two"]
    with pytest.raises(ValueError):
        chunk_text("a b", size=5, overlap=5)


def test_search_ranks_relevant_chunk_first():
    index = SearchIndex(fake_embedder)
    index.add([
        Chunk("neural networks learn weights by gradient descent", "a.pdf", 1),
        Chunk("photosynthesis converts sunlight into chemical energy", "b.pdf", 3),
        Chunk("the french revolution began in 1789", "c.pdf", 2),
    ])
    results = index.search("how does photosynthesis use sunlight", k=2)
    assert results[0].chunk.source == "b.pdf"
    assert results[0].chunk.page == 3
    assert results[0].score > results[1].score


def test_search_filters_by_source_and_handles_empty():
    index = SearchIndex(fake_embedder)
    assert index.search("anything") == []
    index.add([Chunk("cats and dogs", "a.pdf", 1), Chunk("cats and mice", "b.pdf", 1)])
    assert {r.chunk.source for r in index.search("cats", k=5, sources={"b.pdf"})} == {"b.pdf"}
    assert index.search("   ") == []


def test_save_and_load_roundtrip(tmp_path):
    index = SearchIndex(fake_embedder)
    index.add([Chunk("graph neural networks", "g.pdf", 4)])
    index.save(tmp_path)
    loaded = SearchIndex.load(tmp_path, fake_embedder)
    assert loaded.chunks == index.chunks
    assert loaded.search("graph networks")[0].chunk.page == 4


def test_load_pdf_keeps_page_numbers(tmp_path):
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    path = tmp_path / "paper.pdf"
    c = canvas.Canvas(str(path))
    c.drawString(72, 720, "Introduction to transformers and attention.")
    c.showPage()
    c.drawString(72, 720, "Results on the benchmark dataset.")
    c.save()

    chunks = load_pdf(path)
    assert [ch.page for ch in chunks] == [1, 2]
    assert chunks[0].source == "paper.pdf"
    assert "attention" in chunks[0].text

    index = SearchIndex(fake_embedder)
    index.add(chunks)
    assert index.search("benchmark results")[0].chunk.page == 2
