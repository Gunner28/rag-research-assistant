"""Tests for document chunking.

Chunking is the lever with the largest effect on retrieval quality, so its
invariants are worth pinning: nothing is silently dropped, oversized
paragraphs are split rather than truncated, and provenance survives.
"""
from __future__ import annotations

from rag.chunk import _split_text, chunk_document
from rag.ingest import Document


def make_doc(text: str) -> Document:
    return Document(
        source_id="src-1",
        title="Test Document",
        url="http://example.test/doc",
        text=text,
    )


def test_short_document_becomes_a_single_chunk():
    chunks = _split_text("One short paragraph.", size=1000, overlap=100)

    assert chunks == ["One short paragraph."]


def test_paragraphs_are_packed_up_to_the_size_limit():
    text = "\n".join(["A" * 300, "B" * 300, "C" * 300])

    chunks = _split_text(text, size=700, overlap=0)

    # 300+300 fits in 700; the third paragraph starts a new chunk.
    assert len(chunks) == 2


def test_oversized_paragraph_is_hard_split_not_truncated():
    text = "X" * 2500

    chunks = _split_text(text, size=1000, overlap=0)

    assert len(chunks) == 3
    assert sum(len(c) for c in chunks) == 2500


def test_overlap_carries_context_between_chunks():
    text = "\n".join(["A" * 500, "B" * 500])

    with_overlap = _split_text(text, size=600, overlap=50)

    assert len(with_overlap) == 2
    # The second chunk begins with the tail of the first.
    assert with_overlap[1].startswith("A" * 50)


def test_blank_lines_do_not_create_empty_chunks():
    text = "First.\n\n\n\nSecond."

    chunks = _split_text(text, size=1000, overlap=0)

    assert all(c.strip() for c in chunks)


def test_chunk_document_preserves_provenance_and_order():
    doc = make_doc("\n".join(["P" * 400, "Q" * 400, "R" * 400]))

    chunks = chunk_document(doc)

    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert all(c.source_id == "src-1" for c in chunks)
    assert all(c.url == "http://example.test/doc" for c in chunks)


def test_empty_document_produces_no_chunks():
    assert chunk_document(make_doc("")) == []
