"""Split ingested documents into overlapping chunks for embedding."""
from __future__ import annotations

from dataclasses import dataclass

from .config import CHUNK_OVERLAP, CHUNK_SIZE
from .ingest import Document


@dataclass
class Chunk:
    """A retrievable unit of text with provenance back to its source."""
    text: str
    source_id: str
    title: str
    url: str
    ordinal: int        # position of this chunk within its source


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    """Sliding-window split on character count, preferring paragraph breaks.

    We first pack whole paragraphs up to `size`, which keeps chunks
    semantically coherent; only oversized paragraphs are hard-split.
    """
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks: list[str] = []
    buf = ""

    def flush():
        nonlocal buf
        if buf.strip():
            chunks.append(buf.strip())
        buf = ""

    for para in paragraphs:
        if len(para) > size:
            flush()
            # Hard-split an oversized paragraph with overlap.
            start = 0
            step = max(1, size - overlap)
            while start < len(para):
                chunks.append(para[start:start + size].strip())
                start += step
            continue

        if len(buf) + len(para) + 1 <= size:
            buf = f"{buf}\n{para}" if buf else para
        else:
            flush()
            buf = para
    flush()

    # Apply overlap between adjacent paragraph-packed chunks by prepending
    # the tail of the previous chunk.
    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = chunks[i - 1][-overlap:]
            overlapped.append(f"{tail} {chunks[i]}".strip())
        chunks = overlapped

    return [c for c in chunks if c]


def chunk_document(doc: Document) -> list[Chunk]:
    pieces = _split_text(doc.text, CHUNK_SIZE, CHUNK_OVERLAP)
    return [
        Chunk(
            text=piece,
            source_id=doc.source_id,
            title=doc.title,
            url=doc.url,
            ordinal=i,
        )
        for i, piece in enumerate(pieces)
    ]
