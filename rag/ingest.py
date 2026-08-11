"""Ingestion: turn a URL or arXiv reference into clean text.

Supports:
  - arXiv IDs / arxiv.org URLs  -> title, abstract, and PDF full text
  - generic web pages           -> readable text extracted from the HTML
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

import requests

# arXiv id like "2401.01234" or "2401.01234v2", optionally with a category prefix
_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5}(v\d+)?)")
_ARXIV_URL_RE = re.compile(r"arxiv\.org/(abs|pdf)/([^\s?]+)", re.IGNORECASE)

_USER_AGENT = "RAG-Research-Assistant/1.0 (+https://example.local)"
_TIMEOUT = 30


@dataclass
class Document:
    """A single ingested source before chunking."""
    source_id: str      # canonical identifier (URL or arxiv:ID)
    title: str
    text: str
    url: str


def _http_get(url: str, **kwargs) -> requests.Response:
    headers = {"User-Agent": _USER_AGENT}
    resp = requests.get(url, headers=headers, timeout=_TIMEOUT, **kwargs)
    resp.raise_for_status()
    return resp


def looks_like_arxiv(text: str) -> str | None:
    """Return a normalized arXiv id if the input references one, else None."""
    text = text.strip()
    m = _ARXIV_URL_RE.search(text)
    if m:
        candidate = m.group(2)
        idm = _ARXIV_ID_RE.search(candidate)
        if idm:
            return idm.group(1)
    # bare id (only when the whole string is essentially the id)
    if _ARXIV_ID_RE.fullmatch(text):
        return text
    return None


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    parts = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            # A single unreadable page shouldn't sink the whole document.
            continue
    return "\n".join(parts)


def ingest_arxiv(arxiv_id: str) -> Document:
    """Fetch an arXiv paper's metadata + full PDF text."""
    import arxiv

    search = arxiv.Search(id_list=[arxiv_id])
    result = next(arxiv.Client().results(search))

    title = result.title.strip()
    abstract = result.summary.strip()

    body = ""
    try:
        pdf_resp = _http_get(result.pdf_url)
        body = _extract_pdf_text(pdf_resp.content)
    except Exception:
        # Fall back to the abstract if the PDF can't be parsed.
        body = ""

    text = f"Title: {title}\n\nAbstract: {abstract}\n\n{body}".strip()
    return Document(
        source_id=f"arxiv:{arxiv_id}",
        title=title,
        text=text,
        url=result.entry_id,
    )


def _clean_html(html: str) -> tuple[str, str]:
    """Return (title, readable_text) from an HTML string."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")

    # Drop non-content elements.
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()

    title = (soup.title.string.strip() if soup.title and soup.title.string else "").strip()

    # Prefer <article> / <main> when present; otherwise the whole body.
    root = soup.find("article") or soup.find("main") or soup.body or soup
    text = root.get_text(separator="\n")

    # Collapse runs of blank lines / whitespace.
    lines = [ln.strip() for ln in text.splitlines()]
    text = "\n".join(ln for ln in lines if ln)
    return title, text


def ingest_url(url: str) -> Document:
    """Fetch a web page (or PDF URL) and extract readable text."""
    resp = _http_get(url)
    content_type = resp.headers.get("Content-Type", "").lower()

    if "application/pdf" in content_type or url.lower().endswith(".pdf"):
        text = _extract_pdf_text(resp.content)
        title = url.rsplit("/", 1)[-1]
    else:
        title, text = _clean_html(resp.text)
        title = title or url

    return Document(source_id=url, title=title, text=text, url=url)


def ingest(reference: str) -> Document:
    """Ingest any supported reference (arXiv id/url or generic url).

    Raises ValueError if the text is empty after extraction.
    """
    reference = reference.strip()
    arxiv_id = looks_like_arxiv(reference)
    doc = ingest_arxiv(arxiv_id) if arxiv_id else ingest_url(reference)

    if not doc.text.strip():
        raise ValueError(f"No extractable text found for: {reference}")
    return doc
