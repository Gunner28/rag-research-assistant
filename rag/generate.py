"""Answer synthesis with Google Gemini, grounded in retrieved chunks.

We build a prompt that presents each retrieved chunk as a numbered source and
instruct the model to answer *only* from those sources and cite them inline as
[1], [2], etc. Gemini's free tier makes this a no-cost backend; the retrieval
half of the pipeline (embeddings) already runs locally for free.

The public interface (`stream_answer`, `answer`) is backend-agnostic, so the
rest of the app doesn't care which model produces the text.
"""
from __future__ import annotations

from collections.abc import Iterator

from .config import GEMINI_MODEL, MAX_TOKENS, require_api_key
from .store import Hit

SYSTEM_PROMPT = (
    "You are a precise research assistant. Answer the user's question using ONLY "
    "the numbered sources provided. Cite every claim inline with bracketed numbers "
    "that match the sources, e.g. [1] or [2][3]. If the sources do not contain the "
    "answer, say so plainly — do not rely on outside knowledge or invent details. "
    "Be concise and lead with the direct answer."
)

_client = None


def _get_client():
    """Lazily construct and cache the Gemini client."""
    global _client
    if _client is None:
        from google import genai

        api_key = require_api_key()  # fail fast with a clear message if unset
        _client = genai.Client(api_key=api_key)
    return _client


def _format_sources(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        blocks.append(f"[{i}] {h.title} ({h.url})\n{h.text}")
    return "\n\n".join(blocks)


def build_prompt(question: str, hits: list[Hit]) -> str:
    """Assemble the full prompt: sources block followed by the question."""
    sources = _format_sources(hits)
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def stream_answer(question: str, hits: list[Hit]) -> Iterator[str]:
    """Yield answer text incrementally as Gemini generates it.

    If there are no retrieved chunks, yields a single explanatory message
    rather than calling the API with an empty context.
    """
    if not hits:
        yield (
            "I don't have any indexed sources yet. Add a URL or arXiv paper "
            "in the sidebar first, then ask again."
        )
        return

    from google.genai import types

    client = _get_client()
    stream = client.models.generate_content_stream(
        model=GEMINI_MODEL,
        contents=build_prompt(question, hits),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=MAX_TOKENS,
        ),
    )
    for event in stream:
        # Some events (e.g. safety-only chunks) carry no text.
        if getattr(event, "text", None):
            yield event.text


def answer(question: str, hits: list[Hit]) -> str:
    """Non-streaming convenience wrapper (used by the CLI / tests)."""
    return "".join(stream_answer(question, hits))
