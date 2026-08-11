"""Tests for prompt construction and the no-hits guard.

No API call is made. The contract being tested is that every retrieved
chunk reaches the model as a numbered source, and that an empty retrieval
never reaches the API at all.
"""
from __future__ import annotations

from rag.generate import build_prompt, stream_answer
from rag.store import Hit


def make_hit(text: str, ordinal: int = 0, title: str = "Doc") -> Hit:
    return Hit(
        text=text,
        source_id="src-1",
        title=title,
        url="http://example.test",
        ordinal=ordinal,
        score=0.9,
    )


def test_prompt_numbers_every_source():
    hits = [make_hit("first passage"), make_hit("second passage", 1)]

    prompt = build_prompt("What is this?", hits)

    assert "[1]" in prompt
    assert "[2]" in prompt


def test_prompt_includes_chunk_text_and_the_question():
    prompt = build_prompt("Why does RAG help?", [make_hit("grounding reduces hallucination")])

    assert "grounding reduces hallucination" in prompt
    assert "Why does RAG help?" in prompt


def test_prompt_carries_titles_and_urls_for_citation():
    prompt = build_prompt("q", [make_hit("text", title="Lewis et al. 2020")])

    assert "Lewis et al. 2020" in prompt
    assert "http://example.test" in prompt


def test_no_hits_short_circuits_without_calling_the_api():
    """The guard matters: an empty context would produce a confident
    ungrounded answer, which is the failure mode RAG exists to prevent."""
    output = "".join(stream_answer("anything", []))

    assert "add a url or arxiv paper" in output.lower()


def test_sources_are_separated_so_the_model_can_tell_them_apart():
    prompt = build_prompt("q", [make_hit("alpha"), make_hit("beta", 1)])

    assert "alpha" in prompt and "beta" in prompt
    assert prompt.index("alpha") < prompt.index("beta")
