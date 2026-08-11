"""Streamlit UI for the RAG-Powered Research Assistant.

Run with:  streamlit run app.py
Requires:  GEMINI_API_KEY in the environment.
"""
from __future__ import annotations

import os

import streamlit as st

from rag.chunk import chunk_document
from rag.config import GEMINI_MODEL, TOP_K
from rag.generate import stream_answer
from rag.ingest import ingest
from rag.store import VectorStore

st.set_page_config(page_title="RAG Research Assistant", page_icon="📚", layout="wide")


# --- state ---
@st.cache_resource
def get_store() -> VectorStore:
    """One shared, persisted store per server process."""
    return VectorStore.load()


store = get_store()

if "history" not in st.session_state:
    st.session_state.history = []  # list of {"role", "content", "hits"}


# --- sidebar: ingestion + status ---
with st.sidebar:
    st.header("📥 Add sources")
    st.caption("Paste a web page URL or an arXiv ID / link, then index it.")

    ref = st.text_input(
        "URL or arXiv reference",
        placeholder="https://... or 2401.01234",
        label_visibility="collapsed",
    )
    if st.button("Index source", type="primary", use_container_width=True):
        if not ref.strip():
            st.warning("Enter a URL or arXiv reference first.")
        else:
            try:
                with st.spinner("Fetching and indexing…"):
                    doc = ingest(ref)
                    chunks = chunk_document(doc)
                    added = store.add_chunks(chunks)
                    store.save()
                st.success(f"Indexed “{doc.title}” — {added} chunks.")
            except Exception as exc:  # surface the real cause to the user
                st.error(f"Failed to index: {exc}")

    st.divider()
    st.subheader("Indexed sources")
    sources = store.sources()
    if not sources:
        st.caption("None yet.")
    else:
        for s in sources:
            st.markdown(f"- [{s['title']}]({s['url']}) · {s['chunks']} chunks")
    st.caption(f"Total chunks: {store.size}")

    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        st.divider()
        st.error("GEMINI_API_KEY is not set — answering will fail.")


# --- main: chat ---
st.title("📚 RAG Research Assistant")
st.caption(f"Grounded answers from your indexed sources · model: `{GEMINI_MODEL}`")


def render_sources(hits) -> None:
    """Show the retrieved chunks behind an answer, with scores and snippets."""
    with st.expander(f"Sources ({len(hits)})"):
        for i, h in enumerate(hits, start=1):
            st.markdown(
                f"**[{i}] [{h.title}]({h.url})** · similarity {h.score:.2f}\n\n"
                f"> {h.text[:400]}{'…' if len(h.text) > 400 else ''}"
            )


# Replay prior turns.
for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("hits"):
            render_sources(turn["hits"])


question = st.chat_input("Ask a question about your sources…")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    hits = store.search(question, k=TOP_K)

    with st.chat_message("assistant"):
        answer_text = st.write_stream(stream_answer(question, hits))
        if hits:
            render_sources(hits)

    st.session_state.history.append(
        {"role": "assistant", "content": answer_text, "hits": hits}
    )
