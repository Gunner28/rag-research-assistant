# 📚 RAG-Powered Research Assistant

Ask questions and get answers **grounded in your own sources** — web pages and
arXiv papers — with inline citations back to the exact chunks that support each
claim.

Built with **Google Gemini** (free tier) for answer synthesis and a **local
embedding model** (`sentence-transformers`) for retrieval. Embeddings run on
your machine at no cost; generation uses Gemini's free API tier — so the whole
project is free to run.

---

## How it works

```
 Add source ──▶ fetch text ──▶ chunk ──▶ embed (local) ──▶ FAISS index
                                                                │
 Ask question ─▶ embed question ─▶ FAISS top-k ─▶ cited prompt ─▶ Gemini ─▶ streamed answer + sources
```

- **Ingestion** (`rag/ingest.py`) — pulls readable text from a URL (HTML or PDF)
  or an arXiv ID/link (metadata + full PDF text).
- **Chunking** (`rag/chunk.py`) — paragraph-aware splitting with overlap.
- **Vector store** (`rag/store.py`) — `all-MiniLM-L6-v2` embeddings in a FAISS
  cosine-similarity index, persisted to `data/`.
- **Generation** (`rag/generate.py`) — Gemini answers **only** from the retrieved
  chunks and cites them inline as `[1]`, `[2]`, …, streaming the response token
  by token. The backend is isolated here, so swapping in another model later
  means editing just this one file.

---

## Setup

Requires **Python 3.10+**.

```bash
# 1. (recommended) create a virtual environment
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS/Linux:         source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. get a FREE Gemini API key at https://aistudio.google.com/apikey, then set it
#    PowerShell:  $env:GEMINI_API_KEY = "your-key"
#    bash/zsh:    export GEMINI_API_KEY=your-key
```

The first run downloads the embedding model (~90 MB) — that's a one-time cost.

---

## Run the web app

```bash
streamlit run app.py
```

1. In the sidebar, paste a **URL** or an **arXiv ID** (e.g. `2005.11401`) and
   click **Index source**.
2. Ask a question in the chat box.
3. Read the streamed, cited answer; expand **Sources** to see the retrieved
   chunks and their similarity scores.

---

## Run from the command line

```bash
python cli.py add https://en.wikipedia.org/wiki/Retrieval-augmented_generation
python cli.py add 2005.11401
python cli.py sources
python cli.py ask "What problem does RAG solve?"
python cli.py clear          # delete the index and start over
```

---

## Measuring retrieval

A RAG system is only as good as what it retrieves: if the right chunk is
not in the top-k, no amount of prompting will recover the answer — the
model is being asked to reason from evidence it never received.

That half of the pipeline can be measured **offline, deterministically,
and without spending an API call**, so it is measured here.

```bash
python cli.py eval evals/rag_paper.jsonl
```

```
Retrieval evaluation — 8 questions, k=5

  Hit Rate@5   100.0%
  MRR              0.754
  Recall@5     68.8%
```

| Metric | Question it answers |
|---|---|
| **Hit Rate@k** | Did retrieval surface anything relevant at all? |
| **MRR** | Did it put the right chunk *near the top*? |
| **Recall@k** | Did it find *all* the relevant evidence, or only some? |

MRR is tracked separately from hit rate because a model attends more
strongly to earlier sources — a correct chunk at rank 8 is not worth the
same as one at rank 1.

### Choosing `k`

Raising `k` always helps recall, but costs tokens and dilutes the prompt.
`sweep` finds the point where that stops paying:

```bash
python cli.py sweep evals/rag_paper.jsonl --ks 1 3 5 10 20
```

```
     k   Hit Rate     MRR   Recall
  ----  ---------  ------  -------
     1     62.5%   0.625   41.7%
     3     87.5%   0.729   62.5%
     5    100.0%   0.754   68.8%
    10    100.0%   0.754   79.2%
    20    100.0%   0.754   85.4%
```

Measured against arXiv 2005.11401 (76 chunks). Hit rate and MRR both
plateau at **k=5**, which is why `TOP_K` defaults to 5 — past that point
the extra chunks add recall the answer does not need while consuming
context. That default is now an empirical result rather than a guess.

### Writing your own golden set

One JSON object per line. A chunk counts as relevant when it contains any
`expect` string (case-insensitive):

```json
{"question": "What retriever does RAG use?", "expect": ["DPR", "dense passage"]}
```

Substring matching is deliberate: it needs no human-labelled chunk IDs and
stays valid when chunk boundaries move — which matters, because chunking is
the main thing you tune.

---

## Tests

```bash
pip install pytest && python -m pytest tests/ -q
```

24 tests, none of which call an API or load an embedding model — the model
is loaded lazily in `store.py`, so the suite runs without `torch`.

---

## Configuration

Everything tunable lives in `rag/config.py` and can be overridden by environment
variables:

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | — (required) | Your free Gemini API key ([get one](https://aistudio.google.com/apikey)) |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Generation model (any free-tier Gemini model) |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local retrieval model |
| `RAG_DATA_DIR` | `./data` | Where the FAISS index + metadata are stored |

Other tunables in `config.py`: `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `MAX_TOKENS`.

Values can also live in a `.env` file at the project root, so the key does
not need re-exporting in every new terminal. Real environment variables
take precedence:

```
GEMINI_API_KEY=your-key
```

---

## Notes & limitations

- The index is a flat FAISS index — exact search, great up to tens of thousands
  of chunks. For larger corpora, swap in an IVF/HNSW index in `store.py`.
- Only text is extracted; images, tables, and equations in PDFs may be lossy.
- Answers are constrained to indexed sources — if nothing relevant is found,
  the model will say so rather than guess.
- Gemini's free tier has per-minute / per-day request limits. For occasional
  research use you're very unlikely to hit them; if you do, wait a minute or
  set `GEMINI_MODEL` to a lighter model.

---

## Project layout

```
app.py              Streamlit UI
cli.py              command-line interface
requirements.txt
rag/
  config.py         settings, .env loading, env resolution
  ingest.py         URL / arXiv → text
  chunk.py          text → overlapping chunks
  store.py          embeddings + FAISS index (+ persistence)
  generate.py       retrieved chunks → cited Gemini answer
  evaluate.py       retrieval metrics (Hit Rate, MRR, Recall)
evals/
  rag_paper.jsonl   golden question set for arXiv 2005.11401
tests/              24 tests; no API calls, no model download
data/               persisted index (gitignored, created on first index)
```

See [CHANGELOG.md](CHANGELOG.md) for what changed between versions and why.
