# Changelog

## 0.2.0 — 2026-08-11

The first version was a working pipeline with no way to tell whether it
worked *well*. This release adds measurement.

### New — retrieval evaluation (`rag/evaluate.py`)

A RAG system is only as good as what it retrieves. If the right chunk is
not in the top-k, no prompt engineering will recover the answer — the model
is being asked to reason from evidence it never received. That half of the
pipeline is also the half you can measure cheaply: deterministically,
offline, without spending an API call.

Three metrics, each answering a different question:

| Metric | Question it answers |
|---|---|
| **Hit Rate@k** | Did retrieval surface anything relevant at all? |
| **MRR** | Did it put the right chunk *near the top*? |
| **Recall@k** | Did it find *all* the relevant evidence, or just some? |

MRR matters separately from hit rate because a model attends more strongly
to earlier sources; a relevant chunk at rank 8 is not worth the same as one
at rank 1.

Relevance is judged by case-insensitive substring match against an
`expect` list. This is a deliberate trade-off: it requires no
human-labelled chunk IDs, and it stays valid when chunk boundaries move —
which matters, because chunking is the main thing you tune.

New commands:

```bash
python cli.py eval evals/rag_paper.jsonl          # score the golden set
python cli.py eval evals/rag_paper.jsonl --json   # machine-readable
python cli.py sweep evals/rag_paper.jsonl --ks 1 3 5 10
```

`sweep` exists to answer a real tuning question: raising `k` always helps
hit rate, but costs tokens and dilutes the prompt. The useful value of `k`
is the smallest one where hit rate plateaus.

A golden set for arXiv 2005.11401 (the original RAG paper) ships in
`evals/rag_paper.jsonl` — eight questions spanning motivation,
architecture, components, and results.

**First measured result** (8 questions against the 76-chunk index):

```
     k   Hit Rate     MRR   Recall
     1     62.5%   0.625   41.7%
     3     87.5%   0.729   62.5%
     5    100.0%   0.754   68.8%
    10    100.0%   0.754   79.2%
    20    100.0%   0.754   85.4%
```

Hit rate and MRR both plateau at **k=5** — the existing `TOP_K=5` default
turns out to be the right one, but it is now an empirical result rather
than a guess. Recall keeps climbing past that point, which is expected:
retrieving more chunks finds more supporting evidence, but the answer
already had what it needed by rank 5.

### New — test suite

24 tests, none of which call an API or load an embedding model:

- `tests/test_evaluate.py` — metric correctness against fixed rankings, so
  a failure means the maths is wrong, not that a model drifted.
- `tests/test_chunk.py` — chunking invariants: nothing dropped, oversized
  paragraphs split rather than truncated, provenance preserved.
- `tests/test_generate.py` — prompt assembly, and the guard that stops an
  empty retrieval from reaching the API (an ungrounded confident answer is
  the exact failure RAG exists to prevent).

The suite runs without `torch` or `sentence-transformers`, because
`store.py` loads the embedding model lazily. That was already good design;
the tests now depend on it.

### Added

- **`.env` support** — `rag/config.py` reads a `.env` file at startup so
  the API key does not have to be re-exported in every new terminal. Real
  environment variables still take precedence. Written by hand (about a
  dozen lines) rather than adding `python-dotenv`.
- **`python cli.py clear`** — deletes the persisted index so the corpus can
  be rebuilt from scratch.

### Removed

- **`.claude/settings.local.json`** — contained an internal hostname and
  Windows user path from the machine the project was first built on. Not
  something to publish.

---

## 0.1.0 — 2026-07-30

Initial build: ingestion (HTML, PDF, arXiv), paragraph-aware chunking with
overlap, local `sentence-transformers` embeddings, a FAISS inner-product
index over normalised vectors, a Streamlit UI, and a CLI.

Generation was first written against the Claude API, then moved to Google
Gemini's free tier. Because the LLM sits behind a `stream_answer()` /
`answer()` interface in a single module, that swap touched `rag/generate.py`
and two config keys — ingestion, chunking, embeddings, the FAISS store, the
UI, and the CLI were all untouched.

Retrieval was verified end-to-end: arXiv 2005.11401 indexed to **76
chunks**, with a representative query returning top-3 cosine scores of
**0.62 / 0.61 / 0.55** and correctly surfacing the abstract.
