"""Retrieval evaluation.

A RAG system is only as good as what it retrieves — if the right chunk is
not in the top-k, no amount of prompting will produce a correct answer.
This module measures that half of the pipeline, which is the half you can
measure cheaply, deterministically, and without spending an API call.

Metrics
-------
**Hit Rate@k** — fraction of questions where at least one relevant chunk
appears in the top k. The blunt "did retrieval work at all" number.

**MRR** (Mean Reciprocal Rank) — 1/rank of the first relevant chunk,
averaged. Rewards putting the right chunk *first*, which matters because
the model attends to earlier sources more strongly.

**Recall@k** — fraction of all known-relevant chunks that were retrieved.
Distinguishes "found one good chunk" from "found the whole answer".

Relevance is judged by substring match: a chunk counts as relevant when it
contains any of the case-insensitive `expect` strings for that question.
That is a deliberate trade-off — it needs no human-labelled chunk IDs and
stays valid when chunk boundaries change, which is exactly what you need
when the thing you are tuning *is* the chunking.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import TOP_K
from .store import Hit, VectorStore


@dataclass
class EvalCase:
    """One golden question and the evidence that should be retrieved for it."""

    question: str
    expect: list[str]  # a chunk is relevant if it contains any of these
    expect_source: str | None = None  # optional: restrict to one source_id
    note: str = ""

    @classmethod
    def from_dict(cls, raw: dict) -> "EvalCase":
        return cls(
            question=raw["question"],
            expect=raw["expect"],
            expect_source=raw.get("expect_source"),
            note=raw.get("note", ""),
        )


@dataclass
class CaseResult:
    """How retrieval performed on a single question."""

    case: EvalCase
    hit: bool
    first_relevant_rank: int | None
    relevant_retrieved: int
    total_expected: int
    top_score: float

    @property
    def reciprocal_rank(self) -> float:
        return 1.0 / self.first_relevant_rank if self.first_relevant_rank else 0.0

    @property
    def recall(self) -> float:
        if self.total_expected == 0:
            return 0.0
        return self.relevant_retrieved / self.total_expected


@dataclass
class EvalReport:
    """Aggregate results across a golden set."""

    k: int
    results: list[CaseResult] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.hit for r in self.results) / len(self.results)

    @property
    def mrr(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.reciprocal_rank for r in self.results) / len(self.results)

    @property
    def recall(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.recall for r in self.results) / len(self.results)

    @property
    def failures(self) -> list[CaseResult]:
        """Questions where nothing relevant was retrieved — the ones to fix."""
        return [r for r in self.results if not r.hit]

    def summary(self) -> str:
        lines = [
            f"Retrieval evaluation — {len(self.results)} questions, k={self.k}",
            "",
            f"  Hit Rate@{self.k}   {self.hit_rate:.1%}",
            f"  MRR              {self.mrr:.3f}",
            f"  Recall@{self.k}     {self.recall:.1%}",
        ]
        if self.failures:
            lines += ["", f"  Missed ({len(self.failures)}):"]
            lines += [f"    - {r.case.question}" for r in self.failures]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "k": self.k,
            "questions": len(self.results),
            "hit_rate": round(self.hit_rate, 4),
            "mrr": round(self.mrr, 4),
            "recall": round(self.recall, 4),
            "cases": [
                {
                    "question": r.case.question,
                    "hit": r.hit,
                    "first_relevant_rank": r.first_relevant_rank,
                    "recall": round(r.recall, 4),
                    "top_score": round(r.top_score, 4),
                }
                for r in self.results
            ],
        }


def _is_relevant(hit: Hit, case: EvalCase) -> tuple[bool, set[str]]:
    """Does this hit satisfy the case, and which expectations did it cover?"""
    if case.expect_source and hit.source_id != case.expect_source:
        return False, set()
    haystack = hit.text.lower()
    matched = {e for e in case.expect if e.lower() in haystack}
    return bool(matched), matched


def evaluate_case(store: VectorStore, case: EvalCase, k: int = TOP_K) -> CaseResult:
    """Run one question through retrieval and score it."""
    hits = store.search(case.question, k=k)

    first_rank: int | None = None
    covered: set[str] = set()

    for rank, hit in enumerate(hits, start=1):
        relevant, matched = _is_relevant(hit, case)
        if relevant:
            covered |= matched
            if first_rank is None:
                first_rank = rank

    return CaseResult(
        case=case,
        hit=first_rank is not None,
        first_relevant_rank=first_rank,
        relevant_retrieved=len(covered),
        total_expected=len(case.expect),
        top_score=hits[0].score if hits else 0.0,
    )


def evaluate(store: VectorStore, cases: list[EvalCase], k: int = TOP_K) -> EvalReport:
    """Run a golden set against the store."""
    report = EvalReport(k=k)
    for case in cases:
        report.results.append(evaluate_case(store, case, k=k))
    return report


def load_cases(path: str | Path) -> list[EvalCase]:
    """Load a golden set from JSONL (one case per line)."""
    cases: list[EvalCase] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cases.append(EvalCase.from_dict(json.loads(line)))
    return cases


def sweep_k(store: VectorStore, cases: list[EvalCase], ks: list[int]) -> dict[int, EvalReport]:
    """Evaluate across several k values.

    Useful for choosing TOP_K: more chunks raise hit rate but dilute the
    prompt and cost tokens, so the interesting point is where hit rate
    stops improving.
    """
    return {k: evaluate(store, cases, k=k) for k in ks}
