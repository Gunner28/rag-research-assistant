"""Tests for the retrieval evaluation harness.

These use a fake store rather than real embeddings so the metrics
themselves are verified against known rankings — if MRR is wrong, the test
fails for that reason and not because a model returned something different
today.
"""
from __future__ import annotations

import json

import pytest

from rag.evaluate import (
    EvalCase,
    EvalReport,
    evaluate,
    evaluate_case,
    load_cases,
    sweep_k,
)
from rag.store import Hit


class FakeStore:
    """A store that returns a fixed ranking, so metrics are deterministic."""

    def __init__(self, ranked_texts: list[str], source_id: str = "src-1") -> None:
        self._hits = [
            Hit(
                text=text,
                source_id=source_id,
                title="Doc",
                url="http://example.test",
                ordinal=i,
                score=1.0 - (i * 0.1),
            )
            for i, text in enumerate(ranked_texts)
        ]
        self.size = len(ranked_texts)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        _ = query
        return self._hits[:k]


def test_relevant_chunk_at_rank_one_gives_perfect_scores():
    store = FakeStore(["RAG-Sequence and RAG-Token", "unrelated", "unrelated"])
    case = EvalCase(question="variants?", expect=["RAG-Sequence"])

    result = evaluate_case(store, case, k=3)

    assert result.hit is True
    assert result.first_relevant_rank == 1
    assert result.reciprocal_rank == 1.0
    assert result.recall == 1.0


def test_reciprocal_rank_reflects_position():
    """A relevant chunk at rank 3 is worth 1/3, not a full point."""
    store = FakeStore(["noise", "noise", "mentions DPR here"])
    case = EvalCase(question="retriever?", expect=["DPR"])

    result = evaluate_case(store, case, k=3)

    assert result.first_relevant_rank == 3
    assert result.reciprocal_rank == pytest.approx(1 / 3)


def test_complete_miss_scores_zero():
    store = FakeStore(["noise", "more noise"])
    case = EvalCase(question="retriever?", expect=["DPR"])

    result = evaluate_case(store, case, k=2)

    assert result.hit is False
    assert result.first_relevant_rank is None
    assert result.reciprocal_rank == 0.0
    assert result.recall == 0.0


def test_partial_recall_when_only_some_expectations_are_covered():
    store = FakeStore(["mentions BART only", "noise"])
    case = EvalCase(question="components?", expect=["BART", "DPR"])

    result = evaluate_case(store, case, k=2)

    assert result.hit is True
    assert result.recall == 0.5


def test_matching_is_case_insensitive():
    store = FakeStore(["Dense Passage Retriever is used"])
    case = EvalCase(question="retriever?", expect=["dense passage retriever"])

    assert evaluate_case(store, case, k=1).hit is True


def test_expect_source_filters_out_matches_from_other_documents():
    """A right-looking string in the wrong document is not a hit."""
    store = FakeStore(["RAG-Sequence and RAG-Token"], source_id="wrong-doc")
    case = EvalCase(question="variants?", expect=["RAG-Sequence"], expect_source="right-doc")

    assert evaluate_case(store, case, k=1).hit is False


def test_k_truncates_the_candidate_list():
    """A chunk below the cut-off must not count as retrieved."""
    store = FakeStore(["noise", "noise", "mentions DPR"])
    case = EvalCase(question="retriever?", expect=["DPR"])

    assert evaluate_case(store, case, k=2).hit is False
    assert evaluate_case(store, case, k=3).hit is True


def test_report_aggregates_hit_rate_and_mrr():
    store = FakeStore(["mentions DPR", "noise"])
    cases = [
        EvalCase(question="a", expect=["DPR"]),  # rank 1 -> RR 1.0
        EvalCase(question="b", expect=["absent"]),  # miss -> RR 0.0
    ]

    report = evaluate(store, cases, k=2)

    assert report.hit_rate == 0.5
    assert report.mrr == 0.5
    assert len(report.failures) == 1


def test_empty_report_does_not_divide_by_zero():
    report = EvalReport(k=5)

    assert report.hit_rate == 0.0
    assert report.mrr == 0.0
    assert report.recall == 0.0


def test_sweep_reports_one_entry_per_k():
    store = FakeStore(["noise", "noise", "mentions DPR"])
    cases = [EvalCase(question="retriever?", expect=["DPR"])]

    reports = sweep_k(store, cases, [1, 3])

    assert reports[1].hit_rate == 0.0
    assert reports[3].hit_rate == 1.0


def test_load_cases_parses_jsonl_and_skips_comments(tmp_path):
    path = tmp_path / "golden.jsonl"
    path.write_text(
        "# a comment\n"
        "\n"
        + json.dumps({"question": "q1", "expect": ["a"]})
        + "\n"
        + json.dumps({"question": "q2", "expect": ["b"], "expect_source": "s1"})
        + "\n",
        encoding="utf-8",
    )

    cases = load_cases(path)

    assert len(cases) == 2
    assert cases[1].expect_source == "s1"


def test_report_serialises_to_json():
    store = FakeStore(["mentions DPR"])
    report = evaluate(store, [EvalCase(question="a", expect=["DPR"])], k=1)

    payload = report.to_dict()

    assert payload["questions"] == 1
    assert payload["hit_rate"] == 1.0
    assert payload["cases"][0]["first_relevant_rank"] == 1
