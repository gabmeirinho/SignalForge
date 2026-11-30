import pytest

from signalforge.evaluation.dataset import load_dataset
from signalforge.evaluation.fixture_index import DEFAULT_FIXTURE_DATASET
from signalforge.evaluation.metrics import (
    recall_at_k,
    reciprocal_rank,
    required_labels,
    score_case,
    summarize,
)


def _case(case_id="c", query_class="lookup", relevant=None) -> dict:
    if relevant is None:
        relevant = [
            {"label": "a", "grade": 2},
            {"label": "b", "grade": 2},
            {"label": "r", "grade": 1},
        ]
    return {"id": case_id, "query_class": query_class, "relevant": relevant}


def test_required_labels_ignore_related_passages():
    assert required_labels(_case()) == {"a", "b"}


@pytest.mark.parametrize(
    ("retrieved", "expected"),
    [
        (["a", "b", "x"], 1.0),
        (["x", "a", "y"], 0.5),
        (["r", "x", "y"], 0.0),  # a related passage earns no recall
        ([], 0.0),
        (["a", "a", "x"], 0.5),  # a duplicate is not a second hit
    ],
)
def test_recall_at_k(retrieved, expected):
    assert recall_at_k(retrieved, {"a", "b"}) == expected


@pytest.mark.parametrize(
    ("retrieved", "expected"),
    [
        (["a", "x", "y"], 1.0),
        (["x", "b", "y"], 0.5),
        (["r", "x", "a"], 1 / 3),  # the related passage at rank 1 does not count
        (["x", "y", "z"], 0.0),
        ([], 0.0),
    ],
)
def test_reciprocal_rank_uses_the_first_required_hit(retrieved, expected):
    assert reciprocal_rank(retrieved, {"a", "b"}) == pytest.approx(expected)


def test_metrics_reject_cases_without_required_passages():
    with pytest.raises(ValueError):
        recall_at_k(["a"], set())
    with pytest.raises(ValueError):
        reciprocal_rank(["a"], set())


def test_score_case_reports_hits_and_misses():
    score = score_case(_case(), ["x", "b", "r"], k=3)

    assert score.recall == 0.5
    assert score.reciprocal_rank == 0.5
    assert score.first_hit_rank == 2
    assert score.found == {"b"}
    assert score.missed == {"a"}


def test_score_case_skips_missing_evidence_cases():
    assert score_case(_case(relevant=[]), ["x"], k=5) is None


def test_score_case_refuses_results_beyond_k():
    with pytest.raises(ValueError, match="cut them first"):
        score_case(_case(), ["a", "b", "x"], k=2)


def test_summarize_averages_overall_and_per_class():
    scores = [
        score_case(_case("one", "lookup"), ["a", "b"], k=2),  # recall 1, RR 1
        score_case(_case("two", "lookup"), ["x", "a"], k=2),  # recall .5, RR .5
        score_case(_case("three", "trend"), ["x", "y"], k=2),  # recall 0, RR 0
        score_case(_case("four", "missing_evidence", relevant=[]), [], k=2),
    ]

    summary = summarize(scores, ["one", "two", "three", "four"])

    assert summary.overall.scored == 3
    assert summary.overall.recall == pytest.approx(0.5)
    assert summary.overall.mrr == pytest.approx(0.5)
    assert summary.by_query_class["lookup"].recall == pytest.approx(0.75)
    assert summary.by_query_class["lookup"].mrr == pytest.approx(0.75)
    assert summary.by_query_class["trend"].scored == 1
    assert summary.unscored_case_ids == ("four",)


def test_every_answerable_benchmark_v2_case_is_scorable():
    dataset = load_dataset(DEFAULT_FIXTURE_DATASET)
    corpus_labels = {passage["label"] for passage in dataset.corpus}

    for case in dataset.cases:
        required = required_labels(case)
        if case["query_class"] == "missing_evidence":
            assert not required
        else:
            assert required, case["id"]
            assert required <= corpus_labels, case["id"]
