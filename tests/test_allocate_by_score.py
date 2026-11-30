import logging

from signalforge.vector_store import SearchResult, _allocate_by_score


def chunk(chunk_id: str, score: float, source: str = "sec_filing") -> SearchResult:
    return SearchResult(score=score, payload={"chunk_id": chunk_id, "chunk_source": source})


def ids(results: list[SearchResult]) -> list[str]:
    return [result.payload["chunk_id"] for result in results]


def group(prefix: str, *scores: float) -> list[SearchResult]:
    return [chunk(f"{prefix}{index}", score) for index, score in enumerate(scores, start=1)]


def counts(results: list[SearchResult], prefixes: str) -> dict[str, int]:
    return {prefix: sum(i.startswith(prefix) for i in ids(results)) for prefix in prefixes}


def test_splits_k_evenly_and_gives_leftover_slot_to_higher_next_score():
    nvda = group("n", 0.92, 0.90, 0.81, 0.70)
    amd = group("a", 0.88, 0.85, 0.74)

    results = _allocate_by_score([nvda, amd], 5)

    assert sorted(ids(results)) == ["a1", "a2", "n1", "n2", "n3"]


def test_leftover_slot_follows_score_not_group_order():
    nvda = group("n", 0.92, 0.90, 0.60)
    amd = group("a", 0.88, 0.85, 0.84)

    results = _allocate_by_score([nvda, amd], 5)

    assert counts(results, "na") == {"n": 2, "a": 3}


def test_each_group_gets_at_most_one_leftover_slot():
    strong = group("x", 0.99, 0.98, 0.97, 0.96, 0.95)
    middle = group("y", 0.80, 0.79, 0.78, 0.77, 0.76)
    weak = group("z", 0.50, 0.49, 0.48, 0.47, 0.46)

    results = _allocate_by_score([strong, middle, weak], 5)

    assert counts(results, "xyz") == {"x": 2, "y": 2, "z": 1}


def test_other_groups_back_fill_when_a_group_runs_out():
    short = group("s", 0.50)
    long = group("n", 0.92, 0.90, 0.81, 0.70)

    results = _allocate_by_score([short, long], 5)

    assert sorted(ids(results)) == ["n1", "n2", "n3", "n4", "s1"]


def test_returns_everything_when_fewer_than_k_results_exist():
    results = _allocate_by_score([group("a", 0.9), group("b", 0.8)], 5)

    assert ids(results) == ["a1", "b1"]


def test_k_smaller_than_groups_takes_top_scores():
    groups = [group("x", 0.9), group("y", 0.8), group("z", 0.7)]

    results = _allocate_by_score(groups, 2)

    assert ids(results) == ["x1", "y1"]


def test_empty_input_and_non_positive_k_return_nothing():
    assert _allocate_by_score([], 5) == []
    assert _allocate_by_score([[], []], 5) == []
    assert _allocate_by_score([group("a", 0.9)], 0) == []


def test_results_are_sorted_by_score():
    results = _allocate_by_score([group("n", 0.92, 0.70), group("a", 0.88, 0.85)], 4)

    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)


def test_same_chunk_in_two_groups_is_taken_once():
    shared = chunk("shared", 0.95)
    first = [shared, chunk("b", 0.50)]
    second = [shared, chunk("c", 0.40)]

    results = _allocate_by_score([first, second], 3)

    assert ids(results) == ["shared", "b", "c"]


def test_extras_get_no_slot_when_groups_fill_every_round():
    years = [group(f"y{year}-", 0.50) for year in range(5)]
    document = chunk("d1", 0.99, source="document")

    results = _allocate_by_score(years, 5, extras=[document])

    assert len(results) == 5
    assert "d1" not in ids(results)


def test_extras_compete_with_next_candidates_for_leftover_slots():
    year_2025 = group("p", 0.90, 0.80, 0.60)
    year_2024 = group("q", 0.85, 0.75, 0.50)

    winning = _allocate_by_score([year_2025, year_2024], 5, extras=[chunk("d1", 0.70, "document")])
    losing = _allocate_by_score([year_2025, year_2024], 5, extras=[chunk("d1", 0.55, "document")])

    assert "d1" in ids(winning) and "p3" not in ids(winning)
    assert "p3" in ids(losing) and "d1" not in ids(losing)


def test_extras_fill_slots_the_groups_cannot():
    documents = [chunk("d1", 0.40, "document"), chunk("d2", 0.30, "document")]

    results = _allocate_by_score([group("p", 0.90)], 3, extras=documents)

    assert ids(results) == ["p1", "d1", "d2"]


def test_warns_with_labels_for_groups_left_out(caplog):
    groups = [group("x", 0.9), group("y", 0.8), group("z", 0.7)]

    with caplog.at_level(logging.WARNING, logger="signalforge.vector_store"):
        _allocate_by_score(groups, 2, labels=["NVDA", "AMD", "INTC"])

    assert "got no results: INTC" in caplog.text


def test_warning_skips_groups_with_no_results(caplog):
    groups = [group("x", 0.9), group("y", 0.8), []]

    with caplog.at_level(logging.WARNING, logger="signalforge.vector_store"):
        _allocate_by_score(groups, 2, labels=["NVDA", "AMD", "INTC"])

    assert caplog.text == ""
