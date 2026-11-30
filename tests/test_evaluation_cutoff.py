from signalforge.evaluation.cutoff import cut_at_k, resolve_k


def test_resolve_k_prefers_the_case_top_k_over_the_run_default():
    assert resolve_k({"top_k": 3}, 5) == 3
    assert resolve_k({}, 5) == 5
    assert resolve_k({"top_k": None}, 5) == 5


def test_cut_at_k_keeps_the_first_k_and_flags_overflow():
    kept, failures = cut_at_k(["r1", "r2", "r3", "r4", "r5", "r6"], 5)

    assert kept == ["r1", "r2", "r3", "r4", "r5"]
    assert failures == ["retrieval returned 6 results for k=5; only the first 5 were scored"]


def test_cut_at_k_does_not_flag_k_or_fewer_results():
    assert cut_at_k(["r1", "r2"], 5) == (["r1", "r2"], [])
    assert cut_at_k(["r1"] * 5, 5) == (["r1"] * 5, [])
    assert cut_at_k([], 5) == ([], [])
