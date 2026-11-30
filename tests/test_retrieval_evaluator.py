from types import SimpleNamespace

import signalforge.cli.evaluate_retrieval as evaluate_retrieval


def test_unavailable_specific_year_case_passes_without_retrieval(monkeypatch, capsys):
    case = {
        "id": "unavailable_year",
        "question": "Show me Microsoft's risk factors from 2026.",
        "context": {
            "filing_years_by_ticker": {
                "MSFT": [2025, 2024, 2023, 2022, 2021],
            }
        },
        "expected": {
            "tickers": ["MSFT"],
            "sections": ["1A"],
            "time_scope": "specific_years",
            "filing_years": [],
            "intent": "summary",
        },
    }

    def no_ready_accessions(*args, **kwargs):
        return []

    monkeypatch.setattr(evaluate_retrieval, "get_ready_accession_numbers", no_ready_accessions)

    failures, result_count = evaluate_retrieval.evaluate_case(
        case,
        connection=SimpleNamespace(),
        client=SimpleNamespace(),
        model="test-model",
        collection="test_chunks",
        limit=5,
        preview_chars=100,
        show_full_text=False,
    )

    assert failures == []
    assert result_count == 0
    assert "No retrieval expected" in capsys.readouterr().out


def _comparison_case(**expected_overrides) -> dict:
    expected = {
        "tickers": ["NVDA", "AMD"],
        "sections": ["1A"],
        "time_scope": "latest",
        "intent": "comparison",
        **expected_overrides,
    }
    return {
        "id": "compare_nvda_amd",
        "question": "Compare NVIDIA and AMD risk factors.",
        "context": {"filing_years_by_ticker": {"NVDA": [2026], "AMD": [2026]}},
        "expected": expected,
    }


def _result(ticker: str, index: int, score: float):
    from signalforge.vector_store import SearchResult

    return SearchResult(
        score=score,
        payload={
            "chunk_source": "sec_filing",
            "ticker": ticker,
            "section_id": "1A",
            "filing_date": "2026-02-01",
            "accession_number": f"{ticker.lower()}-2026",
            "chunk_index": index,
            "text": f"{ticker} risk {index}.",
        },
    )


def _run(monkeypatch, case, results, limit=5):
    calls = {}

    def fake_retrieve_chunks(client, **kwargs):
        calls["limit"] = kwargs["limit"]
        return results

    monkeypatch.setattr(
        evaluate_retrieval,
        "get_ready_accession_numbers",
        lambda *args, ticker=None, **kwargs: [f"{ticker.lower()}-2026"],
    )
    monkeypatch.setattr(evaluate_retrieval, "retrieve_chunks", fake_retrieve_chunks)
    failures, result_count = evaluate_retrieval.evaluate_case(
        case,
        connection=SimpleNamespace(),
        client=SimpleNamespace(),
        model="test-model",
        collection="test_chunks",
        limit=limit,
        preview_chars=100,
        show_full_text=False,
    )
    return failures, result_count, calls


def test_case_top_k_is_what_retrieval_is_asked_for(monkeypatch):
    results = [_result("NVDA", 0, 0.9), _result("AMD", 0, 0.8)]

    _, _, calls = _run(monkeypatch, _comparison_case(top_k=3), results, limit=5)

    assert calls["limit"] == 3


def test_results_beyond_k_are_cut_and_flagged(monkeypatch):
    results = [_result("NVDA", i, 0.9 - i * 0.01) for i in range(3)] + [
        _result("AMD", i, 0.8 - i * 0.01) for i in range(3)
    ]

    failures, result_count, _ = _run(monkeypatch, _comparison_case(), results, limit=5)

    assert result_count == 5
    assert failures == ["retrieval returned 6 results for k=5; only the first 5 were scored"]


def test_ticker_only_found_beyond_k_is_reported_missing(monkeypatch):
    results = [_result("NVDA", i, 0.9 - i * 0.01) for i in range(5)] + [_result("AMD", 0, 0.5)]

    failures, _, _ = _run(monkeypatch, _comparison_case(), results, limit=5)

    assert "missing comparison ticker chunks: ['AMD']" in failures
