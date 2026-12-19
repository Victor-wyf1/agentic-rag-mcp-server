import pytest

from src.observability.dashboard.pages.query_traces import (
    _first_token_latency_ms,
    _latency_percentile,
    _trace_elapsed_ms,
)


def test_trace_elapsed_reads_serialized_total_elapsed_ms():
    assert _trace_elapsed_ms({"total_elapsed_ms": 42.5}) == 42.5


def test_latency_percentile_interpolates_values():
    traces = [{"total_elapsed_ms": value} for value in (10, 20, 30, 40)]

    assert _latency_percentile(traces, 95) == 38.5
    assert _latency_percentile(traces, 99) == pytest.approx(39.7)


def test_latency_percentile_ignores_missing_or_invalid_values():
    traces = [
        {"elapsed_ms": 20},
        {"total_elapsed_ms": "not-a-number"},
        {},
    ]

    assert _latency_percentile(traces, 95) == 20
    assert _latency_percentile(traces[1:], 95) is None


def test_latency_percentile_rejects_invalid_percentile():
    with pytest.raises(ValueError):
        _latency_percentile([], 101)


def test_first_token_latency_is_read_from_trace_metadata():
    assert _first_token_latency_ms({"metadata": {"first_token_latency_ms": 125}}) == 125
    assert _first_token_latency_ms({"metadata": {}}) is None