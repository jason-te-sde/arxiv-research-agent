import json

import pytest

from arxiv_agent.api.request_log import RequestRecord
from arxiv_agent.usage_stats import format_summary, summarize


def rec(total_ms: int, outcome: str = "answered", client: str = "a", **kw: object) -> RequestRecord:
    fields: dict[str, object] = {
        "ts": "2026-12-22T10:00:00Z",
        "client": client,
        "outcome": outcome,
        "first_event_ms": total_ms // 10,
        "total_ms": total_ms,
        "model": "m",
        "model_calls": 2,
        "input_tokens": 100,
        "output_tokens": 10,
        "cost_usd": 0.001,
    }
    fields.update(kw)
    return RequestRecord(**fields)  # type: ignore[arg-type]


def test_summarize_percentiles() -> None:
    records = [rec(ms, client="a" if ms <= 500 else "b") for ms in range(100, 1001, 100)]
    records.append(rec(5, outcome="rate_limited", client="c", input_tokens=0, output_tokens=0))
    s = summarize(records)
    assert s["users"] == 2
    assert s["questions"] == 10
    assert s["outcomes"] == {"answered": 10, "rate_limited": 1}
    assert s["latency_ms"] == {"p50": 500, "p95": 1000}
    assert s["first_event_ms"] == {"p50": 50, "p95": 100}
    assert s["input_tokens"] == 1000
    assert s["cost_usd"] == pytest.approx(0.01)


def test_unpriced_records_make_cost_unknown() -> None:
    s = summarize([rec(100), rec(200, cost_usd=None)])
    assert s["cost_usd"] is None


def test_errors_count_as_questions_but_not_latency() -> None:
    s = summarize([rec(100), rec(9000, outcome="error"), rec(50, outcome="stopped")])
    assert s["questions"] == 3
    assert s["latency_ms"] == {"p50": 100, "p95": 100}


def test_empty_log() -> None:
    s = summarize([])
    assert s["questions"] == 0
    assert s["latency_ms"] == {"p50": None, "p95": None}
    assert "no questions" in format_summary(s)


def test_format_summary_is_plain_text() -> None:
    text = format_summary(summarize([rec(1200), rec(800, outcome="fallback", client="b")]))
    assert "users        2" in text
    assert "questions    2 (answered 1, fallback 1)" in text
    json.dumps(summarize([rec(1)]))  # the --json output must serialize
