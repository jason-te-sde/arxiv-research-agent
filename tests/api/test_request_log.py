import json
from pathlib import Path

import pytest

from arxiv_agent.api.request_log import (
    JsonlSink,
    RequestRecord,
    StdoutSink,
    hash_client,
    load_records,
)


def record(**overrides: object) -> RequestRecord:
    fields: dict[str, object] = {
        "ts": "2026-12-22T10:00:00Z",
        "client": "0123456789abcdef",
        "outcome": "answered",
        "first_event_ms": 900,
        "total_ms": 5200,
        "model": "m",
        "model_calls": 2,
        "input_tokens": 9000,
        "output_tokens": 400,
        "cost_usd": 0.0,
    }
    fields.update(overrides)
    return RequestRecord(**fields)  # type: ignore[arg-type]


def test_record_roundtrip() -> None:
    r = record(cost_usd=None, first_event_ms=None)
    assert RequestRecord.from_json(r.to_json()) == r


def test_unknown_outcome_rejected() -> None:
    with pytest.raises(ValueError, match="outcome"):
        record(outcome="maybe")


def test_hash_is_keyed_and_stable() -> None:
    a = hash_client("203.0.113.7", b"key-one")
    assert a == hash_client("203.0.113.7", b"key-one")
    assert a != hash_client("203.0.113.7", b"key-two")
    assert a != hash_client("203.0.113.8", b"key-one")
    assert len(a) == 16
    assert "203" not in a


def test_jsonl_sink_appends(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "requests.jsonl"
    sink = JsonlSink(path)
    sink.write(record())
    sink.write(record(outcome="rate_limited"))
    assert [r.outcome for r in load_records(path)] == ["answered", "rate_limited"]


def test_stdout_sink_marks_lines(capsys: pytest.CaptureFixture[str]) -> None:
    StdoutSink().write(record())
    line = json.loads(capsys.readouterr().out)
    assert line["type"] == "request"
    assert line["outcome"] == "answered"
