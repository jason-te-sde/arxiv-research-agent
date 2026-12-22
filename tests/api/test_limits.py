from datetime import UTC, datetime

import pytest

from arxiv_agent.api.limits import (
    InMemoryLedger,
    SlidingWindow,
    client_ip,
    format_wait,
    next_utc_midnight,
    utc_day,
)


def test_hops_zero_uses_peer() -> None:
    assert client_ip("6.6.6.6", "10.0.0.1", 0) == "10.0.0.1"
    assert client_ip(None, None, 0) == "unknown"


def test_spoofed_forwarded_for_ignored() -> None:
    # The proxy appends the address it saw; anything before it came from the client.
    assert client_ip("6.6.6.6, 1.2.3.4", "10.0.0.1", 1) == "1.2.3.4"
    assert client_ip("6.6.6.6, 1.2.3.4, 35.1.1.1", "10.0.0.1", 2) == "1.2.3.4"


def test_short_forwarded_for_falls_back_to_first_entry() -> None:
    assert client_ip("1.2.3.4", "10.0.0.1", 2) == "1.2.3.4"
    assert client_ip(None, "10.0.0.1", 1) == "10.0.0.1"


def test_window_blocks_then_frees() -> None:
    now = [0.0]
    window = SlidingWindow(2, 60, clock=lambda: now[0])
    assert window.hit("a") is None
    assert window.hit("a") is None
    assert window.hit("a") == 60
    assert window.hit("b") is None  # keys are independent
    now[0] = 59.2
    assert window.hit("a") == 1
    now[0] = 60.0
    assert window.hit("a") is None


def test_window_forgets_idle_keys() -> None:
    now = [0.0]
    window = SlidingWindow(1, 10, clock=lambda: now[0])
    for key in ("a", "b", "c"):
        window.hit(key)
    now[0] = 11.0
    window.hit("d")
    assert len(window) == 1


def test_ledger_caps_questions_and_cost() -> None:
    ledger = InMemoryLedger()
    assert ledger.admit("2026-12-22", max_questions=2, max_usd=0)
    assert ledger.admit("2026-12-22", max_questions=2, max_usd=0)
    assert not ledger.admit("2026-12-22", max_questions=2, max_usd=0)
    assert ledger.admit("2026-12-23", max_questions=2, max_usd=0)  # a new day
    ledger.add_cost("2026-12-24", 0.6)
    assert ledger.admit("2026-12-24", max_questions=0, max_usd=1.0)
    ledger.add_cost("2026-12-24", 0.5)
    assert not ledger.admit("2026-12-24", max_questions=0, max_usd=1.0)


def test_days_are_utc() -> None:
    now = datetime(2026, 12, 22, 23, 59, 30, tzinfo=UTC)
    assert utc_day(now) == "2026-12-22"
    assert next_utc_midnight(now) == datetime(2026, 12, 23, tzinfo=UTC)


def test_peek_does_not_count() -> None:
    window = SlidingWindow(1, 60, clock=lambda: 0.0)
    assert window.peek("a") is None
    assert window.peek("a") is None
    window.add("a")
    assert window.peek("a") == 60


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (1, "1 second"),
        (42, "42 seconds"),
        (60, "1 minute"),
        (125, "3 minutes"),
        (85123, "23 h 39 min"),
        (7200, "2 h"),
    ],
)
def test_format_wait(seconds: int, text: str) -> None:
    assert format_wait(seconds) == text
