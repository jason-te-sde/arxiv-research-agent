"""What the request records say about real use: people, questions, latency, cost.

Only recorded facts are reported. A user is a distinct client pseudonym, so two
people behind one address count once and one person on two networks counts twice.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

from arxiv_agent.api.request_log import RequestRecord

ADMITTED = ("answered", "fallback", "error", "stopped")
COMPLETED = ("answered", "fallback")


def _percentile(values: Sequence[int], q: float) -> int | None:
    """Nearest rank: the ceil(q * n)-th smallest value."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q * len(ordered))) - 1]


def _spread(values: Sequence[int]) -> dict[str, int | None]:
    return {"p50": _percentile(values, 0.50), "p95": _percentile(values, 0.95)}


def summarize(records: Sequence[RequestRecord]) -> dict[str, Any]:
    admitted = [r for r in records if r.outcome in ADMITTED]
    completed = [r for r in admitted if r.outcome in COMPLETED]
    costs = [r.cost_usd for r in admitted]
    return {
        "since": min((r.ts for r in records), default=None),
        "until": max((r.ts for r in records), default=None),
        "users": len({r.client for r in admitted}),
        "questions": len(admitted),
        "outcomes": dict(Counter(r.outcome for r in records)),
        "latency_ms": _spread([r.total_ms for r in completed]),
        "first_event_ms": _spread([r.first_event_ms for r in admitted if r.first_event_ms]),
        "model_calls": sum(r.model_calls for r in admitted),
        "input_tokens": sum(r.input_tokens for r in admitted),
        "output_tokens": sum(r.output_tokens for r in admitted),
        "cost_usd": None if any(c is None for c in costs) else sum(c or 0.0 for c in costs),
    }


def _seconds(ms: int | None) -> str:
    return "n/a" if ms is None else f"{ms / 1000:.1f} s"


def format_summary(s: dict[str, Any]) -> str:
    if not s["questions"] and not s["outcomes"]:
        return "no questions recorded\n"
    outcomes = s["outcomes"]
    asked = ", ".join(f"{o} {outcomes[o]}" for o in ADMITTED if outcomes.get(o))
    refused = ", ".join(f"{o} {outcomes.get(o, 0)}" for o in ("rate_limited", "daily_limit"))
    lat, first = s["latency_ms"], s["first_event_ms"]
    cost = "unknown (no model price set)" if s["cost_usd"] is None else f"${s['cost_usd']:.4f}"
    lines = [
        f"period       {s['since']} .. {s['until']}",
        f"users        {s['users']}",
        f"questions    {s['questions']}" + (f" ({asked})" if asked else ""),
        f"refused      {refused}",
        f"latency      p50 {_seconds(lat['p50'])}, p95 {_seconds(lat['p95'])} (completed)",
        f"first event  p50 {_seconds(first['p50'])}, p95 {_seconds(first['p95'])}",
        f"model calls  {s['model_calls']}",
        f"tokens       input {s['input_tokens']}, output {s['output_tokens']}",
        f"cost         {cost}",
    ]
    return "\n".join(lines) + "\n"
