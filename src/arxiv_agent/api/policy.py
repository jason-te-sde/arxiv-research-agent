"""What a public deployment adds to the service: CORS, limits, and request records."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from arxiv_agent.api.limits import DailyLedger, InMemoryLedger, SlidingWindow
from arxiv_agent.api.request_log import JsonlSink, NullSink, RequestSink, StdoutSink
from arxiv_agent.config import Settings

IP_HASH_KEY_VAR = "ARXIV_AGENT_IP_HASH_KEY"


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass
class DemoPolicy:
    cors_origins: tuple[str, ...]
    proxy_hops: int
    per_minute: SlidingWindow | None
    per_day: SlidingWindow | None
    ledger: DailyLedger
    max_questions: int  # per UTC day, every client together; 0 = no cap
    max_usd: float  # likewise, in model spend
    sink: RequestSink
    hash_key: bytes
    price: tuple[float, float] | None
    now: Callable[[], datetime] = field(default=_utc_now)


def policy_from_settings(
    settings: Settings, env: Mapping[str, str], ledger: DailyLedger | None = None
) -> DemoPolicy | None:
    """The policy the settings ask for, or None when they ask for none of it."""
    wanted = (
        settings.cors_origins
        or settings.rate_per_minute
        or settings.rate_per_day
        or settings.daily_questions
        or settings.daily_usd
        or settings.usage_log
    )
    if not wanted:
        return None
    sink: RequestSink = NullSink()
    key = env.get(IP_HASH_KEY_VAR, "")
    if settings.usage_log:
        if len(key) < 16:
            raise ValueError(
                f"ARXIV_AGENT_USAGE_LOG needs {IP_HASH_KEY_VAR}, a secret of 16 or more "
                "characters, to pseudonymize client addresses"
            )
        sink = StdoutSink() if settings.usage_log == "-" else JsonlSink(Path(settings.usage_log))
    return DemoPolicy(
        cors_origins=settings.cors_origins,
        proxy_hops=settings.proxy_hops,
        per_minute=SlidingWindow(settings.rate_per_minute, 60)
        if settings.rate_per_minute
        else None,
        per_day=SlidingWindow(settings.rate_per_day, 86400) if settings.rate_per_day else None,
        ledger=ledger or InMemoryLedger(),
        max_questions=settings.daily_questions,
        max_usd=settings.daily_usd,
        sink=sink,
        hash_key=key.encode(),
        price=settings.model_price,
    )
