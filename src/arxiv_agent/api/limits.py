"""Guards for a public deployment: who is asking, how often, and the daily quota."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Protocol


def client_ip(forwarded_for: str | None, peer: str | None, proxy_hops: int) -> str:
    """The client's address as the outermost of ``proxy_hops`` trusted proxies saw it.

    Each proxy appends the address it received the request from, so entries left of
    the trusted ones were written by the client and are ignored. With no trusted
    proxy the socket peer is the client.
    """
    if proxy_hops > 0 and forwarded_for:
        entries = [e.strip() for e in forwarded_for.split(",") if e.strip()]
        if entries:
            return entries[-proxy_hops] if len(entries) >= proxy_hops else entries[0]
    return peer or "unknown"


class SlidingWindow:
    """At most ``limit`` hits per key in any ``window_s`` seconds, in process memory."""

    def __init__(
        self, limit: int, window_s: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._limit = limit
        self._window = window_s
        self._clock = clock
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def peek(self, key: str) -> int | None:
        """None if a hit is allowed now, else the seconds until one is. Counts nothing."""
        now = self._clock()
        with self._lock:
            self._forget_before(now - self._window)
            hits = self._hits.get(key)
            if hits is not None and len(hits) >= self._limit:
                return max(1, math.ceil(hits[0] + self._window - now))
            return None

    def add(self, key: str) -> None:
        with self._lock:
            self._hits.setdefault(key, deque()).append(self._clock())

    def hit(self, key: str) -> int | None:
        """Count a hit and return None, or return the seconds until one is allowed."""
        wait = self.peek(key)
        if wait is None:
            self.add(key)
        return wait

    def _forget_before(self, cutoff: float) -> None:
        for key in list(self._hits):
            hits = self._hits[key]
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if not hits:
                del self._hits[key]

    def __len__(self) -> int:
        return len(self._hits)


class DailyLedger(Protocol):
    """Questions admitted and money spent per UTC day, shared by every instance."""

    def admit(self, day: str, max_questions: int, max_usd: float) -> bool:
        """Count one question for ``day`` unless a cap is reached (0 means no cap)."""
        ...

    def add_cost(self, day: str, usd: float) -> None: ...


class InMemoryLedger:
    """A ledger for one process: tests and single-instance local runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._days: dict[str, tuple[int, float]] = {}

    def admit(self, day: str, max_questions: int, max_usd: float) -> bool:
        with self._lock:
            questions, usd = self._days.get(day, (0, 0.0))
            if (max_questions and questions >= max_questions) or (max_usd and usd >= max_usd):
                return False
            self._days[day] = (questions + 1, usd)
            return True

    def add_cost(self, day: str, usd: float) -> None:
        with self._lock:
            questions, spent = self._days.get(day, (0, 0.0))
            self._days[day] = (questions, spent + usd)


def utc_day(now: datetime) -> str:
    return now.astimezone(UTC).date().isoformat()


def next_utc_midnight(now: datetime) -> datetime:
    today = now.astimezone(UTC).date()
    return datetime(today.year, today.month, today.day, tzinfo=UTC) + timedelta(days=1)


def format_wait(seconds: int) -> str:
    """A wait as people say it: "42 seconds", "3 minutes", "23 h 39 min"."""
    if seconds < 60:
        return f"{seconds} second{'s' if seconds != 1 else ''}"
    minutes = math.ceil(seconds / 60)
    if minutes < 60:
        return f"{minutes} minute{'s' if minutes != 1 else ''}"
    hours, rest = divmod(minutes, 60)
    return f"{hours} h {rest} min" if rest else f"{hours} h"
