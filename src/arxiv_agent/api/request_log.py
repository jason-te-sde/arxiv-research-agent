"""One record per question asked of the public service, with nothing that identifies
the person or the question: the client address is kept only as a keyed hash."""

from __future__ import annotations

import hashlib
import hmac
import json
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

OUTCOMES = ("answered", "fallback", "error", "stopped", "rate_limited", "daily_limit")


@dataclass(frozen=True)
class RequestRecord:
    ts: str  # ISO 8601 UTC, when the request arrived
    client: str  # hash_client(ip)
    outcome: str
    first_event_ms: int | None  # until the first streamed event; None if none came
    total_ms: int
    model: str
    model_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # None when the deployment states no model price

    def __post_init__(self) -> None:
        if self.outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {self.outcome!r}; expected one of {OUTCOMES}")

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, line: str) -> RequestRecord:
        row = json.loads(line)
        row.pop("type", None)
        return cls(**row)


def hash_client(ip: str, key: bytes) -> str:
    """A stable pseudonym for an address. Keyed, so the 2^32 IPv4 space cannot be
    hashed in advance to reverse it."""
    return hmac.new(key, ip.encode(), hashlib.sha256).hexdigest()[:16]


class RequestSink(Protocol):
    def write(self, record: RequestRecord) -> None: ...


class NullSink:
    def write(self, record: RequestRecord) -> None:
        pass


class JsonlSink:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def write(self, record: RequestRecord) -> None:
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a") as f:
                f.write(record.to_json() + "\n")


class StdoutSink:
    """One JSON line per record, marked so a log query can select them."""

    def write(self, record: RequestRecord) -> None:
        line = json.dumps({"type": "request", **asdict(record)})
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def load_records(path: Path) -> list[RequestRecord]:
    return [RequestRecord.from_json(line) for line in path.read_text().splitlines() if line]
