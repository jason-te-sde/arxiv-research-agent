"""The HTTP service: ingestion endpoints and a streaming query endpoint.

``POST /query`` answers over Server-Sent Events: ``step`` for each tool call
starting and finishing, ``token`` for model text, then one ``final`` (answer,
verified citations, whether the run fell back) or one ``error``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing
from datetime import datetime
from typing import Annotated, Any

import anyio
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator
from sse_starlette import EventSourceResponse

from arxiv_agent import __version__
from arxiv_agent.agent.events import Final, Token
from arxiv_agent.api.limits import client_ip, format_wait, next_utc_midnight, utc_day
from arxiv_agent.api.policy import DemoPolicy
from arxiv_agent.api.request_log import RequestRecord, hash_client
from arxiv_agent.ingest.arxiv_client import normalize_arxiv_id
from arxiv_agent.ingest.pipeline import IngestResult, local_meta
from arxiv_agent.runtime import Runtime
from arxiv_agent.usage import UsageCounter, cost_usd, count_usage

log = logging.getLogger(__name__)

_MAX_UPLOAD_BYTES = 50 * 1024 * 1024
_KEEPALIVE_SECONDS = 15


class QueryRequest(BaseModel):
    question: str = Field(max_length=4000)
    # It is echoed in a response header, which must stay ASCII.
    session_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,128}$")

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question is empty")
        return value.strip()


class IngestRequest(BaseModel):
    arxiv_ids: list[str] = Field(min_length=1, max_length=20)

    @field_validator("arxiv_ids")
    @classmethod
    def _valid_ids(cls, values: list[str]) -> list[str]:
        return [normalize_arxiv_id(v) for v in values]


def _result(r: IngestResult) -> dict[str, Any]:
    return {
        "arxiv_id": r.arxiv_id,
        "title": r.title,
        "chunks": r.chunks,
        "error": r.error,
        "skipped": r.skipped,
    }


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


class _Visit:
    """One question's measurements, written as a RequestRecord when it ends."""

    def __init__(self, policy: DemoPolicy, model: str, ip: str) -> None:
        self.policy = policy
        self.model = model
        self.client = hash_client(ip, policy.hash_key)
        self.arrived = policy.now()
        self.started = time.perf_counter()
        self.first_event_ms: int | None = None

    def mark_event(self) -> None:
        if self.first_event_ms is None:
            self.first_event_ms = self._elapsed_ms()

    def _elapsed_ms(self) -> int:
        return round((time.perf_counter() - self.started) * 1000)

    def record(self, outcome: str, usage: UsageCounter | None = None) -> RequestRecord:
        totals = usage.totals if usage else {"input_tokens": 0, "output_tokens": 0}
        return RequestRecord(
            ts=_iso(self.arrived),
            client=self.client,
            outcome=outcome,
            first_event_ms=self.first_event_ms,
            total_ms=self._elapsed_ms(),
            model=self.model,
            model_calls=usage.calls if usage else 0,
            input_tokens=totals["input_tokens"],
            output_tokens=totals["output_tokens"],
            cost_usd=cost_usd(totals, self.policy.price) if usage else 0.0,
        )


def _refusal(visit: _Visit) -> JSONResponse | None:
    """A 429 when this client or the whole demo is over its limit, else None (and the
    question is counted against the daily quota)."""
    policy = visit.policy
    key = visit.client
    windows = [w for w in (policy.per_minute, policy.per_day) if w is not None]
    # Peek first and count only an admitted question: a refused attempt must not
    # use up the client's allowance.
    for window in windows:
        wait = window.peek(key)
        if wait is not None:
            policy.sink.write(visit.record("rate_limited"))
            message = f"Too many questions from your network. Try again in {format_wait(wait)}."
            return JSONResponse(
                {"error": "rate_limited", "message": message, "retry_after": wait},
                status_code=429,
                headers={"Retry-After": str(wait)},
            )
    day = utc_day(visit.arrived)
    if not policy.ledger.admit(day, policy.max_questions, policy.max_usd):
        policy.sink.write(visit.record("daily_limit"))
        resets = next_utc_midnight(visit.arrived)
        wait = max(1, int((resets - visit.arrived).total_seconds()))
        return JSONResponse(
            {
                "error": "daily_limit",
                "message": (
                    "The demo has answered its daily quota of questions. It resets at 00:00 UTC."
                ),
                "resets_at": _iso(resets),
            },
            status_code=429,
            headers={"Retry-After": str(wait)},
        )
    for window in windows:
        window.add(key)
    return None


def create_app(runtime: Runtime, policy: DemoPolicy | None = None) -> FastAPI:
    app = FastAPI(title="arxiv-research-agent", version=__version__)
    if policy and policy.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(policy.cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["content-type"],
            expose_headers=["X-Session-Id", "Retry-After"],
            max_age=3600,
        )

    @app.get("/healthz")
    def health() -> dict[str, Any]:
        return {"status": "ok", "papers": len(runtime.store.papers()), "model": runtime.model}

    @app.get("/papers")
    def papers() -> list[dict[str, Any]]:
        return [
            {"arxiv_id": p.arxiv_id, "title": p.title, "chunks": p.chunks}
            for p in runtime.store.papers()
        ]

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard() -> str:
        from arxiv_agent.eval.dashboard import render_dashboard

        runs = sorted(p for p in runtime.runs_dir.glob("*") if p.is_dir())
        return render_dashboard(runs)

    @app.post("/ingest")
    def ingest(request: IngestRequest) -> dict[str, Any]:
        if runtime.ingestor is None:
            raise HTTPException(503, "ingestion is disabled")
        results = runtime.ingestor.ingest_arxiv(request.arxiv_ids)
        return {"results": [_result(r) for r in results]}

    @app.post("/ingest/pdf")
    async def ingest_pdf(file: UploadFile, title: Annotated[str, Form()]) -> dict[str, Any]:
        if runtime.ingestor is None:
            raise HTTPException(503, "ingestion is disabled")
        if not title.strip():
            raise HTTPException(422, "title is empty")
        data = await file.read(_MAX_UPLOAD_BYTES + 1)
        if len(data) > _MAX_UPLOAD_BYTES:
            raise HTTPException(413, "PDF is larger than 50 MB")
        if not data.startswith(b"%PDF"):
            raise HTTPException(400, "upload is not a PDF")
        meta = local_meta(data, title)
        runtime.pdf_dir.mkdir(parents=True, exist_ok=True)
        path = runtime.pdf_dir / f"{meta.arxiv_id}.pdf"
        path.write_bytes(data)
        result = await run_in_threadpool(runtime.ingestor.ingest_pdf, path, meta)
        if result.error:
            raise HTTPException(422, result.error)
        return _result(result)

    @app.post("/query", response_model=None)
    async def query(request: QueryRequest, http: Request) -> EventSourceResponse | JSONResponse:
        visit: _Visit | None = None
        if policy is not None:
            peer = http.client.host if http.client else None
            # Repeated header lines combine into one list (RFC 9110); a proxy may add
            # its own line rather than append to the client's.
            forwarded = ", ".join(http.headers.getlist("x-forwarded-for")) or None
            ip = client_ip(forwarded, peer, policy.proxy_hops)
            visit = _Visit(policy, runtime.model, ip)
            refusal = await run_in_threadpool(_refusal, visit)
            if refusal is not None:
                return refusal
        session_id = request.session_id or uuid.uuid4().hex
        memory = runtime.sessions.get(session_id)

        async def events() -> AsyncIterator[dict[str, str]]:
            outcome = "error"
            with count_usage() as usage:
                try:
                    # Closed on the way out, so a disconnect ends the run at once.
                    async with aclosing(runtime.agent.run(request.question, memory)) as run:
                        async for event in run:
                            if visit:
                                visit.mark_event()
                            data = event.to_dict()
                            if isinstance(event, Final):
                                data["session_id"] = session_id
                                name = "final"
                                outcome = "fallback" if event.fallback else "answered"
                            else:
                                name = "token" if isinstance(event, Token) else "step"
                            yield {"event": name, "data": json.dumps(data)}
                except (asyncio.CancelledError, GeneratorExit):
                    outcome = "stopped"  # the client went away
                    raise
                except Exception:
                    # The run broke outside the agent's own fallbacks; details stay in the log.
                    log.exception("query failed")
                    message = {"message": "The agent failed unexpectedly; see the server log."}
                    yield {"event": "error", "data": json.dumps(message)}
                finally:
                    if visit:
                        record = visit.record(outcome, usage)
                        # Shielded: a disconnect cancels this task, and the record and
                        # the spend must still land.
                        with anyio.CancelScope(shield=True):
                            await run_in_threadpool(_settle, visit.policy, record, visit.arrived)

        return EventSourceResponse(
            events(), headers={"X-Session-Id": session_id}, ping=_KEEPALIVE_SECONDS
        )

    return app


def _settle(policy: DemoPolicy, record: RequestRecord, arrived: datetime) -> None:
    if record.cost_usd:
        policy.ledger.add_cost(utc_day(arrived), record.cost_usd)
    policy.sink.write(record)
