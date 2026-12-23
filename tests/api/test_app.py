import asyncio
import contextlib
import json
import socket
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from langchain_core.tools import StructuredTool

from arxiv_agent.agent.events import AgentEvent, Token
from arxiv_agent.agent.graph import ResearchAgent
from arxiv_agent.agent.memory import ConversationMemory, SessionStore
from arxiv_agent.agent.tools import ToolContext, build_tools
from arxiv_agent.api.app import create_app
from arxiv_agent.api.limits import InMemoryLedger, SlidingWindow
from arxiv_agent.api.policy import DemoPolicy
from arxiv_agent.api.request_log import RequestRecord, hash_client
from arxiv_agent.ingest.arxiv_client import ArxivClient
from arxiv_agent.ingest.pipeline import Ingestor
from arxiv_agent.retrieval.retriever import DenseRetriever
from arxiv_agent.retrieval.store import PaperStore
from arxiv_agent.runtime import Runtime
from tests.agent.scripted import ScriptedChatModel, call, say
from tests.fakes import HashingEmbeddings, chunk
from tests.pdfgen import make_pdf

REACT = "2210.03629v3"
FEED = (Path(__file__).parent.parent / "fixtures" / "arxiv_query.xml").read_bytes()


def parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in body.replace("\r\n", "\n").split("\n\n"):
        name, data = "message", []
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].strip())
        if data:
            events.append((name, json.loads("\n".join(data))))
    return events


def make_runtime(tmp_path: Path, script: list[Any]) -> tuple[Runtime, ScriptedChatModel]:
    store = PaperStore(tmp_path / "chroma", HashingEmbeddings(), "api")
    store.replace_paper([chunk(REACT, 0, "react reasoning and acting", title="ReAct")])
    model = ScriptedChatModel(script=script)
    retriever = DenseRetriever(store, k=2)

    def handler(request: httpx.Request) -> httpx.Response:
        if "export.arxiv.org" in str(request.url):
            return httpx.Response(200, content=FEED)
        return httpx.Response(200, content=make_pdf([["Toolformer teaches itself tools."]]))

    client = ArxivClient(httpx.Client(transport=httpx.MockTransport(handler)), min_interval=0)
    ingestor = Ingestor(store, lambda t: len(t.split()), 40, 5, client, tmp_path / "pdfs")
    agent = ResearchAgent(
        model=model,
        tool_factory=build_tools,
        ctx_factory=lambda: ToolContext(retriever, store, model, ingestor, client),
        retriever=retriever,
    )
    runtime = Runtime(
        store=store,
        agent=agent,
        ingestor=ingestor,
        sessions=SessionStore(lambda: ConversationMemory(10, None)),
        pdf_dir=tmp_path / "pdfs",
        runs_dir=tmp_path / "runs",
    )
    return runtime, model


def test_health_reports_the_paper_count(tmp_path: Path) -> None:
    runtime, _ = make_runtime(tmp_path, [])
    response = TestClient(create_app(runtime)).get("/healthz")
    assert response.json() == {"status": "ok", "papers": 1, "model": ""}


def test_papers_lists_what_is_stored(tmp_path: Path) -> None:
    runtime, _ = make_runtime(tmp_path, [])
    papers = TestClient(create_app(runtime)).get("/papers").json()
    assert papers == [{"arxiv_id": REACT, "title": "ReAct", "chunks": 1}]


def test_query_streams_steps_tokens_and_one_final(tmp_path: Path) -> None:
    runtime, _ = make_runtime(
        tmp_path, [call("search_papers", query="react"), say(f"It acts [{REACT}#0].")]
    )
    response = TestClient(create_app(runtime)).post("/query", json={"question": "What is ReAct?"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    names = [n for n, _ in events]
    assert names[0] == "step"
    assert "token" in names
    assert names[-1] == "final"
    assert names.count("final") == 1
    final = events[-1][1]
    assert final["citations"][0]["id"] == f"{REACT}#0"
    assert final["session_id"] == response.headers["x-session-id"]


def test_session_id_carries_memory_between_queries(tmp_path: Path) -> None:
    runtime, model = make_runtime(
        tmp_path,
        [
            call("search_papers", query="react"),
            say("First."),
            call("search_papers", query="react"),
            say("Second."),
        ],
    )
    client = TestClient(create_app(runtime))
    first = client.post("/query", json={"question": "one"})
    session = first.headers["x-session-id"]
    client.post("/query", json={"question": "two", "session_id": session})
    assert [m.text for m in model.inputs[2][1:]] == ["one", "First.", "two"]


def test_empty_question_is_rejected(tmp_path: Path) -> None:
    runtime, _ = make_runtime(tmp_path, [])
    assert (
        TestClient(create_app(runtime)).post("/query", json={"question": "  "}).status_code == 422
    )


def test_agent_crash_mid_stream_ends_with_an_error_event(tmp_path: Path) -> None:
    runtime, _ = make_runtime(tmp_path, [])
    nothing: list[AgentEvent] = []

    async def explode(
        question: str, memory: ConversationMemory | None = None
    ) -> AsyncGenerator[AgentEvent, None]:
        for event in nothing:
            yield event
        raise RuntimeError("boom")

    runtime.agent.run = explode  # type: ignore[method-assign]
    response = TestClient(create_app(runtime)).post("/query", json={"question": "q"})
    assert response.status_code == 200
    events = parse_sse(response.text)
    assert events[-1][0] == "error"
    assert "boom" not in events[-1][1]["message"]


def test_ingest_by_arxiv_id(tmp_path: Path) -> None:
    runtime, _ = make_runtime(tmp_path, [])
    response = TestClient(create_app(runtime)).post("/ingest", json={"arxiv_ids": ["2302.04761v1"]})
    assert response.status_code == 200
    [result] = response.json()["results"]
    assert result["arxiv_id"] == "2302.04761v1"
    assert result["error"] is None
    assert runtime.store.has_paper("2302.04761v1")


def test_ingest_rejects_a_malformed_id(tmp_path: Path) -> None:
    runtime, _ = make_runtime(tmp_path, [])
    response = TestClient(create_app(runtime)).post("/ingest", json={"arxiv_ids": ["react"]})
    assert response.status_code == 422


def test_ingest_pdf_upload(tmp_path: Path) -> None:
    runtime, _ = make_runtime(tmp_path, [])
    pdf = make_pdf([["Self-reflection helps agents learn from mistakes."] * 5])
    response = TestClient(create_app(runtime)).post(
        "/ingest/pdf",
        files={"file": ("paper.pdf", pdf, "application/pdf")},
        data={"title": "My Notes"},
    )
    assert response.status_code == 200
    result = response.json()
    assert result["arxiv_id"].startswith("local-")
    assert result["chunks"] >= 1
    assert runtime.store.has_paper(result["arxiv_id"])


def test_upload_that_is_not_a_pdf_is_rejected(tmp_path: Path) -> None:
    runtime, _ = make_runtime(tmp_path, [])
    response = TestClient(create_app(runtime)).post(
        "/ingest/pdf",
        files={"file": ("x.pdf", b"<html></html>", "application/pdf")},
        data={"title": "x"},
    )
    assert response.status_code == 400


@pytest.mark.parametrize("title", ["", "   "])
def test_upload_needs_a_title(tmp_path: Path, title: str) -> None:
    runtime, _ = make_runtime(tmp_path, [])
    response = TestClient(create_app(runtime)).post(
        "/ingest/pdf",
        files={"file": ("x.pdf", make_pdf([["text"]]), "application/pdf")},
        data={"title": title},
    )
    assert response.status_code == 422


@pytest.mark.slow
def test_the_real_runtime_wires_up(tmp_path: Path) -> None:
    from arxiv_agent.config import Settings

    settings = Settings.from_env({"ARXIV_AGENT_DATA_DIR": str(tmp_path)})
    runtime = Runtime.from_settings(settings, runs_dir=tmp_path / "runs")
    response = TestClient(create_app(runtime)).get("/healthz")
    assert response.json() == {
        "status": "ok",
        "papers": 0,
        "model": "qwen3:4b-instruct-2507-q4_K_M",
    }


def test_dashboard_renders_the_runs(tmp_path: Path) -> None:
    runtime, _ = make_runtime(tmp_path, [])
    response = TestClient(create_app(runtime)).get("/dashboard")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "No evaluation runs yet" in response.text


@pytest.mark.slow
def test_an_evaluation_runtime_cannot_fetch_papers(tmp_path: Path) -> None:
    from arxiv_agent.config import Settings

    settings = Settings.from_env({"ARXIV_AGENT_DATA_DIR": str(tmp_path)})
    runtime = Runtime.from_settings(settings, runs_dir=tmp_path / "runs", allow_fetch=False)
    assert runtime.ingestor is None


def test_model_down_streams_a_fallback_answer_not_an_error(tmp_path: Path) -> None:
    runtime, _ = make_runtime(tmp_path, [ConnectionError("ollama is not running")])
    response = TestClient(create_app(runtime)).post("/query", json={"question": "react"})
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["final"]
    assert events[0][1]["fallback"] is True
    assert events[0][1]["reason"] == "model_error"


# A non-ASCII id (two CJK characters, written as code points: the repo is English-only).
@pytest.mark.parametrize("session_id", [chr(0x4F1A) + chr(0x8BDD) + "-1", "a b", "x" * 129])
def test_session_ids_outside_the_safe_alphabet_are_rejected(
    tmp_path: Path, session_id: str
) -> None:
    runtime, _ = make_runtime(tmp_path, [])
    response = TestClient(create_app(runtime)).post(
        "/query", json={"question": "q", "session_id": session_id}
    )
    assert response.status_code == 422


class ListSink:
    def __init__(self) -> None:
        self.records: list[RequestRecord] = []

    def write(self, record: RequestRecord) -> None:
        self.records.append(record)


NOW = datetime(2026, 12, 22, 18, 30, tzinfo=UTC)


def make_policy(sink: ListSink | None = None, **overrides: Any) -> DemoPolicy:
    fields: dict[str, Any] = {
        "cors_origins": (),
        "proxy_hops": 1,
        "per_minute": None,
        "per_day": None,
        "ledger": InMemoryLedger(),
        "max_questions": 0,
        "max_usd": 0.0,
        "sink": sink if sink is not None else ListSink(),
        "hash_key": b"test-key",
        "price": (1.0, 2.0),
        "now": lambda: NOW,
    }
    fields.update(overrides)
    return DemoPolicy(**fields)


def answering(tmp_path: Path, times: int = 1) -> Runtime:
    script: list[Any] = []
    for _ in range(times):
        script += [call("search_papers", query="react"), say(f"It acts [{REACT}#0].")]
    runtime, _ = make_runtime(tmp_path, script)
    return runtime


def test_health_reports_the_model(tmp_path: Path) -> None:
    runtime, _ = make_runtime(tmp_path, [])
    runtime.model = "some-model"
    assert TestClient(create_app(runtime)).get("/healthz").json()["model"] == "some-model"


def test_final_citations_carry_text(tmp_path: Path) -> None:
    response = TestClient(create_app(answering(tmp_path))).post("/query", json={"question": "q"})
    final = parse_sse(response.text)[-1][1]
    assert final["citations"][0]["text"] == "react reasoning and acting"


def test_query_rate_limited_per_ip(tmp_path: Path) -> None:
    sink = ListSink()
    policy = make_policy(sink, per_minute=SlidingWindow(1, 60))
    client = TestClient(create_app(answering(tmp_path, 2), policy))
    headers = {"x-forwarded-for": "203.0.113.7"}
    assert client.post("/query", json={"question": "q"}, headers=headers).status_code == 200
    second = client.post("/query", json={"question": "q"}, headers=headers)
    assert second.status_code == 429
    assert second.headers["retry-after"] == "60"
    assert second.json() == {
        "error": "rate_limited",
        "message": "Too many questions from your network. Try again in 1 minute.",
        "retry_after": 60,
    }
    other = client.post(
        "/query", json={"question": "q"}, headers={"x-forwarded-for": "198.51.100.1"}
    )
    assert other.status_code == 200
    assert [r.outcome for r in sink.records] == ["answered", "rate_limited", "answered"]


def test_per_day_limit_is_checked_too(tmp_path: Path) -> None:
    sink = ListSink()
    policy = make_policy(sink, per_day=SlidingWindow(1, 86400))
    client = TestClient(create_app(answering(tmp_path, 2), policy))
    client.post("/query", json={"question": "q"})
    assert client.post("/query", json={"question": "q"}).json()["error"] == "rate_limited"


def test_daily_limit(tmp_path: Path) -> None:
    sink = ListSink()
    policy = make_policy(sink, max_questions=1)
    client = TestClient(create_app(answering(tmp_path, 2), policy))
    assert client.post("/query", json={"question": "q"}).status_code == 200
    second = client.post("/query", json={"question": "q"})
    assert second.status_code == 429
    assert second.headers["retry-after"] == str(5 * 3600 + 30 * 60)
    assert second.json() == {
        "error": "daily_limit",
        "message": "The demo has answered its daily quota of questions. It resets at 00:00 UTC.",
        "resets_at": "2026-12-23T00:00:00Z",
    }
    assert sink.records[-1].outcome == "daily_limit"


def test_records_answered_without_question_text(tmp_path: Path) -> None:
    sink = ListSink()
    policy = make_policy(sink)
    client = TestClient(create_app(answering(tmp_path), policy))
    client.post(
        "/query", json={"question": "a secret question"}, headers={"x-forwarded-for": "203.0.113.7"}
    )
    [record] = sink.records
    assert record.outcome == "answered"
    assert record.ts == "2026-12-22T18:30:00Z"
    assert record.client == hash_client("203.0.113.7", b"test-key")
    assert record.model_calls == 2
    assert record.first_event_ms is not None
    assert record.total_ms >= record.first_event_ms
    assert "secret" not in record.to_json()
    assert "203.0.113.7" not in record.to_json()


def test_spend_reaches_the_ledger(tmp_path: Path) -> None:
    ledger = InMemoryLedger()
    sink = ListSink()
    policy = make_policy(sink, ledger=ledger, max_usd=0.0)
    runtime = answering(tmp_path)
    TestClient(create_app(runtime, policy)).post("/query", json={"question": "q"})
    record = sink.records[0]
    expected = (record.input_tokens * 1.0 + record.output_tokens * 2.0) / 1e6
    assert record.cost_usd == pytest.approx(expected)


def test_disconnect_records_stopped(tmp_path: Path) -> None:
    runtime, _ = make_runtime(tmp_path, [])

    async def cancelled(
        question: str, memory: ConversationMemory | None = None
    ) -> AsyncGenerator[AgentEvent, None]:
        yield Token(1, "partial")
        raise asyncio.CancelledError

    runtime.agent.run = cancelled  # type: ignore[method-assign]
    sink = ListSink()
    policy = make_policy(sink)
    with contextlib.suppress(BaseException):
        TestClient(create_app(runtime, policy)).post("/query", json={"question": "q"})
    assert [r.outcome for r in sink.records] == ["stopped"]


def test_agent_error_is_recorded(tmp_path: Path) -> None:
    runtime, _ = make_runtime(tmp_path, [])

    async def explode(
        question: str, memory: ConversationMemory | None = None
    ) -> AsyncGenerator[AgentEvent, None]:
        yield Token(1, "partial")
        raise RuntimeError("boom")

    runtime.agent.run = explode  # type: ignore[method-assign]
    sink = ListSink()
    policy = make_policy(sink)
    TestClient(create_app(runtime, policy)).post("/query", json={"question": "q"})
    assert [r.outcome for r in sink.records] == ["error"]


def test_cors_only_for_listed_origin(tmp_path: Path) -> None:
    runtime, _ = make_runtime(tmp_path, [])
    client = TestClient(create_app(runtime, make_policy(cors_origins=("https://demo.example",))))
    allowed = client.get("/healthz", headers={"origin": "https://demo.example"})
    assert allowed.headers["access-control-allow-origin"] == "https://demo.example"
    other = client.get("/healthz", headers={"origin": "https://evil.example"})
    assert "access-control-allow-origin" not in other.headers
    preflight = client.options(
        "/query",
        headers={
            "origin": "https://demo.example",
            "access-control-request-method": "POST",
            "access-control-request-headers": "content-type",
        },
    )
    assert preflight.status_code == 200


def test_no_policy_sends_no_cors_headers(tmp_path: Path) -> None:
    runtime, _ = make_runtime(tmp_path, [])
    response = TestClient(create_app(runtime)).get(
        "/healthz", headers={"origin": "https://x.example"}
    )
    assert "access-control-allow-origin" not in response.headers


def test_forwarded_for_lines_are_joined(tmp_path: Path) -> None:
    # A proxy may add its own header line instead of appending to the client's.
    sink = ListSink()
    policy = make_policy(sink, per_minute=SlidingWindow(5, 60))
    client = TestClient(create_app(answering(tmp_path), policy))
    headers = [("x-forwarded-for", "6.6.6.6"), ("x-forwarded-for", "203.0.113.9")]
    client.post("/query", json={"question": "q"}, headers=headers)
    assert sink.records[0].client == hash_client("203.0.113.9", b"test-key")


def test_refused_requests_keep_client_allowance(tmp_path: Path) -> None:
    now = [NOW]
    policy = make_policy(per_day=SlidingWindow(2, 86400), max_questions=1, now=lambda: now[0])
    client = TestClient(create_app(answering(tmp_path, 2), policy))
    assert client.post("/query", json={"question": "q"}).status_code == 200
    assert client.post("/query", json={"question": "q"}).json()["error"] == "daily_limit"
    now[0] = datetime(2026, 12, 23, 1, 0, tzinfo=UTC)  # the quota resets
    assert client.post("/query", json={"question": "q"}).status_code == 200


def test_long_waits_read_in_hours_and_minutes(tmp_path: Path) -> None:
    clock = [0.0]
    policy = make_policy(per_day=SlidingWindow(1, 86400, clock=lambda: clock[0]))
    client = TestClient(create_app(answering(tmp_path, 2), policy))
    client.post("/query", json={"question": "q"})
    clock[0] = 1277.0
    body = client.post("/query", json={"question": "q"}).json()
    assert body["retry_after"] == 85123
    assert body["message"] == "Too many questions from your network. Try again in 23 h 39 min."


async def test_a_client_that_disconnects_stops_the_running_step(tmp_path: Path) -> None:
    # Through a real server: the cancellation a disconnect sets off arrives through
    # sse-starlette's task group, not as a plain close of the event stream.
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def slow_search(query: str) -> str:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "never"

    runtime, model = make_runtime(tmp_path, [call("search_papers", query="react"), say("x")])
    tool = StructuredTool.from_function(
        coroutine=slow_search, name="search_papers", description="Search."
    )
    retriever = DenseRetriever(runtime.store, k=2)
    runtime.agent = ResearchAgent(
        model=model,
        tool_factory=lambda _ctx: [tool],
        ctx_factory=lambda: ToolContext(retriever=retriever, store=runtime.store, model=model),
        retriever=retriever,
    )
    sink = ListSink()
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(create_app(runtime, make_policy(sink)), log_level="warning")
    )
    serving = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        for _ in range(500):  # up to 5 s for the server to listen
            if server.started:
                break
            await asyncio.sleep(0.01)
        async with (
            httpx.AsyncClient() as client,
            client.stream("POST", f"http://127.0.0.1:{port}/query", json={"question": "q"}) as r,
        ):
            async for line in r.aiter_lines():
                if line.startswith("event: step"):
                    break  # leaving the block closes the connection
        await asyncio.wait_for(started.wait(), 5)
        await asyncio.wait_for(cancelled.wait(), 5)
        assert model.calls == 1
    finally:
        server.should_exit = True
        await serving
        listener.close()
