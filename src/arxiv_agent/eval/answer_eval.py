"""Run the agent over a question set and keep what each run produced."""

from __future__ import annotations

import json
import statistics
import threading
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.tracers.context import register_configure_hook

from arxiv_agent.agent.events import Final, ToolStarted
from arxiv_agent.agent.loop import ResearchAgent
from arxiv_agent.eval.dataset import EvalItem


@dataclass(frozen=True)
class AnswerRecord:
    id: str
    question: str
    answer: str
    contexts: tuple[str, ...]  # every passage the run retrieved, in order
    citations: tuple[str, ...]  # verified chunk ids
    unverified_citations: tuple[str, ...]
    tools: tuple[str, ...]  # tool names in call order
    fallback: bool
    reason: str | None
    iterations: int
    latency_s: float
    prompt_tokens: tuple[int, ...] = ()  # input tokens of each model call
    tool_args: tuple[dict[str, Any], ...] = ()  # arguments of each call in ``tools``
    # Tokens of every model call the question caused (USAGE_KEYS), tools' included.
    usage: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, line: str) -> AnswerRecord:
        row = json.loads(line)
        for key in (
            "contexts",
            "citations",
            "unverified_citations",
            "tools",
            "prompt_tokens",
            "tool_args",
        ):
            row[key] = tuple(row.get(key, ()))
        return cls(**row)


USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_tokens", "reasoning_tokens")


class _UsageCounter(BaseCallbackHandler):
    """Sums the token usage providers report, over every chat model call it sees."""

    def __init__(self) -> None:
        self._lock = threading.Lock()  # tools may call the model from a worker thread
        self.totals = dict.fromkeys(USAGE_KEYS, 0)

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:  # noqa: ARG002
        for generations in response.generations:
            for generation in generations:
                if not isinstance(generation, ChatGeneration):
                    continue
                message = generation.message
                usage = message.usage_metadata if isinstance(message, AIMessage) else None
                if not usage:
                    continue
                inputs = usage.get("input_token_details") or {}
                outputs = usage.get("output_token_details") or {}
                with self._lock:
                    self.totals["input_tokens"] += usage["input_tokens"]
                    self.totals["output_tokens"] += usage["output_tokens"]
                    self.totals["cache_read_tokens"] += inputs.get("cache_read", 0)
                    self.totals["reasoning_tokens"] += outputs.get("reasoning", 0)


# Every model call made while a counter is set reports to it, however deep in the
# agent or its tools the call is.
_counter: ContextVar[_UsageCounter | None] = ContextVar("arxiv_agent_usage", default=None)
register_configure_hook(_counter, inheritable=True)


@contextmanager
def _count_usage() -> Iterator[_UsageCounter]:
    counter = _UsageCounter()
    token = _counter.set(counter)
    try:
        yield counter
    finally:
        _counter.reset(token)


class EvaluationInterruptedError(RuntimeError):
    """The model failed during an evaluation run; the answer was not recorded."""


def load_records(path: Path) -> list[AnswerRecord]:
    if not path.exists():
        return []
    return [AnswerRecord.from_json(line) for line in path.read_text().splitlines() if line]


async def generate_answers(
    agent: ResearchAgent, items: Sequence[EvalItem], out: Path
) -> list[AnswerRecord]:
    """Answer every item, appending each record to ``out`` as it finishes.

    Items already in ``out`` are kept and not asked again, so an interrupted
    run resumes where it stopped. A model failure stops the run without
    recording that item.
    """
    records = {r.id: r for r in load_records(out)}
    for item in items:
        if item.id in records:
            continue
        started = time.perf_counter()
        tools: list[str] = []
        tool_args: list[dict[str, Any]] = []
        final: Final | None = None
        with _count_usage() as counter:
            async for event in agent.run(item.question):
                if isinstance(event, ToolStarted):
                    tools.append(event.name)
                    tool_args.append(event.args)
                elif isinstance(event, Final):
                    final = event
        if final is None:  # pragma: no cover - ResearchAgent always ends with a Final
            raise RuntimeError(f"{item.id}: the agent ended without a final event")
        if final.reason == "model_error":
            # An outage or a crash is not a measurement: stop, and let --resume ask again.
            raise EvaluationInterruptedError(
                f"{item.id}: the model failed (see the log); rerun with --resume"
            )
        record = AnswerRecord(
            id=item.id,
            question=item.question,
            answer=final.answer,
            contexts=final.contexts,
            citations=tuple(c.id for c in final.citations),
            unverified_citations=final.unverified_citations,
            tools=tuple(tools),
            fallback=final.fallback,
            reason=final.reason,
            iterations=final.iterations,
            latency_s=round(time.perf_counter() - started, 3),
            prompt_tokens=final.prompt_tokens,
            tool_args=tuple(tool_args),
            usage=dict(counter.totals),
        )
        with out.open("a", encoding="utf-8") as f:
            f.write(record.to_json() + "\n")
        records[item.id] = record
    return [records[i.id] for i in items if i.id in records]


def operational_stats(records: Sequence[AnswerRecord]) -> dict[str, Any]:
    """How the runs went, as opposed to how good the answers were."""
    n = len(records)
    if n == 0:
        return {"n": 0}
    latencies = sorted(r.latency_s for r in records)
    p95 = statistics.quantiles(latencies, n=20, method="inclusive")[18] if n > 1 else latencies[0]
    stats: dict[str, Any] = {
        "n": n,
        "fallback_rate": round(sum(r.fallback for r in records) / n, 4),
        "fallback_reasons": dict(Counter(r.reason for r in records if r.reason)),
        "mean_iterations": round(sum(r.iterations for r in records) / n, 3),
        "latency_p50_s": round(statistics.median(latencies), 2),
        "latency_p95_s": round(p95, 2),
        "cited_rate": round(sum(1 for r in records if r.citations) / n, 4),
        "unverified_citations": sum(len(r.unverified_citations) for r in records),
        "max_prompt_tokens": max((t for r in records for t in r.prompt_tokens), default=0),
        # A thinking model whose reasoning reached the answer text (docs/evaluation.md).
        # A lower bound: a reply cut off by the output cap may carry no tag at all.
        "think_tags": sum(1 for r in records if "<think>" in r.answer or "</think>" in r.answer),
    }
    with_usage = [r.usage for r in records if r.usage]
    if with_usage:  # runs from before usage was recorded have none
        stats["mean_tokens"] = {
            key: round(sum(u.get(key, 0) for u in with_usage) / len(with_usage), 1)
            for key in USAGE_KEYS
        }
    return stats
