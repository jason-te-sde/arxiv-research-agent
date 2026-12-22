"""Token usage of every model call made inside a block, and what it costs."""

from __future__ import annotations

import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.tracers.context import register_configure_hook

USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_tokens", "reasoning_tokens")


class UsageCounter(BaseCallbackHandler):
    """Sums the token usage providers report, over every chat model call it sees."""

    # Called in the event loop rather than a worker thread, so the usage of a
    # request cut short is counted before the request settles.
    run_inline = True

    def __init__(self) -> None:
        self._lock = threading.Lock()  # tools may call the model from a worker thread
        self.totals = dict.fromkeys(USAGE_KEYS, 0)
        self.calls = 0

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:  # noqa: ARG002
        self._count(response)

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:  # noqa: ARG002
        # A stream cut short (the client stopped) ends here with what arrived so
        # far; the provider bills those tokens too.
        response = kwargs.get("response")
        if isinstance(response, LLMResult):
            self._count(response)

    def _count(self, response: LLMResult) -> None:
        for generations in response.generations:
            for generation in generations:
                if not isinstance(generation, ChatGeneration):
                    continue
                message = generation.message
                usage = message.usage_metadata if isinstance(message, AIMessage) else None
                with self._lock:
                    self.calls += 1
                    if not usage:
                        continue
                    inputs = usage.get("input_token_details") or {}
                    outputs = usage.get("output_token_details") or {}
                    self.totals["input_tokens"] += usage["input_tokens"]
                    self.totals["output_tokens"] += usage["output_tokens"]
                    self.totals["cache_read_tokens"] += inputs.get("cache_read", 0)
                    self.totals["reasoning_tokens"] += outputs.get("reasoning", 0)


# Every model call made while a counter is set reports to it, however deep in the
# agent or its tools the call is.
_counter: ContextVar[UsageCounter | None] = ContextVar("arxiv_agent_usage", default=None)
register_configure_hook(_counter, inheritable=True)


@contextmanager
def count_usage() -> Iterator[UsageCounter]:
    counter = UsageCounter()
    token = _counter.set(counter)
    try:
        yield counter
    finally:
        try:
            _counter.reset(token)
        except ValueError:
            # Closed from another context (a stream torn down by a disconnect).
            _counter.set(None)


def cost_usd(totals: Mapping[str, int], price: tuple[float, float] | None) -> float | None:
    """Cost from input and output tokens at ``price`` (USD per million each); None
    when the price is unknown. Reasoning tokens are billed as output, so they are
    already inside ``output_tokens``."""
    if price is None:
        return None
    per_input, per_output = price
    return (totals["input_tokens"] * per_input + totals["output_tokens"] * per_output) / 1e6
