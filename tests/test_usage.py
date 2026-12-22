import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from arxiv_agent.usage import USAGE_KEYS, UsageCounter, cost_usd


def _result(input_tokens: int, output_tokens: int) -> LLMResult:
    message = AIMessage(
        "ok",
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )
    return LLMResult(generations=[[ChatGeneration(message=message)]])


def test_counter_sums_calls() -> None:
    counter = UsageCounter()
    counter.on_llm_end(_result(100, 10))
    counter.on_llm_end(_result(50, 5))
    assert counter.totals["input_tokens"] == 150
    assert counter.totals["output_tokens"] == 15
    assert counter.calls == 2
    assert set(counter.totals) == set(USAGE_KEYS)


def test_cost_usd() -> None:
    totals = {"input_tokens": 1_000_000, "output_tokens": 2_000_000}
    assert cost_usd(totals, (0.10, 0.50)) == pytest.approx(1.10)
    assert cost_usd(totals, (0.0, 0.0)) == 0.0
    assert cost_usd(totals, None) is None


def test_counter_counts_a_call_cut_short() -> None:
    # A cancelled stream ends in on_llm_error with the partial response; the
    # provider still bills the tokens it processed.
    counter = UsageCounter()
    counter.on_llm_error(RuntimeError("cancelled"), response=_result(5000, 20))
    assert counter.totals["input_tokens"] == 5000
    assert counter.calls == 1


def test_counter_runs_inline() -> None:
    # Run in the event loop, not a worker thread, so a cancelled request's usage
    # is counted before the request settles.
    assert UsageCounter().run_inline is True
