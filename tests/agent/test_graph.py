import asyncio
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import StructuredTool
from langgraph.graph.state import CompiledStateGraph
from pydantic import Field

from arxiv_agent.agent.events import AgentEvent, Final, Token, ToolFinished, ToolStarted
from arxiv_agent.agent.graph import ResearchAgent
from arxiv_agent.agent.memory import ConversationMemory, Turn
from arxiv_agent.agent.tools import ToolContext, build_tools
from arxiv_agent.retrieval.retriever import DenseRetriever
from arxiv_agent.retrieval.store import PaperStore
from tests.agent.scripted import ScriptedChatModel, broken_call, call, say
from tests.fakes import HashingEmbeddings, chunk

REACT = "2210.03629v3"


@pytest.fixture
def store(tmp_path: Path) -> PaperStore:
    s = PaperStore(tmp_path / "chroma", HashingEmbeddings(), "loop")
    s.replace_paper(
        [
            chunk(REACT, 0, "react interleaves reasoning traces and actions", title="ReAct"),
            chunk(REACT, 1, "react improves hotpotqa and fever results", title="ReAct"),
        ]
    )
    return s


def agent(store: PaperStore, model: ScriptedChatModel, max_iterations: int = 3) -> ResearchAgent:
    retriever = DenseRetriever(store, k=2)
    return ResearchAgent(
        model=model,
        tool_factory=build_tools,
        ctx_factory=lambda: ToolContext(retriever=retriever, store=store, model=model),
        retriever=retriever,
        max_iterations=max_iterations,
    )


async def run(
    a: ResearchAgent, question: str, memory: ConversationMemory | None = None
) -> list[AgentEvent]:
    return [e async for e in a.run(question, memory)]


def final(events: Sequence[AgentEvent]) -> Final:
    finals = [e for e in events if isinstance(e, Final)]
    assert len(finals) == 1
    assert events[-1] is finals[0]
    return finals[0]


async def test_search_then_answer(store: PaperStore) -> None:
    model = ScriptedChatModel(
        script=[
            call("search_papers", query="react reasoning actions"),
            say(f"ReAct interleaves reasoning and acting [{REACT}#0]."),
        ]
    )
    events = await run(agent(store, model), "What is ReAct?")
    result = final(events)
    assert not result.fallback
    assert result.iterations == 2
    assert [c.id for c in result.citations] == [f"{REACT}#0"]
    assert result.unverified_citations == ()
    assert result.contexts[0].startswith("ReAct\n")
    started = [e for e in events if isinstance(e, ToolStarted)]
    assert [(e.name, e.args) for e in started] == [
        ("search_papers", {"query": "react reasoning actions"})
    ]
    assert model.bound_tools == [
        "search_papers",
        "summarize_paper",
        "fetch_paper",
        "compare_papers",
    ]


async def test_tokens_of_the_last_iteration_are_the_answer(store: PaperStore) -> None:
    model = ScriptedChatModel(
        script=[call("search_papers", query="react"), say(f"An answer [{REACT}#1].")]
    )
    events = await run(agent(store, model), "q")
    tokens = "".join(e.text for e in events if isinstance(e, Token) and e.iteration == 2)
    assert tokens == final(events).answer


async def test_exhausted_budget_falls_back_to_direct_retrieval(store: PaperStore) -> None:
    model = ScriptedChatModel(
        script=[
            call("search_papers", "c1", query="a"),
            call("search_papers", "c2", query="b"),
            call("search_papers", "c3", query="c"),
            say(f"From the passages: ReAct helps [{REACT}#1]."),
        ]
    )
    result = final(await run(agent(store, model), "How does ReAct do on HotpotQA?"))
    assert result.fallback
    assert result.reason == "budget_exhausted"
    assert result.iterations == 3
    assert model.calls == 4
    assert "using only the passages" in model.inputs[3][-1].text
    assert result.answer.startswith("From the passages")


async def test_model_error_answers_from_passages_without_a_model(store: PaperStore) -> None:
    model = ScriptedChatModel(script=[ConnectionError("ollama is not running")])
    result = final(await run(agent(store, model), "react reasoning"))
    assert result.fallback
    assert result.reason == "model_error"
    assert model.calls == 1
    assert f"[{REACT}#0]" in result.answer
    assert result.citations


async def test_failed_fallback_answer_becomes_extractive(store: PaperStore) -> None:
    model = ScriptedChatModel(
        script=[
            call("search_papers", "c1", query="a"),
            call("search_papers", "c2", query="b"),
            call("search_papers", "c3", query="c"),
            TimeoutError("too slow"),
        ]
    )
    result = final(await run(agent(store, model), "react reasoning"))
    assert result.fallback
    assert result.reason == "budget_exhausted"
    assert f"[{REACT}#" in result.answer


async def test_empty_answer_falls_back(store: PaperStore) -> None:
    model = ScriptedChatModel(script=[say(""), say(f"Fallback answer [{REACT}#0].")])
    result = final(await run(agent(store, model), "react"))
    assert result.reason == "empty_answer"
    assert result.answer.startswith("Fallback answer")


async def test_refusal_is_a_model_error(store: PaperStore) -> None:
    refused = AIMessage(content="", response_metadata={"stop_reason": "refusal"})
    model = ScriptedChatModel(script=[refused])
    result = final(await run(agent(store, model), "react"))
    assert result.reason == "model_error"


async def test_unknown_tool_is_an_observation_not_a_crash(store: PaperStore) -> None:
    model = ScriptedChatModel(
        script=[
            call("browse_web", url="x"),
            call("search_papers", "c2", query="react"),
            say(f"Found it [{REACT}#0]."),
        ]
    )
    events = await run(agent(store, model), "q")
    finished = [e for e in events if isinstance(e, ToolFinished)]
    assert finished[0].ok is False
    assert "Unknown tool" in model.inputs[1][-1].text
    assert not final(events).fallback


async def test_invalid_arguments_are_an_observation(store: PaperStore) -> None:
    model = ScriptedChatModel(
        script=[
            call("search_papers", wrong="x"),
            call("search_papers", "c2", query="react"),
            say(f"Answer [{REACT}#0]."),
        ]
    )
    events = await run(agent(store, model), "q")
    assert [e.ok for e in events if isinstance(e, ToolFinished)] == [False, True]
    assert not final(events).fallback


async def test_citation_the_tools_never_returned_is_unverified(store: PaperStore) -> None:
    model = ScriptedChatModel(
        script=[call("search_papers", query="react"), say("Claim [2401.15884v3#9].")]
    )
    result = final(await run(agent(store, model), "q"))
    assert result.citations == ()
    assert result.unverified_citations == ("2401.15884v3#9",)


async def test_system_prompt_lists_the_papers_and_the_budget(store: PaperStore) -> None:
    model = ScriptedChatModel(script=[say("No.")])
    await run(agent(store, model, max_iterations=3), "q")
    system = model.inputs[0][0]
    assert isinstance(system, SystemMessage)
    assert f"{REACT}: ReAct" in system.text
    assert "at most 3 model turns" in system.text


async def test_memory_carries_the_conversation(store: PaperStore) -> None:
    memory = ConversationMemory(window_turns=10, summarize=None)
    memory.summary = "The user studies ReAct."
    model = ScriptedChatModel(
        script=[
            call("search_papers", query="react"),
            say("First."),
            call("search_papers", query="react"),
            say("Second."),
        ]
    )
    a = agent(store, model)
    await run(a, "first question", memory)
    await run(a, "second question", memory)
    second = model.inputs[2]
    assert [m.text for m in second[1:]] == ["first question", "First.", "second question"]
    assert "The user studies ReAct." in second[0].text
    assert memory.messages()[-1].text == "Second."


async def test_memory_is_updated_before_the_final_event(store: PaperStore) -> None:
    seen: list[Turn] = []

    async def summarize(previous: str, evicted: Sequence[Turn]) -> str:
        seen.extend(evicted)
        return previous

    memory = ConversationMemory(window_turns=1, summarize=summarize)
    model = ScriptedChatModel(
        script=[
            call("search_papers", query="react"),
            say("One."),
            call("search_papers", query="react"),
            say("Two."),
        ]
    )
    a = agent(store, model)
    await run(a, "q1", memory)
    async for event in a.run("q2", memory):
        if isinstance(event, Final):
            break  # a client that stops reading at the final event
    assert seen == [Turn("q1", "One.")]


async def test_final_reports_the_prompt_size_of_every_call(store: PaperStore) -> None:
    def used(message: AIMessage, prompt: int) -> AIMessage:
        message.usage_metadata = {
            "input_tokens": prompt,
            "output_tokens": 10,
            "total_tokens": prompt + 10,
        }
        return message

    model = ScriptedChatModel(
        script=[used(call("search_papers", query="react"), 1800), used(say("Done."), 4200)]
    )
    result = final(await run(agent(store, model), "q"))
    assert result.prompt_tokens == (1800, 4200)


async def test_prompt_sizes_are_empty_when_the_model_reports_none(store: PaperStore) -> None:
    model = ScriptedChatModel(script=[say("Done.")])
    assert final(await run(agent(store, model), "q")).prompt_tokens == ()


async def test_tools_requested_on_the_last_call_are_not_run(store: PaperStore) -> None:
    model = ScriptedChatModel(
        script=[
            call("search_papers", "c1", query="a"),
            call("search_papers", "c2", query="b"),
            call("summarize_paper", "c3", arxiv_id=REACT),  # would call the model again
            say(f"From the passages [{REACT}#0]."),
        ]
    )
    events = await run(agent(store, model), "react reasoning")
    assert [e.name for e in events if isinstance(e, ToolStarted)] == [
        "search_papers",
        "search_papers",
    ]
    assert model.calls == 4  # three agent calls and the fallback answer, nothing else
    assert final(events).reason == "budget_exhausted"


async def test_an_ungrounded_answer_gets_one_correction(store: PaperStore) -> None:
    model = ScriptedChatModel(
        script=[
            say("From memory, ReAct interleaves reasoning and acting."),
            call("search_papers", query="react"),
            say(f"ReAct interleaves reasoning and acting [{REACT}#0]."),
        ]
    )
    result = final(await run(agent(store, model), "What is ReAct?"))
    assert not result.fallback
    assert result.iterations == 3
    assert "without retrieving" in model.inputs[1][-1].text
    assert [c.id for c in result.citations] == [f"{REACT}#0"]


async def test_answers_that_stay_ungrounded_fall_back(store: PaperStore) -> None:
    model = ScriptedChatModel(
        script=[say("one"), say("two"), say("three"), say(f"Grounded [{REACT}#0].")]
    )
    result = final(await run(agent(store, model), "react reasoning"))
    assert result.fallback
    assert result.reason == "ungrounded_answer"
    assert model.calls == 4
    assert result.answer.startswith("Grounded")


async def test_arguments_that_are_not_json_are_an_observation(store: PaperStore) -> None:
    model = ScriptedChatModel(
        script=[
            broken_call("search_papers", "query = react, not json"),
            call("search_papers", "c2", query="react"),
            say(f"Answer [{REACT}#0]."),
        ]
    )
    events = await run(agent(store, model), "q")
    finished = [e for e in events if isinstance(e, ToolFinished)]
    assert [e.ok for e in finished] == [False, True]
    assert "not valid JSON" in finished[0].summary
    assert not final(events).fallback


def test_the_agent_is_a_langgraph_state_graph(store: PaperStore) -> None:
    graph = agent(store, ScriptedChatModel(script=[])).graph
    assert isinstance(graph, CompiledStateGraph)
    drawn = graph.get_graph()
    assert set(drawn.nodes) == {
        "__start__",
        "prepare",
        "agent",
        "tools",
        "correct",
        "answer",
        "fallback",
        "__end__",
    }
    assert {(e.source, e.target) for e in drawn.edges} == {
        ("__start__", "prepare"),
        ("prepare", "agent"),
        ("agent", "tools"),
        ("agent", "correct"),
        ("agent", "answer"),
        ("agent", "fallback"),
        ("tools", "agent"),
        ("correct", "agent"),
        ("correct", "fallback"),
        ("answer", "__end__"),
        ("fallback", "__end__"),
    }


async def test_a_reader_that_stops_cancels_the_running_node(store: PaperStore) -> None:
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def slow_search(query: str) -> str:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "never"

    tool = StructuredTool.from_function(
        coroutine=slow_search, name="search_papers", description="Search."
    )
    model = ScriptedChatModel(script=[call("search_papers", query="react"), say("x")])
    retriever = DenseRetriever(store, k=2)
    a = ResearchAgent(
        model=model,
        tool_factory=lambda _ctx: [tool],
        ctx_factory=lambda: ToolContext(retriever=retriever, store=store, model=model),
        retriever=retriever,
    )
    events = a.run("q")
    async for event in events:
        if isinstance(event, ToolStarted):
            break
    await asyncio.wait_for(started.wait(), 5)
    await events.aclose()  # type: ignore[attr-defined]
    await asyncio.wait_for(cancelled.wait(), 5)
    assert model.calls == 1


class GatedChatModel(ScriptedChatModel):
    """Streams its first chunk, then waits until the reader has seen it."""

    gate: asyncio.Event = Field(default_factory=asyncio.Event)

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        self._next(messages)
        yield ChatGenerationChunk(message=AIMessageChunk(content="Re"))
        await self.gate.wait()
        yield ChatGenerationChunk(message=AIMessageChunk(content=f"Act [{REACT}#0]."))


async def test_tokens_reach_the_reader_while_the_model_streams(store: PaperStore) -> None:
    model = GatedChatModel(script=[say("")])
    texts: list[str] = []

    async def read() -> None:
        async for event in agent(store, model).run("q"):
            if isinstance(event, Token):
                texts.append(event.text)
                model.gate.set()  # the model may go on only after the first token arrived

    await asyncio.wait_for(read(), 5)
    assert texts[0] == "Re"
