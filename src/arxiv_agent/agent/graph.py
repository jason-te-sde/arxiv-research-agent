"""The ReAct agent as a LangGraph state graph: reason, call tools, observe, answer.

Each visit to the ``agent`` node is one model call. A call that returns tool calls
goes to ``tools``, whose observations go back to the model. A call that returns only
text is the answer, unless no passage was retrieved yet: then ``correct`` sends it
back with a correction. Every route out of a run ends in ``answer`` or ``fallback``,
each of which emits exactly one Final. ``fallback`` answers from direct retrieval:
search with the question itself and answer from those passages in one call, or, if
no model is available, return the passages themselves. It is taken when the budget
of model calls runs out, the model fails, or the answer is empty or still
ungrounded.

    prepare -> agent -> tools -> agent ...
                     -> correct -> agent | fallback
                     -> answer | fallback

Events reach the caller through the graph's custom stream, in the order the nodes
write them.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypedDict, cast

from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from arxiv_agent.agent import prompts
from arxiv_agent.agent.citations import extract_citations, verify_citations
from arxiv_agent.agent.events import AgentEvent, Final, Token, ToolFinished, ToolStarted
from arxiv_agent.agent.memory import ConversationMemory, Summarize, Turn
from arxiv_agent.agent.tools import ToolContext, format_hits
from arxiv_agent.retrieval.retriever import Retriever

log = logging.getLogger(__name__)

_SUMMARY_CHARS = 200

Route = Literal["tools", "correct", "answer", "fallback"]

_END = object()  # the producer's last item on the event queue


class ModelRefusalError(Exception):
    """The provider declined to answer (Anthropic stop_reason "refusal")."""


class AgentState(TypedDict):
    question: str
    messages: list[BaseMessage]
    iteration: int  # model calls made by the agent node so far
    calls: list[dict[str, Any]]  # tool calls of the latest reply, invalid ones included
    route: Route  # where the latest reply sends the run
    reason: str  # why a fallback, if the run ends in one
    prompt_tokens: list[int]


@dataclass(frozen=True)
class RunContext:
    """What one run's nodes share and the state does not carry."""

    ctx: ToolContext
    tools: dict[str, BaseTool]
    model: Runnable[LanguageModelInput, BaseMessage]  # the chat model with the tools bound
    memory: ConversationMemory | None


def decide(
    message: AIMessage, calls: Sequence[Any], grounded: bool, iteration: int, budget: int
) -> tuple[Route, str]:
    """Where a reply sends the run, and the fallback reason that route would carry."""
    if not calls:
        if not message.text.strip():
            return "fallback", "empty_answer"
        if not grounded:
            # An answer before any passage was retrieved comes from the model's own
            # memory; it is sent back with a correction.
            return "correct", "ungrounded_answer"
        return "answer", ""
    # Tools requested on the last call are not run: nothing would read their
    # results, and running them would only cost time, model calls inside the tools,
    # and (fetch_paper) corpus changes.
    return ("fallback" if iteration >= budget else "tools"), "budget_exhausted"


class ResearchAgent:
    def __init__(
        self,
        model: BaseChatModel,
        tool_factory: Callable[[ToolContext], list[BaseTool]],
        ctx_factory: Callable[[], ToolContext],
        retriever: Retriever,
        max_iterations: int = 3,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        self._model = model
        self._tool_factory = tool_factory
        self._ctx_factory = ctx_factory
        self._retriever = retriever
        self._max_iterations = max_iterations
        self.graph = self._build()

    def _build(self) -> CompiledStateGraph[AgentState, RunContext, AgentState, AgentState]:
        graph = StateGraph(AgentState, context_schema=RunContext)
        graph.add_node("prepare", self._prepare)
        graph.add_node("agent", self._agent)
        graph.add_node("tools", self._tools)
        graph.add_node("correct", self._correct)
        graph.add_node("answer", self._answer)
        graph.add_node("fallback", self._fallback)
        graph.add_edge(START, "prepare")
        graph.add_edge("prepare", "agent")
        graph.add_conditional_edges("agent", _route, ["tools", "correct", "answer", "fallback"])
        graph.add_edge("tools", "agent")
        graph.add_conditional_edges("correct", self._after_correction, ["agent", "fallback"])
        graph.add_edge("answer", END)
        graph.add_edge("fallback", END)
        return graph.compile(name="research_agent")

    async def run(
        self, question: str, memory: ConversationMemory | None = None
    ) -> AsyncGenerator[AgentEvent, None]:
        ctx = self._ctx_factory()
        tools = {t.name: t for t in self._tool_factory(ctx)}
        context = RunContext(
            ctx=ctx,
            tools=tools,
            model=self._model.bind_tools(list(tools.values())),
            memory=memory,
        )
        stream = self.graph.astream(
            cast(AgentState, {"question": question}),
            # prepare, two nodes per model call, and the closing node.
            {"recursion_limit": 2 * self._max_iterations + 3},
            context=context,
            stream_mode="custom",
        )
        # The graph runs in a task of its own and hands its events over a queue. When
        # the reader is cancelled (a client that disconnected), that task is cancelled
        # exactly once, so the graph's own cleanup runs and cancels the node in flight.
        # Cancelling the stream from the reader's side is not enough: a server that
        # repeats the cancellation at every await (anyio's task groups do) cancels that
        # cleanup before it starts, and the node keeps running.
        events: asyncio.Queue[object] = asyncio.Queue()

        async def produce() -> None:
            try:
                async for event in stream:
                    events.put_nowait(event)
            finally:
                events.put_nowait(_END)

        producer = asyncio.create_task(produce())
        try:
            while (event := await events.get()) is not _END:
                yield cast(AgentEvent, event)
            await producer  # raises what the graph raised
        finally:
            if not producer.done():
                producer.cancel()
                await asyncio.wait([producer])

    async def _prepare(self, state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        run = runtime.context
        system = await self._system_prompt(run.ctx, run.memory)
        return {
            "messages": [
                SystemMessage(system),
                *(run.memory.messages() if run.memory else []),
                HumanMessage(state["question"]),
            ],
            "iteration": 0,
            "calls": [],
            "reason": "budget_exhausted",
            "prompt_tokens": [],
        }

    async def _agent(self, state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        iteration = state["iteration"] + 1
        try:
            reply: AIMessageChunk | None = None
            async for piece in runtime.context.model.astream(state["messages"]):
                reply = _accumulate(reply, piece)
                if piece.text:
                    runtime.stream_writer(Token(iteration, piece.text))
            message = _finish(reply)
        except Exception:
            log.warning("agent model call failed; falling back to retrieval", exc_info=True)
            return {
                "iteration": iteration,
                "calls": [],
                "route": "fallback",
                "reason": "model_error",
            }
        prompt_tokens = list(state["prompt_tokens"])
        _count_prompt(reply, prompt_tokens)
        calls = [*message.tool_calls, *_invalid_calls(message)]
        route, reason = decide(
            message, calls, bool(runtime.context.ctx.seen), iteration, self._max_iterations
        )
        return {
            "messages": [*state["messages"], message],
            "iteration": iteration,
            "calls": calls,
            "route": route,
            "reason": reason or state["reason"],
            "prompt_tokens": prompt_tokens,
        }

    async def _tools(self, state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        messages = list(state["messages"])
        for call in state["calls"]:
            runtime.stream_writer(
                ToolStarted(state["iteration"], call["name"], dict(call.get("args") or {}))
            )
            observation, ok = await _run_tool(runtime.context.tools, call)
            runtime.stream_writer(
                ToolFinished(state["iteration"], call["name"], ok, observation[:_SUMMARY_CHARS])
            )
            messages.append(ToolMessage(observation, tool_call_id=call["id"], name=call["name"]))
        return {"messages": messages}

    async def _correct(self, state: AgentState) -> dict[str, Any]:
        return {"messages": [*state["messages"], HumanMessage(prompts.GROUND)]}

    def _after_correction(self, state: AgentState) -> Literal["agent", "fallback"]:
        return "agent" if state["iteration"] < self._max_iterations else "fallback"

    async def _answer(self, state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        run = runtime.context
        final = _final(
            state["messages"][-1].text,
            run.ctx,
            state["iteration"],
            state["prompt_tokens"],
            fallback=False,
            reason=None,
        )
        await _remember(run.memory, state["question"], final.answer)
        runtime.stream_writer(final)
        return {}

    async def _fallback(self, state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        run = runtime.context
        question, reason, iterations = state["question"], state["reason"], state["iteration"]
        prompt_tokens = list(state["prompt_tokens"])
        hits = await asyncio.to_thread(self._retriever.search, question)
        run.ctx.record([h.chunk for h in hits])
        answer = ""
        if not hits:
            answer = "I found no passages about this in the ingested papers."
        elif reason != "model_error":
            prompt = prompts.FALLBACK.format(passages=format_hits(hits), question=question)
            try:
                reply: AIMessageChunk | None = None
                async for piece in self._model.astream([HumanMessage(prompt)]):
                    reply = _accumulate(reply, piece)
                    if piece.text:
                        runtime.stream_writer(Token(iterations + 1, piece.text))
                answer = _finish(reply).text.strip()
                _count_prompt(reply, prompt_tokens)
            except Exception:
                log.warning("fallback answer failed; returning passages", exc_info=True)
                answer = ""
        if not answer:
            answer = (
                "The model could not answer, so these are the most relevant passages:\n\n"
                + "\n\n".join(f"[{h.chunk.id}] {h.chunk.text}" for h in hits)
            )
        final = _final(answer, run.ctx, iterations, prompt_tokens, fallback=True, reason=reason)
        await _remember(run.memory, question, final.answer)
        runtime.stream_writer(final)
        return {}

    async def _system_prompt(self, ctx: ToolContext, memory: ConversationMemory | None) -> str:
        papers = await asyncio.to_thread(ctx.store.papers)
        catalog = "\n".join(f"{p.arxiv_id}: {p.title}" for p in papers) or "(none yet)"
        prompt = prompts.SYSTEM.format(max_iterations=self._max_iterations, catalog=catalog)
        if memory and memory.summary:
            prompt += prompts.MEMORY.format(summary=memory.summary)
        return prompt


def _route(state: AgentState) -> Route:
    return state["route"]


def summarizer_for(model: BaseChatModel) -> Summarize:
    """Conversation-memory summarization with ``model``."""

    async def summarize(previous: str, evicted: Sequence[Turn]) -> str:
        turns = "\n\n".join(f"User: {t.question}\nAssistant: {t.answer}" for t in evicted)
        prompt = prompts.CONVERSATION_SUMMARY.format(summary=previous or "(empty)", turns=turns)
        reply = await model.ainvoke([HumanMessage(prompt)])
        return reply.text.strip() or previous

    return summarize


def _accumulate(reply: AIMessageChunk | None, piece: BaseMessage) -> AIMessageChunk:
    if not isinstance(piece, AIMessageChunk):
        raise TypeError(f"expected a streamed AIMessageChunk, got {type(piece).__name__}")
    return piece if reply is None else reply + piece


def _finish(reply: AIMessageChunk | None) -> AIMessage:
    """The streamed chunks as one message; a provider refusal is a model error."""
    if reply is None:
        return AIMessage(content="")
    if reply.response_metadata.get("stop_reason") == "refusal":
        raise ModelRefusalError(str(reply.response_metadata.get("stop_details")))
    return AIMessage(
        content=reply.content,
        tool_calls=reply.tool_calls,
        invalid_tool_calls=reply.invalid_tool_calls,
        response_metadata=reply.response_metadata,
        id=reply.id,
    )


def _invalid_calls(message: AIMessage) -> list[dict[str, Any]]:
    # Calls whose arguments were not valid JSON still need an answer per call id.
    return [
        {"name": c.get("name") or "unknown", "args": {}, "id": c.get("id") or "", "error": True}
        for c in message.invalid_tool_calls
    ]


async def _run_tool(tools: dict[str, BaseTool], call: Any) -> tuple[str, bool]:
    name = call["name"]
    if call.get("error"):
        return f"The arguments for {name} were not valid JSON. Try again.", False
    tool = tools.get(name)
    if tool is None:
        return f"Unknown tool {name!r}. Available tools: {', '.join(tools)}.", False
    try:
        return str(await tool.ainvoke(call["args"])), True
    except Exception as exc:
        return f"{name} failed: {exc}", False


def _count_prompt(reply: AIMessageChunk | None, prompt_tokens: list[int]) -> None:
    # Ollama and Anthropic both report input tokens; the size decides the context window.
    if reply is not None and reply.usage_metadata:
        prompt_tokens.append(reply.usage_metadata["input_tokens"])


def _final(
    answer: str,
    ctx: ToolContext,
    iterations: int,
    prompt_tokens: Sequence[int],
    *,
    fallback: bool,
    reason: str | None,
) -> Final:
    citations, unverified = verify_citations(extract_citations(answer), ctx.seen)
    return Final(
        answer=answer,
        citations=tuple(citations),
        unverified_citations=tuple(unverified),
        fallback=fallback,
        reason=reason,
        iterations=iterations,
        contexts=tuple(ctx.contexts),
        prompt_tokens=tuple(prompt_tokens),
    )


async def _remember(memory: ConversationMemory | None, question: str, answer: str) -> None:
    if memory is not None:
        await memory.add(question, answer)
