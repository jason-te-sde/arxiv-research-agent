"""Chat model construction for the three providers."""

from __future__ import annotations

from typing import Literal

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from arxiv_agent.config import Settings

Role = Literal["agent", "judge"]

# A hung Ollama would otherwise hang /query forever. Generous: a long prompt on a
# CPU-bound laptop model can take minutes to evaluate.
_OLLAMA_TIMEOUT_S = 600
# A read timeout cannot stop a stream that keeps producing tokens; this can.
_OLLAMA_MAX_OUTPUT_TOKENS = 2048
_ANTHROPIC_MAX_TOKENS = 16000
# Hosted reasoning models spend output tokens on reasoning before the answer, so
# the cap that ends a loop has to leave room for both.
OPENAI_MAX_OUTPUT_TOKENS = 8192
OPENAI_SEED = 0
_OPENAI_TIMEOUT_S = 600
# The client retries 408, 409, 429 and 5xx with capped exponential backoff; an
# auth or billing error (401, 402, 403) is raised at once and stops an evaluation.
_OPENAI_MAX_RETRIES = 6
# On a safety decline the API reruns the request on a fallback model it picks.
_ANTHROPIC_FALLBACK_BETA = "server-side-fallback-2026-07-01"


def make_chat_model(settings: Settings, role: Role) -> BaseChatModel:
    name = settings.agent_model if role == "agent" else settings.judge_model
    if settings.provider == "ollama":
        # The agent samples as the Qwen3 instruct model card prescribes;
        # greedy decoding sent it into a repetition loop that ran for hours. The
        # judge decodes greedily for stable scores. A fixed seed keeps both
        # repeatable on one machine, and the output cap ends any loop.
        agent = role == "agent"
        return ChatOllama(
            model=name,
            base_url=settings.ollama_url,
            # The ReAct loop is the reasoning, and thinking costs minutes. Hybrid builds
            # honor this; the default instruct build never thinks.
            reasoning=False,
            seed=0,
            num_predict=_OLLAMA_MAX_OUTPUT_TOKENS,
            # Reserved up front as KV cache, so it is sized from measured prompts.
            num_ctx=settings.ollama_num_ctx,
            client_kwargs={"timeout": _OLLAMA_TIMEOUT_S},
            temperature=0.7 if agent else 0.0,
            top_p=0.8 if agent else None,
            top_k=20 if agent else None,
        )
    if settings.provider == "openai":
        # The agent samples as configured (docs/configuration.md); the judge is greedy.
        # The seed is sent, but a hosted endpoint need not honor it.
        agent = role == "agent"
        return ChatOpenAI(
            model=name,
            base_url=settings.openai_url,
            temperature=settings.agent_temperature if agent else 0.0,
            top_p=settings.agent_top_p if agent else None,
            seed=OPENAI_SEED,
            max_tokens=OPENAI_MAX_OUTPUT_TOKENS,  # type: ignore[call-arg]
            timeout=_OPENAI_TIMEOUT_S,
            max_retries=_OPENAI_MAX_RETRIES,
            # Streamed replies carry token usage only when asked for it.
            stream_usage=True,
        )
    # No temperature, top_p or top_k: current Claude models reject them with a 400.
    return ChatAnthropic(  # type: ignore[call-arg]
        model=name,
        max_tokens=_ANTHROPIC_MAX_TOKENS,
        betas=[_ANTHROPIC_FALLBACK_BETA],
        model_kwargs={"fallbacks": "default"},
    )
