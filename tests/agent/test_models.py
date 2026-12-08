import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from arxiv_agent.agent.models import make_chat_model
from arxiv_agent.config import Settings


def test_ollama_agent_samples_as_qwen_recommends_with_a_fixed_seed() -> None:
    # Qwen3's model card: non-thinking mode wants temperature 0.7, top_p 0.8,
    # top_k 20, and warns that greedy decoding causes endless repetitions.
    model = make_chat_model(Settings.from_env({}), "agent")
    assert isinstance(model, ChatOllama)
    assert model.model == "qwen3:4b-instruct-2507-q4_K_M"
    assert model.reasoning is False
    assert (model.temperature, model.top_p, model.top_k) == (0.7, 0.8, 20)
    assert model.seed == 0
    assert model.num_ctx == Settings.from_env({}).ollama_num_ctx


@pytest.mark.parametrize("role", ["agent", "judge"])
def test_ollama_output_is_capped_so_a_repetition_loop_ends(role: str) -> None:
    model = make_chat_model(Settings.from_env({}), role)  # type: ignore[arg-type]
    assert isinstance(model, ChatOllama)
    assert model.num_predict == 2048


def test_ollama_judge_decodes_greedily() -> None:
    model = make_chat_model(Settings.from_env({}), "judge")
    assert isinstance(model, ChatOllama)
    assert model.temperature == 0
    assert model.seed == 0


def test_ollama_calls_time_out_instead_of_hanging() -> None:
    model = make_chat_model(Settings.from_env({}), "agent")
    assert isinstance(model, ChatOllama)
    assert (model.client_kwargs or {}).get("timeout") == 600


def test_ollama_judge_uses_the_judge_model() -> None:
    model = make_chat_model(Settings.from_env({}), "judge")
    assert isinstance(model, ChatOllama)
    assert model.model == "llama3.1:8b"


def test_anthropic_request_sends_no_sampling_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    model = make_chat_model(Settings.from_env({"ARXIV_AGENT_PROVIDER": "anthropic"}), "agent")
    assert isinstance(model, ChatAnthropic)
    payload = model._get_request_payload([HumanMessage("hi")])
    assert payload["model"] == "claude-opus-5-5"
    assert not {"temperature", "top_p", "top_k", "tool_choice"} & payload.keys()
    assert payload["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in payload["betas"]


def openai_settings(**env: str) -> Settings:
    return Settings.from_env(
        {
            "ARXIV_AGENT_PROVIDER": "openai",
            "ARXIV_AGENT_AGENT_MODEL": "some-hosted-model",
            "ARXIV_AGENT_OPENAI_URL": "https://inference.example/v1/",
            **env,
        }
    )


@pytest.fixture
def openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")


@pytest.mark.usefixtures("openai_key")
def test_openai_agent_samples_as_configured_with_a_seed_and_an_output_cap() -> None:
    settings = openai_settings(ARXIV_AGENT_AGENT_TEMPERATURE="1.0", ARXIV_AGENT_AGENT_TOP_P="0.95")
    model = make_chat_model(settings, "agent")
    assert isinstance(model, ChatOpenAI)
    assert model.openai_api_base == "https://inference.example/v1/"
    payload = model._get_request_payload([HumanMessage("hi")])
    assert payload["model"] == "some-hosted-model"
    assert (payload["temperature"], payload["top_p"], payload["seed"]) == (1.0, 0.95, 0)
    # Reasoning tokens count against the cap, so it is larger than Ollama's.
    assert payload.get("max_tokens", payload.get("max_completion_tokens")) == 8192


@pytest.mark.usefixtures("openai_key")
def test_openai_agent_without_sampling_settings_leaves_them_to_the_endpoint() -> None:
    model = make_chat_model(openai_settings(), "agent")
    assert isinstance(model, ChatOpenAI)
    payload = model._get_request_payload([HumanMessage("hi")])
    assert not {"temperature", "top_p"} & payload.keys()


@pytest.mark.usefixtures("openai_key")
def test_openai_judge_decodes_greedily() -> None:
    model = make_chat_model(openai_settings(ARXIV_AGENT_AGENT_TEMPERATURE="1.0"), "judge")
    assert isinstance(model, ChatOpenAI)
    payload = model._get_request_payload([HumanMessage("hi")])
    assert payload["temperature"] == 0
    assert "top_p" not in payload


@pytest.mark.usefixtures("openai_key")
def test_openai_streams_report_usage_and_rate_limits_are_retried() -> None:
    # Usage on streamed replies is what per-question cost is computed from; a 429 or
    # a 5xx is retried with the client's capped backoff, a 401 or 402 is not.
    model = make_chat_model(openai_settings(), "agent")
    assert isinstance(model, ChatOpenAI)
    assert model.stream_usage is True
    assert model.max_retries == 6
    assert model.request_timeout == 600
