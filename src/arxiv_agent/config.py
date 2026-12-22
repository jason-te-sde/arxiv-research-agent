"""Runtime settings, read once from ``ARXIV_AGENT_*`` environment variables."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# "openai" is any endpoint that speaks the OpenAI chat-completions API.
Provider = Literal["ollama", "anthropic", "openai"]

_PREFIX = "ARXIV_AGENT_"

# The provider when none is set: the local one the published numbers come from.
DEFAULT_PROVIDER: Provider = "ollama"

# The models the published numbers were measured with (docs/evaluation.md). The
# agent is a 4B model rather than 8B to keep a 16 GB machine usable (ADR 5), and
# the instruct build: the bare qwen3:4b tag is a build that always thinks.
# An OpenAI-compatible endpoint has no model every endpoint serves, so it has none.
_MODEL_DEFAULTS: dict[Provider, tuple[str, str] | None] = {
    "ollama": ("qwen3:4b-instruct-2507-q4_K_M", "llama3.1:8b"),
    "anthropic": ("claude-opus-5-5", "claude-opus-5-5"),
    "openai": None,
}


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    embed_model: str
    rerank_model: str
    chunk_size: int
    chunk_overlap: int
    provider: Provider
    agent_model: str
    judge_model: str
    ollama_url: str
    ollama_num_ctx: int = 16384
    # None leaves the client's default base URL (OPENAI_BASE_URL, else api.openai.com).
    openai_url: str | None = None
    # The agent's sampling on the openai provider; None sends nothing, so the
    # endpoint's default applies. Ollama's agent samples as the Qwen card says, and
    # current Claude models reject sampling parameters.
    agent_temperature: float | None = None
    agent_top_p: float | None = None
    # USD per million input and output tokens; None when the deployment states none.
    model_price: tuple[float, float] | None = None
    max_iterations: int = 3
    k_candidates: int = 20
    k_final: int = 5
    # Guards for a public deployment (docs/configuration.md); 0 turns a limit off.
    cors_origins: tuple[str, ...] = ()
    proxy_hops: int = 0
    rate_per_minute: int = 0
    rate_per_day: int = 0
    daily_questions: int = 0
    daily_usd: float = 0.0
    allow_ingest: bool = True
    usage_log: str | None = None  # a JSONL path, or "-" for standard output

    def __post_init__(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk size ({self.chunk_size})"
            )
        if self.k_final > self.k_candidates:
            raise ValueError(
                f"k_final ({self.k_final}) cannot exceed k_candidates ({self.k_candidates})"
            )
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        if self.daily_usd > 0 and self.model_price is None:
            raise ValueError(
                f"{_PREFIX}DAILY_USD needs {_PREFIX}MODEL_PRICE to know what a question costs"
            )

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def pdf_dir(self) -> Path:
        return self.data_dir / "pdfs"

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        def get(name: str, default: str) -> str:
            return env.get(_PREFIX + name, default)

        def get_int(name: str, default: int) -> int:
            raw = env.get(_PREFIX + name)
            if raw is None:
                return default
            try:
                return int(raw)
            except ValueError:
                raise ValueError(f"{_PREFIX}{name} must be an integer, got {raw!r}") from None

        def get_float(name: str) -> float | None:
            raw = env.get(_PREFIX + name)
            if raw is None:
                return None
            try:
                return float(raw)
            except ValueError:
                raise ValueError(f"{_PREFIX}{name} must be a number, got {raw!r}") from None

        def get_count(name: str) -> int:
            value = get_int(name, 0)
            if value < 0:
                raise ValueError(f"{_PREFIX}{name} must be 0 or more, got {value}")
            return value

        def get_bool(name: str, default: bool) -> bool:
            raw = env.get(_PREFIX + name)
            if raw is None:
                return default
            if raw.lower() in ("1", "true", "yes", "on"):
                return True
            if raw.lower() in ("0", "false", "no", "off"):
                return False
            raise ValueError(f"{_PREFIX}{name} must be true or false, got {raw!r}")

        def get_price(name: str) -> tuple[float, float] | None:
            raw = env.get(_PREFIX + name)
            if raw is None:
                return None
            parts = raw.split(",")
            try:
                values = [float(p) for p in parts]
            except ValueError:
                values = []
            if len(values) != 2 or min(values) < 0:
                raise ValueError(
                    f"{_PREFIX}{name} must be two non-negative numbers, 'input,output' "
                    f"in USD per million tokens, got {raw!r}"
                )
            return values[0], values[1]

        provider = get("PROVIDER", DEFAULT_PROVIDER)
        if provider not in _MODEL_DEFAULTS:
            raise ValueError(
                f"unknown provider {provider!r}; expected one of {list(_MODEL_DEFAULTS)}"
            )
        defaults = _MODEL_DEFAULTS[provider]
        if defaults is None:
            agent_model = env.get(_PREFIX + "AGENT_MODEL")
            if not agent_model:
                raise ValueError(f"the {provider} provider needs {_PREFIX}AGENT_MODEL")
            defaults = (agent_model, agent_model)
        agent_default, judge_default = defaults
        return cls(
            data_dir=Path(get("DATA_DIR", "data")),
            embed_model=get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            rerank_model=get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            chunk_size=get_int("CHUNK_SIZE", 512),
            chunk_overlap=get_int("CHUNK_OVERLAP", 64),
            provider=provider,
            agent_model=get("AGENT_MODEL", agent_default),
            judge_model=get("JUDGE_MODEL", judge_default),
            ollama_url=get("OLLAMA_URL", "http://localhost:11434"),
            ollama_num_ctx=get_int("OLLAMA_NUM_CTX", 16384),
            openai_url=env.get(_PREFIX + "OPENAI_URL"),
            agent_temperature=get_float("AGENT_TEMPERATURE"),
            agent_top_p=get_float("AGENT_TOP_P"),
            model_price=get_price("MODEL_PRICE"),
            cors_origins=tuple(o.strip() for o in get("CORS_ORIGINS", "").split(",") if o.strip()),
            proxy_hops=get_count("PROXY_HOPS"),
            rate_per_minute=get_count("RATE_PER_MINUTE"),
            rate_per_day=get_count("RATE_PER_DAY"),
            daily_questions=get_count("DAILY_QUESTIONS"),
            daily_usd=max(get_float("DAILY_USD") or 0.0, 0.0),
            allow_ingest=get_bool("ALLOW_INGEST", True),
            usage_log=env.get(_PREFIX + "USAGE_LOG") or None,
            max_iterations=get_int("MAX_ITERATIONS", 3),
            k_candidates=get_int("K_CANDIDATES", 20),
            k_final=get_int("K_FINAL", 5),
        )
