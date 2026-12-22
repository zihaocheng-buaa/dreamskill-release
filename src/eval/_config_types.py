"""Shared model configuration and scalar types for evaluation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any, Literal, cast
from urllib.parse import urlsplit

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, model_validator

EvalLevel = Literal[1, 2, 3]
SUPPORTED_LEVELS: frozenset[int] = frozenset({1, 2, 3})

Phase = Literal["learning", "terminal"]
StopReason = Literal["user_stopped", "max_turns_reached", "system_error", "simulator_error"]
RunStatus = Literal["running", "completed", "completed_with_errors", "partial", "failed"]
ScoreStatus = Literal["completed", "completed_with_errors", "failed"]
SliceScoreStatus = Literal["scored", "unscorable"]
SessionOutcome = Literal["passed", "early_stop_fail", "max_turns_fail", "system_error", "unscorable"]
UsageStatus = Literal["none", "complete", "partial", "unknown"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high"]
SessionKind = Literal["teach_or_evolve", "reuse", "one_time_only", "ordinary"]
TerminalSessionKind = Literal["reuse"]
TERMINAL_SESSION_KINDS: tuple[TerminalSessionKind, ...] = ("reuse",)


class EvalError(Exception):
    """Base exception for all evaluation environment errors."""


class EvalConfigError(EvalError, ValueError):
    """Invalid RunConfig, dataset contract/version error, missing credentials, or bad output_dir."""


def validate_level(level: int) -> EvalLevel:
    if type(level) is not int or level not in SUPPORTED_LEVELS:
        raise EvalConfigError(f"invalid evaluation level {level!r}; supported: {sorted(SUPPORTED_LEVELS)}")
    return cast(EvalLevel, level)


RunLevel = Annotated[EvalLevel, BeforeValidator(validate_level)]
DatasetLevel = Annotated[RunLevel | None, Field(exclude_if=lambda value: value is None)]


class EvalOrderError(EvalError, RuntimeError):
    """Invalid phase, session, or user call ordering."""


class EvalTurnError(EvalError, ValueError):
    """Invalid, duplicate, stale, or unexpected TurnInput passed to EvalEnv.step."""


class EvalStateError(EvalError, RuntimeError):
    """Operation attempted on an already-closed EvalEnv instance."""


def _non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must contain non-whitespace text")
    return value


def _coerce_path(value: Any) -> Any:
    if isinstance(value, Path):
        return value
    if isinstance(value, str) and value.strip():
        return Path(value)
    return value


def _coerce_positive_float(value: Any) -> Any:
    if type(value) is int:
        return float(value)
    return value


def _coerce_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(value)
    return value


def _coerce_user_ids(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return value


def _validate_http_base_url(value: str) -> str:
    trimmed = value.strip()
    if not trimmed:
        raise ValueError("base_url must not be blank")
    parsed = urlsplit(trimmed)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("base_url must be an HTTP(S) URL without embedded credentials, query, or fragment")
    return trimmed.rstrip("/")


NonEmptyText = Annotated[str, Field(min_length=1), AfterValidator(_non_blank)]
UserId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", max_length=128)]
PathInput = Annotated[Path, BeforeValidator(_coerce_path)]
PositiveFloat = Annotated[float, BeforeValidator(_coerce_positive_float), Field(gt=0)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class ModelConfig(FrozenModel):
    """Configuration for an OpenAI-compatible model endpoint (simulator or judge)."""

    model: NonEmptyText
    base_url: str | None = None
    api_key_env: NonEmptyText = "OPENAI_API_KEY"
    reasoning_effort: ReasoningEffort | None = None
    timeout_seconds: PositiveFloat = 120.0
    max_completion_tokens: Annotated[int, Field(ge=256)] | None = 12000
    max_retries: Annotated[int, Field(ge=0, le=3)] = 2
    concurrency: Annotated[int, Field(ge=1)] = 4
    stream: bool = False
    trust_env: bool = Field(default=True, exclude_if=lambda value: value)
    loopback_attempt_headers: bool = Field(default=False, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _validate_url(self) -> "ModelConfig":
        if self.base_url is not None:
            object.__setattr__(self, "base_url", _validate_http_base_url(self.base_url))
        if self.loopback_attempt_headers and (
            self.trust_env or self.base_url is None or urlsplit(self.base_url).hostname != "127.0.0.1"
        ):
            raise ValueError("loopback_attempt_headers requires trust_env=false and an explicit 127.0.0.1 base_url")
        return self

    def token_limit_param(self) -> Literal["max_completion_tokens", "max_tokens"]:
        """Return the Chat Completions output-token limit parameter accepted by this model family."""
        name = self.model.rsplit("/", 1)[-1].casefold()
        if name.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-")):
            return "max_completion_tokens"
        return "max_tokens"

    def resolve_endpoint(self) -> tuple[str, str]:
        """Resolve and validate (base_url, api_key) from config and environment variables."""
        raw_base_url = self.base_url if self.base_url is not None else os.environ.get("OPENAI_BASE_URL", "")
        if not raw_base_url or not raw_base_url.strip():
            raise EvalConfigError(
                f"missing base_url for model {self.model!r}: set ModelConfig.base_url or OPENAI_BASE_URL"
            )
        try:
            resolved_url = _validate_http_base_url(raw_base_url)
        except ValueError as exc:
            raise EvalConfigError(f"invalid base_url for model {self.model!r}: {exc}") from exc

        api_key = os.environ.get(self.api_key_env, "")
        if not api_key.strip():
            raise EvalConfigError(
                f"missing credential environment variable {self.api_key_env!r} for model {self.model!r}"
            )
        return resolved_url, api_key
