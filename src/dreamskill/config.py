"""Unified Spec #60 YAML configuration, 4-role field inheritance, and credential resolution."""

from collections.abc import Iterable, Mapping, Sequence
import os
from pathlib import Path
import sys
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit

import yaml
from pydantic import AfterValidator, BeforeValidator, Field, ValidationError, field_validator, model_validator

from dreamskill.contracts.conversation import Contract, NonnegativeInt


class DataError(ValueError):
    """An invalid input, configuration, storage state, or archive record."""


RoleName = Literal["learner", "skill_selector", "responder", "response_judge"]
ROLE_NAMES: tuple[RoleName, ...] = ("learner", "skill_selector", "responder", "response_judge")
STRUCTURED_ROLES: frozenset[RoleName] = frozenset({"learner", "skill_selector", "response_judge"})
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high"]
OutputMode = Literal["native", "tool"]
DecisionMode = Literal["joint", "split", "workflow", "joint_history", "joint_history_compare"]
JOINT_HISTORY_MODES = ("joint_history", "joint_history_compare")

_REASONING_EFFORTS: frozenset[str] = frozenset({"none", "minimal", "low", "medium", "high"})
_OUTPUT_MODES: frozenset[str] = frozenset({"native", "tool"})
_NULLABLE_ROLE_FIELDS: frozenset[str] = frozenset({"temperature", "reasoning_effort"})


def _non_blank_str(value: Any) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError("value must be a nonempty string")
    return value


def _strict_bool(value: Any) -> bool:
    if type(value) is not bool:
        raise ValueError("value must be a strict boolean")
    return value


def _positive_seconds(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= sys.float_info.max:
        raise ValueError("timeout_seconds must be a positive finite number")
    return float(value)


def _temperature(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 2:
        raise ValueError("temperature must be a finite number in [0, 2] or null")
    return float(value)


def _reasoning_effort(value: Any) -> ReasoningEffort | None:
    if value is None:
        return None
    if type(value) is not str or value not in _REASONING_EFFORTS:
        raise ValueError("reasoning_effort must be one of none/minimal/low/medium/high or null")
    return value  # type: ignore[return-value]


def _output_mode(value: Any) -> OutputMode:
    if type(value) is not str or value not in _OUTPUT_MODES:
        raise ValueError("output_mode must be 'native' or 'tool'")
    return value  # type: ignore[return-value]


def _base_url(value: Any) -> str:
    if type(value) is not str or not value.strip() or any(ch.isspace() for ch in value):
        raise ValueError("base_url must be an HTTP(S) URL without whitespace")
    if "?" in value or "#" in value:
        raise ValueError("base_url must be an HTTP(S) URL without credentials, query or fragment")
    url = urlsplit(value)
    try:
        _ = url.port
    except ValueError as exc:
        raise ValueError("base_url has an invalid port") from exc
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
    ):
        raise ValueError("base_url must be an HTTP(S) URL without credentials, query or fragment")
    return value.rstrip("/")


def _workspace_path(value: Any) -> Path:
    if isinstance(value, Path):
        if not str(value).strip():
            raise ValueError("workspace must be a nonempty path")
        return value
    if type(value) is not str or not value.strip():
        raise ValueError("workspace must be a nonempty path string")
    return Path(value)


def _reject_nulls(data: Any, *, nullable: frozenset[str] = frozenset()) -> Any:
    if isinstance(data, Mapping):
        for key, value in data.items():
            if value is None and key not in nullable:
                raise ValueError(f"{key} cannot be null")
    return data


StrictIdentifier = Annotated[str, BeforeValidator(_non_blank_str)]
StrictBool = Annotated[bool, BeforeValidator(_strict_bool)]
PositiveInt = Annotated[int, Field(strict=True, ge=1)]
PositiveSeconds = Annotated[float, BeforeValidator(_positive_seconds)]
EnvVarName = Annotated[str, Field(strict=True, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
ApiBaseURL = Annotated[str, BeforeValidator(_base_url)]
OptionalTemperature = Annotated[float | None, BeforeValidator(_temperature)]
OptionalReasoningEffort = Annotated[ReasoningEffort | None, BeforeValidator(_reasoning_effort)]
StrictOutputMode = Annotated[OutputMode, BeforeValidator(_output_mode)]
WorkspacePath = Annotated[Path, BeforeValidator(_workspace_path)]


class _BaseRoleFields(Contract):
    base_url: ApiBaseURL | None = None
    api_key_env: EnvVarName | None = None
    model: StrictIdentifier | None = None
    temperature: OptionalTemperature = None
    reasoning_effort: OptionalReasoningEffort = None
    stream: StrictBool | None = None
    timeout_seconds: PositiveSeconds | None = None
    max_retries: NonnegativeInt | None = None
    max_repair_attempts: NonnegativeInt | None = None

    @model_validator(mode="before")
    @classmethod
    def check_null_overrides(cls, data: Any) -> Any:
        return _reject_nulls(data, nullable=_NULLABLE_ROLE_FIELDS)


class RoleDefaults(_BaseRoleFields):
    """Shared role defaults; output_mode is distributed only to structured roles."""

    output_mode: StrictOutputMode | None = None


class RoleOverride(RoleDefaults):
    """Per-role field overrides for structured roles (learner, skill_selector, response_judge)."""


class ResponderOverride(_BaseRoleFields):
    """Per-role field overrides for the text responder; output_mode is forbidden."""


class RolesConfig(Contract):
    learner: RoleOverride = Field(default_factory=RoleOverride)
    skill_selector: RoleOverride = Field(default_factory=RoleOverride)
    responder: ResponderOverride = Field(default_factory=ResponderOverride)
    response_judge: RoleOverride = Field(default_factory=RoleOverride)

    @model_validator(mode="before")
    @classmethod
    def check_nulls(cls, data: Any) -> Any:
        return _reject_nulls(data)


class VerificationConfig(Contract):
    enabled: StrictBool = True
    concurrency: PositiveInt = 3
    repeats: PositiveInt = 3
    max_candidate_rounds: Annotated[int, Field(strict=True, ge=1, le=2)] = 2

    @model_validator(mode="before")
    @classmethod
    def check_nulls(cls, data: Any) -> Any:
        return _reject_nulls(data)


class RoleConfig(Contract):
    """Effective non-secret runtime configuration resolved for one model role."""

    role: RoleName
    base_url: ApiBaseURL
    api_key_env: EnvVarName = "OPENAI_API_KEY"
    model: StrictIdentifier
    temperature: OptionalTemperature = None
    reasoning_effort: OptionalReasoningEffort = None
    stream: StrictBool = False
    output_mode: StrictOutputMode | None = None
    timeout_seconds: PositiveSeconds = 600.0
    max_retries: NonnegativeInt = 2
    max_repair_attempts: NonnegativeInt = 3

    @model_validator(mode="after")
    def check_role_mode(self) -> Self:
        if self.role == "responder" and self.output_mode is not None:
            raise ValueError("responder role cannot specify output_mode")
        if self.role != "responder" and self.output_mode is None:
            raise ValueError(f"structured role {self.role!r} requires output_mode")
        return self

    def read_api_key(self, *, env: Mapping[str, str] | None = None) -> str:
        return resolve_credential(self, env=env)


class AppConfig(Contract):
    workspace: WorkspacePath = Path("workspace")
    decision_mode: DecisionMode = "joint"
    defaults: RoleDefaults = Field(default_factory=RoleDefaults)
    roles: RolesConfig = Field(default_factory=RolesConfig)
    verification: VerificationConfig = Field(default_factory=VerificationConfig)

    @model_validator(mode="before")
    @classmethod
    def check_nulls(cls, data: Any) -> Any:
        return _reject_nulls(data)

    @property
    def libraries_dir(self) -> Path:
        return self.workspace / "libraries"

    @property
    def runs_dir(self) -> Path:
        return self.workspace / "runs"

    def resolve_role(self, role: RoleName) -> RoleConfig:
        if role not in ROLE_NAMES:
            raise DataError(f"unknown model role: {role!r}")
        override = getattr(self.roles, role)
        defaults = self.defaults

        def pick(field: str, fallback: Any = None) -> Any:
            if field in override.model_fields_set:
                return getattr(override, field)
            if field in defaults.model_fields_set:
                return getattr(defaults, field)
            return fallback

        base_url = pick("base_url")
        model = pick("model")
        missing = [name for name, val in (("base_url", base_url), ("model", model)) if val is None]
        if missing:
            raise DataError(f"role {role!r} requires complete model configuration (missing: {', '.join(missing)})")

        output_mode = None if role == "responder" else pick("output_mode", "native")
        try:
            return RoleConfig(
                role=role,
                base_url=base_url,
                api_key_env=pick("api_key_env", "OPENAI_API_KEY"),
                model=model,
                temperature=pick("temperature", None),
                reasoning_effort=pick("reasoning_effort", None),
                stream=pick("stream", False),
                output_mode=output_mode,
                timeout_seconds=pick("timeout_seconds", 600.0),
                max_retries=pick("max_retries", 2),
                max_repair_attempts=pick("max_repair_attempts", 3),
            )
        except ValidationError as exc:
            raise DataError(f"role {role!r} configuration: {exc}") from exc

    def resolve_roles(self, roles: Sequence[RoleName] | None = None) -> dict[RoleName, RoleConfig]:
        selected = ROLE_NAMES if roles is None else tuple(roles)
        return {role: self.resolve_role(role) for role in selected}

    def configured_api_key_envs(self) -> tuple[str, ...]:
        default_env = self.defaults.api_key_env or "OPENAI_API_KEY"
        names = [getattr(self.roles, role).api_key_env or default_env for role in ROLE_NAMES]
        return tuple(dict.fromkeys(names))


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise DataError(f"YAML mapping keys must be strings at line {key_node.start_mark.line + 1}")
            if key in mapping:
                raise DataError(f"duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}")
            mapping[key] = self.construct_object(value_node, deep=deep)
        return mapping


def load_config(path: str | Path) -> AppConfig:
    """Load and validate unified YAML config, resolving workspace relative to the YAML file."""
    resolved = Path(path).resolve()
    try:
        raw = yaml.load(resolved.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
        if not isinstance(raw, dict):
            raise DataError("YAML root must be a mapping")
        config = AppConfig.model_validate(raw)
        workspace = (resolved.parent / config.workspace).resolve()
        return config.model_copy(update={"workspace": workspace})
    except (OSError, ValueError, OverflowError, yaml.YAMLError) as exc:
        raise DataError(f"configuration {resolved}: {exc}") from exc


def resolve_credential(role_config: RoleConfig, *, env: Mapping[str, str] | None = None) -> str:
    """Read the API key referenced by a role's api_key_env; never called by init or read-only APIs."""
    source = os.environ if env is None else env
    key = source.get(role_config.api_key_env, "")
    if not isinstance(key, str) or not key.strip():
        raise DataError(f"missing credential environment variable for role {role_config.role!r}: {role_config.api_key_env}")
    return key


def collect_secrets(
    role_configs: Iterable[RoleConfig] = (),
    *,
    api_key_envs: Iterable[str] = (),
    env: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Collect all non-empty secret values configured across roles for archive redaction."""
    source = os.environ if env is None else env
    env_names = list(dict.fromkeys([*(cfg.api_key_env for cfg in role_configs), *api_key_envs]))
    secrets: list[str] = []
    for name in env_names:
        val = source.get(name, "")
        if isinstance(val, str) and val.strip():
            secrets.append(val)
    return tuple(dict.fromkeys(secrets))
