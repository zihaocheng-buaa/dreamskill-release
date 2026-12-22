"""One experiment definition and offline execution plan shared by CLI and Python."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import ConfigDict, Field, JsonValue, ValidationError, field_validator

from eval.types import DEFAULT_MAX_TURNS, FrozenModel, PathInput, ReasoningEffort

from .context import ContextBudget
from .discovery import CheckedMethod, check_method, validate_public_options, validation_errors
from .models import ModelSettings
from .selection import CheckedCase, Selection, select_cases


Inspection = Callable[[Path, dict[str, Any]], Awaitable[bool]]


class Models(FrozenModel):
    method: ModelSettings
    simulator: ModelSettings
    rubric_check: ModelSettings | None = Field(default=None, exclude_if=lambda value: value is None)
    rubric_check_reasoning_effort: ReasoningEffort | None = None
    rubric_check_max_tokens: Annotated[int, Field(ge=256)] | None = None
    rubric_check_retry_max_tokens: Annotated[int, Field(ge=256)] | None = None

    @field_validator("method")
    @classmethod
    def _method_sampling(cls, value: ModelSettings) -> ModelSettings:
        """Use one temperature for answers and every internal generation request."""
        defaults = {}
        if value.temperature is None:
            defaults["temperature"] = 0.0
        if "max_retries" not in value.model_fields_set:
            defaults["max_retries"] = 3
        return value.model_copy(update=defaults)

    def roles(self) -> dict[str, ModelSettings]:
        roles = {"method": self.method, "simulator": self.simulator}
        if self.rubric_check is not None:
            roles["rubric_check"] = self.rubric_check
        return roles


@dataclass(frozen=True)
class RunResult:
    """Sealed independent trajectories and the directory containing their evidence."""

    run_dir: Path
    status: str
    trajectories: tuple[dict[str, Any], ...]
    inspection: dict[str, str] | None

    @property
    def ok(self) -> bool:
        """True only when all scheduled trajectories and their scores completed."""
        return self.status == "completed"

    def to_dict(self) -> dict[str, Any]:
        """Return the same JSON-compatible summary as eval run."""
        return {
            "run_id": self.run_dir.name, "run_dir": str(self.run_dir), "status": self.status,
            "ok": self.ok, "trajectories": deepcopy(list(self.trajectories)), "inspection": deepcopy(self.inspection),
        }


class Experiment(FrozenModel):
    """Load a named dataset and method declarations without contacting a model."""

    model_config = ConfigDict(hide_input_in_errors=True, allow_inf_nan=False)

    dataset: Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")]
    dataset_dir: PathInput = Path("benchmark/data")
    output_dir: PathInput = Path("workspace/eval-runs")
    cases: Literal["flash-15", "all"] | Annotated[list[Selection], Field(min_length=1)] = "all"
    repeats: int = Field(default=1, ge=1)
    concurrency: int = Field(default=1, ge=1)
    parallel_tests: bool = Field(default=False, exclude_if=lambda x: not x)
    max_turns: int = Field(default=DEFAULT_MAX_TURNS, ge=1)
    models: Models
    methods: dict[Annotated[str, Field(pattern=r"^[a-zA-Z_][a-zA-Z_0-9]*$")], dict[str, JsonValue]] = Field(
        min_length=1, repr=False, exclude=True,
    )

    @classmethod
    def load(
        cls, path: str | Path, *, dataset_dir: str | Path | None = None, output_dir: str | Path | None = None,
        max_turns: int | None = None,
    ) -> Self:
        """Resolve YAML paths relative to the file and overrides relative to the working directory."""
        from dreamskill.config import DataError, _UniqueKeyLoader

        source = Path(path).resolve()
        try:
            raw = yaml.load(source.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
        except DataError as exc:
            reason = "duplicate YAML key" if str(exc).startswith("duplicate") else "invalid YAML key"
            raise ValueError(f"{source}: {reason}") from None
        except (OSError, ValueError, OverflowError, yaml.YAMLError) as exc:
            raise ValueError(f"cannot read YAML {source} ({type(exc).__name__})") from None
        if max_turns is not None and isinstance(raw, dict):
            raw["max_turns"] = max_turns
        try:
            config = cls.model_validate(raw)
        except ValidationError as exc:
            raise ValueError(f"{source}: {', '.join(validation_errors(exc))}") from None

        for role, model in config.models.roles().items():
            try:
                validate_public_options(model.model_dump(mode="json"))
            except ValueError:
                raise ValueError(f"models.{role}: invalid public model settings or api_key_env") from None

        if dataset_dir is None:
            if "dataset_dir" in raw:
                dataset_dir = source.parent / config.dataset_dir
            else:
                dataset_dir = os.environ.get("DREAMSKILL_EVAL_DATASET_DIR") or config.dataset_dir / config.dataset
        if output_dir is None:
            output_dir = source.parent / config.output_dir if "output_dir" in raw else config.output_dir
        resolved = {}
        for option, location in (("dataset_dir", dataset_dir), ("output_dir", output_dir)):
            if not str(location).strip() or ":/" in str(location):
                raise ValueError(f"{option} must be a local path")
            try:
                resolved[option] = Path(location).expanduser().resolve()
            except (OSError, RuntimeError, ValueError):
                raise ValueError(f"invalid {option}") from None
        return config.model_copy(update=resolved)

    def check(self) -> CheckResult:
        """Check all requested methods and cases, even if some methods are unavailable."""
        cases, errors = select_cases(self.dataset, self.dataset_dir, self.cases)
        method_only = {"context_window", "replay_safe_inference", "retry_timeout_seconds", "connect_timeout_seconds"}
        for role, settings in self.models.roles().items():
            if role != "method" and (fields := method_only.intersection(settings.model_dump())):
                errors.append(f"models.{role}: {', '.join(sorted(fields))} supported only for models.method")
        try:
            ContextBudget.load(self.models.method)
        except ValueError as exc:
            errors.append(f"models.method: {exc}")
        levels = {self.dataset_dir / f"L{case.level}" for case in cases}
        for parent in (self.output_dir, *self.output_dir.parents):
            if not parent.exists():
                continue
            if not parent.is_dir():
                errors.append(f"output_dir requires a directory at {parent}")
                break
            if any(parent.samefile(level) for level in levels):
                errors.append("output_dir must be outside the selected dataset levels")
                break
        methods = {name: check_method(name, params, model=self.models.method) for name, params in self.methods.items()}
        for name, method in methods.items():
            errors.extend(f"methods.{name}: {error}" for error in method.errors)
        if self.parallel_tests and any(
            method.entry != "dreamskill_eval.methods.dreamskill:Method" for method in methods.values()
        ):
            errors.append("parallel_tests requires the native DreamSkill adapter")
        paired = _paired_tests(methods, errors)
        public = self.model_dump(mode="json", exclude={"cases"})
        public["selection"] = self.cases if isinstance(self.cases, str) else "custom"
        return CheckResult(public, tuple(cases), methods, tuple(errors), paired)

    async def run(
        self, *, concurrency: int | None = None, first: bool = False,
        progress: Callable[[dict[str, Any]], None] | None = None,
        after_first: Inspection | None = None, resume: str | Path | None = None, auto_recover: bool = False,
    ) -> RunResult:
        """Run fresh trajectories or resume a compatible run directory. An async after_first must approve the sealed first row to continue."""
        from .runner import run_experiment

        limit = self.concurrency if concurrency is None else concurrency
        if type(limit) is not int or limit < 1:
            raise ValueError("concurrency must be a positive integer")
        if type(first) is not bool:
            raise ValueError("first must be a boolean")
        if type(auto_recover) is not bool:
            raise ValueError("auto_recover must be a boolean")
        if progress is not None and not callable(progress):
            raise ValueError("progress must be a callback")
        if after_first is not None and (first or not callable(after_first)):
            raise ValueError("after_first requires a callback and first=False")
        return await run_experiment(self.model_copy(deep=True), limit, first, progress, after_first, resume, auto_recover)


def _paired_tests(methods: dict[str, CheckedMethod], errors: list[str]) -> dict[str, str]:
    """Bind each Test-only retrieval control to a single matching Full configuration."""
    arms = {
        name: method.settings for name, method in methods.items()
        if method.entry == "dreamskill_eval.methods.dreamskill:Method"
        and not method.errors and method.settings is not None and method.settings.ablation
    }
    paired = {}
    for name, options in arms.items():
        if options.ablation.variant != "bm25":
            continue
        sources = [
            key for key, source in arms.items() if source.ablation.variant == "full"
            and source.model_dump(exclude={"ablation"}) == options.model_dump(exclude={"ablation"})
        ]
        if len(sources) != 1:
            errors.append(f"methods.{name}: paired BM25 requires exactly one matching Full method")
        else:
            paired[name] = sources[0]
    return paired


@dataclass(frozen=True)
class CheckResult:
    config: dict[str, Any]
    cases: tuple[CheckedCase, ...]
    methods: dict[str, CheckedMethod]
    errors: tuple[str, ...]
    paired_tests: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        """Report planned work for all requested methods, independent of availability."""
        repeats = self.config["repeats"]
        learning = sum(len(case.learning_session_ids) for case in self.cases)
        terminal = sum(len(case.terminal_session_ids) for case in self.cases)
        counts = {
            "trajectories": len(self.cases) * repeats,
            "learning": learning * repeats,
            "terminal": terminal * repeats,
            "interactions": (learning + terminal) * repeats,
        }
        planned = {name: counts.copy() for name in self.methods}
        for name in self.paired_tests:
            planned[name].update(learning=0, interactions=counts["terminal"], reused_learning=counts["learning"])
        levels = sorted({case.level for case in self.cases})
        return {
            **deepcopy(self.config),
            "ok": self.ok,
            "errors": list(self.errors),
            "method_count": len(self.methods),
            "cases": [
                {
                    "level": case.level, "user_id": case.user_id,
                    "learning_session_ids": list(case.learning_session_ids),
                    "terminal_session_ids": list(case.terminal_session_ids),
                    "subset": case.subset,
                }
                for case in self.cases
            ],
            "terminals_by_level": {
                f"L{level}": sum(len(c.terminal_session_ids) for c in self.cases if c.level == level)
                for level in levels
            },
            "authorization_terminals": sum(c.authorization_terminals for c in self.cases) if self.cases else None,
            "methods": {
                name: {
                    "entry": method.entry,
                    "version": method.version,
                    "settings": method.settings.model_dump(mode="json") if method.settings is not None else None,
                    "requires": list(method.requires),
                    "available": not method.errors,
                    "errors": list(method.errors),
                    "planned": planned[name] if self.cases else None,
                    **({"learning_source": self.paired_tests[name]} if name in self.paired_tests else {}),
                }
                for name, method in self.methods.items()
            },
            "total": {
                key: sum(item[key] for item in planned.values()) for key in counts
            } if self.cases else None,
        }
