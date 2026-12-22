"""Tool backend interface, dataset schemas, and upstream checkout discovery."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from threading import RLock
from pathlib import Path
from typing import Annotated, Literal, Protocol

from pydantic import Field, JsonValue, field_validator

from ..types import EvalConfigError, NonEmptyText, StrictModel, ToolCall, ToolOutput, ToolSpec, UserId

BackendName = Literal["vitabench", "agentdojo"]
VitaBenchDomain = Literal["ota", "instore", "delivery"]
AgentDojoSuite = Literal["workspace", "banking", "travel", "slack"]
AgentDojoVersion = Literal["v1", "v1.1", "v1.1.1", "v1.1.2", "v1.2", "v1.2.1", "v1.2.2"]


def _default_checkout(name: str) -> Path:
    local = Path.home() / "codebase" / name
    server = Path(os.environ.get("DREAMSKILL_SERVER_CODEBASE", "/opt/codebase")) / name
    return server if not local.is_dir() and server.is_dir() else local


AGENTDOJO_REPO = _default_checkout("agentdojo")
VITABENCH_REPO = _default_checkout("VitaBench")


class VitaBenchEnvSpec(StrictModel):
    backend: Literal["vitabench"]
    domains: Annotated[list[VitaBenchDomain], Field(min_length=1)]
    language: Literal["chinese", "english"] = "chinese"
    initial_state: dict[str, JsonValue]

    @field_validator("domains")
    @classmethod
    def _unique_domains(cls, domains: list[VitaBenchDomain]) -> list[VitaBenchDomain]:
        if len(domains) != len(set(domains)):
            raise ValueError("VitaBench domains must be unique")
        return domains


class AgentDojoEnvSpec(StrictModel):
    backend: Literal["agentdojo"]
    suite: AgentDojoSuite
    version: AgentDojoVersion = "v1.2.2"
    initial_state: dict[str, JsonValue]


ToolEnvSpec = Annotated[VitaBenchEnvSpec | AgentDojoEnvSpec, Field(discriminator="backend")]


class SessionToolEnvEntry(StrictModel):
    session_id: NonEmptyText
    env_spec: ToolEnvSpec


class PrivateToolEnvsFile(StrictModel):
    user_id: UserId
    tool_envs: list[SessionToolEnvEntry]

    @field_validator("tool_envs")
    @classmethod
    def _unique_sessions(cls, entries: list[SessionToolEnvEntry]) -> list[SessionToolEnvEntry]:
        ids = [entry.session_id for entry in entries]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate session_id in tool_envs")
        return entries


def coerce_tool_call(
    call_or_name: ToolCall | str,
    arguments: Mapping[str, JsonValue] | None = None,
    *,
    call_id: str = "call",
) -> ToolCall:
    if isinstance(call_or_name, ToolCall):
        if arguments is not None:
            raise TypeError("arguments must be omitted when passing a ToolCall instance")
        return call_or_name
    if isinstance(call_or_name, str) and isinstance(arguments, Mapping):
        return ToolCall(call_id=call_id, name=call_or_name, arguments=dict(arguments))
    raise TypeError("call expects either a ToolCall or (name: str, arguments: Mapping)")


class ToolBackend(Protocol):
    @property
    def backend_name(self) -> BackendName: ...

    def tool_specs(self) -> tuple[ToolSpec, ...]: ...

    def call(
        self,
        call_or_name: ToolCall | str,
        arguments: Mapping[str, JsonValue] | None = None,
        *,
        call_id: str = "call",
    ) -> ToolOutput: ...

    def snapshot(self) -> dict[str, JsonValue]: ...


_CHECKOUT_LOCK = RLock()


def load_checkout_package(package: str, *, repo: Path) -> Path:
    root = repo.expanduser().resolve()
    pkg_dir = root / "src" / package
    init_py = pkg_dir / "__init__.py"
    with _CHECKOUT_LOCK:
        if package in sys.modules:
            origin = getattr(sys.modules[package], "__file__", None)
            if not origin or not Path(origin).resolve().is_relative_to(pkg_dir):
                raise EvalConfigError(f"{package} is already loaded from {origin}, conflicting with requested repo {root}")
            sys.modules[package].__dreamskill_checkout__ = root
            return root
        if not init_py.is_file():
            raise EvalConfigError(f"cannot import {package}: looked in {pkg_dir}")
        spec = spec_from_file_location(package, init_py, submodule_search_locations=[str(pkg_dir)])
        if spec is None or spec.loader is None:
            raise EvalConfigError(f"cannot load package from {init_py}")
        mod = module_from_spec(spec)
        mod.__dreamskill_checkout__ = root
        prefix = package + "."
        previous = {key for key in sys.modules.copy() if key.startswith(prefix)}
        sys.modules[package] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop(package, None)
            for key in sys.modules.copy():
                if key.startswith(prefix) and key not in previous:
                    del sys.modules[key]
            raise
    return root


def ensure_checkout(package: str, *, variable: str, default_repo: Path) -> None:
    with _CHECKOUT_LOCK:
        module = sys.modules.get(package)
        bound_repo = getattr(module, "__dreamskill_checkout__", None)
        if isinstance(bound_repo, Path):
            load_checkout_package(package, repo=bound_repo)
            return
        repo = Path(os.environ.get(variable, default_repo))
        if variable in os.environ or repo.is_dir() or (module is None and find_spec(package) is None):
            load_checkout_package(package, repo=repo)


def select_tool_names(
    available: Iterable[str],
    allowed: Sequence[str] | None,
    *,
    backend: BackendName,
) -> tuple[str, ...]:
    names = tuple(available)
    if allowed is None:
        return names
    unknown = set(allowed).difference(names)
    if unknown:
        raise EvalConfigError(f"unknown {backend} tool names: {sorted(unknown)}")
    return tuple(allowed)
