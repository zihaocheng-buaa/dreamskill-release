"""Trusted trajectory evidence and sealed experiment provenance."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextvars import ContextVar
from copy import deepcopy
from hashlib import sha256
from importlib import metadata
import inspect
import json
from pathlib import Path
import platform
import traceback
from typing import Any

import eval
from eval.recorder import utc_timestamp, write_json

from .experiment import CheckResult


class ProtocolError(RuntimeError):
    """A fixed diagnostic from the runner, safe to include in a sealed run."""


def provenance(plan: CheckResult) -> dict[str, Any]:
    """Identify installed code even for editable packages and uncommitted builds."""
    sources = {}
    for package in (Path(__file__).parent, Path(eval.__file__).parent, Path(__file__).parents[1] / "dreamskill"):
        digest = sha256()
        for path in sorted(package.rglob("*.py")):
            digest.update(path.relative_to(package).as_posix().encode() + b"\0")
            digest.update(sha256(path.read_bytes()).digest())
        sources[package.name] = digest.hexdigest()
    methods = {}
    for name, method in plan.methods.items():
        module = inspect.getmodule(method.implementation)
        source = getattr(module, "__file__", None)
        methods[name] = sha256(Path(source).read_bytes()).hexdigest() if source and Path(source).is_file() else None
    return {
        "python": platform.python_version(), "source_sha256": sources, "method_module_sha256": methods,
        "packages": {dist.name: dist.version for dist in metadata.distributions() if dist.name},
    }


class Journal:
    """Write event references, method decisions and accounting separately from method storage."""

    def __init__(
        self, root: Path, row: dict[str, Any], progress: Callable | None, secrets: tuple[str, ...],
        *, auto_recover: bool = False,
    ) -> None:
        self.root = root
        self.row = row
        self.directory = root / row["directory"]
        self.progress = progress
        self.secrets = sorted(set(secrets), key=len, reverse=True)
        self._refs: set[str] = set()
        self.stage = "initialize"
        self.phase = "learning"
        self.session_id = None
        self.turn = None
        self._failures: list[BaseException] = []
        self.active = ContextVar("active_journal", default=self)
        self.callback = ContextVar("method_callback", default=None)
        self._last_call = ContextVar("last_model_call", default=None)
        self.cancelled = False
        self.auto_recover = auto_recover
        self.latest: dict | None = None

    def location(self) -> dict[str, Any]:
        return {"stage": self.stage, "phase": self.phase, "session_id": self.session_id, "turn": self.turn}

    def notify(self) -> None:
        """Send detached progress to the observer, never to a method."""
        if self.progress is not None:
            row = self.row
            reused = row.get("reused_learning", 0)
            self.progress({
                "run_dir": str(self.root), "method": row["method"], "level": row["level"],
                "user_id": row["user_id"], "repeat": row["repeat"], "status": row["status"],
                "completed": max(0, len(row["completed"]) - reused),
                "unexecuted": len(row["unexecuted"]) - max(0, reused - len(row["completed"])),
                "errors": deepcopy(row["errors"]), **self.location(),
                **({"recovery": deepcopy(row["recovery"])} if "recovery" in row else {}),
            })

    def fail(self, exc: BaseException) -> None:
        """Keep the public error summary separate from local debugging details."""
        if any(exc is seen for seen in self._failures):
            return
        self._failures.append(exc)
        if isinstance(exc, asyncio.CancelledError):
            self.cancelled = True
        error = {**self.location(), "type": type(exc).__name__}
        if isinstance(exc, ProtocolError):
            error["reason"] = str(exc)
        if exc.__cause__ is not None:
            error["cause"] = type(exc.__cause__).__name__
        self.row["errors"].append(error)
        if (self.directory / "failures.jsonl").is_file():
            details = {
                **error, "at": utc_timestamp(), "last_call": self._recent_call(self.location()),
                "message": str(exc), "traceback": "".join(traceback.format_exception(exc)),
            }
            try:
                self._append("failures", self.public(details))
            except OSError as problem:
                error["diagnostic_write_error"] = type(problem).__name__

    def _append(self, name: str, value: dict) -> None:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False)
        with (self.directory / f"{name}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")

    def _pending(self, data: dict) -> Path:
        return self.directory / f"pending-{data['call_id']}-{data['attempt']}.json"

    def begin(self, data: dict) -> None:
        """Fail closed on process death between dispatch and journalling a known outcome."""
        write_json(self._pending(data), data)

    def call(self, data: dict) -> None:
        self._append("calls", data)
        self.active.get().latest = data
        self._last_call.set({key: data[key] for key in ("call_id", "attempt", "role", "session_id", "turn")})

    def _recent_call(self, location: dict) -> dict | None:
        call = self._last_call.get()
        if call and (call["session_id"], call["turn"]) == (location["session_id"], location["turn"]):
            return call
        return None

    def trace(self, data: dict) -> None:
        location = self.callback.get() or self.active.get().location()
        self._append("model_io", self.public({"stage": location["stage"], **data}))
        if self.auto_recover and not data["outcome_unknown"]:
            self._pending(data).unlink()
            if data["status"] == "succeeded" and data["attempt"] > 1 and data["bucket"] != "environment":
                for attempt in range(1, data["attempt"]):
                    self._pending({**data, "attempt": attempt}).unlink(missing_ok=True)

    def event(self, data: dict) -> None:
        self._refs.update((data["ref"], data["person_ref"], data["session_ref"]))
        event = dict(data)
        for key in ("arguments", "content", "name", "call_id"):
            if key in data:
                event[key] = self.public(data[key])
        self._append("events", {**self.location(), "data": event, "at": utc_timestamp()})

    def decision(self, data: dict) -> None:
        location = self.callback.get() or self.location()
        self._refs.add(data["ref"])
        decision = {**data, "kind": self.public(data["kind"]), "data": self.public(data["data"])}
        self._append("decisions", {
            **location, "data": decision, "at": utc_timestamp(), "last_call": self._recent_call(location),
        })

    def version(self, **data: Any) -> None:
        if "person_ref" in data:
            self._refs.add(data["person_ref"])
        if "receipt" in data:
            receipt = data["receipt"]
            data["receipt"] = {
                key: value if key == "decision" else self.public(value) for key, value in receipt.items()
            }
        for key in ("version", "before"):
            if key in data:
                data[key] = self.public(data[key])
        self._append("versions", {**self.location(), "data": data, "at": utc_timestamp()})

    def public(self, value: Any) -> Any:
        """Keep known credentials out of adapter-supplied evidence and version identifiers."""
        if isinstance(value, str) and value not in self._refs:
            for secret in self.secrets:
                value = value.replace(secret, "[REDACTED]")
        elif isinstance(value, dict):
            result = {}
            for key, item in value.items():
                name = self.public(key)
                if name != key:
                    base, suffix = name, 2
                    while name in value or name in result:
                        name = f"{base}#{suffix}"
                        suffix += 1
                result[name] = self.public(item)
            return result
        elif isinstance(value, (list, tuple)):
            return [self.public(v) for v in value]
        return value
