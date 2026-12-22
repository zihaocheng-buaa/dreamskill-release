"""External interactive baseline adapters (AutoSkill and SkillOpt) implementing InteractiveSystem."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from functools import partial
import hashlib
import importlib
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import concurrent.futures
import httpx
from openai import APIError, APITimeoutError, AsyncOpenAI, DefaultAsyncHttpxClient

from dreamskill import ToolExecutor
from dreamskill.config import AppConfig, DataError, RoleConfig
from dreamskill.runtime.openai_adapter import _extract_error_response_usage
from dreamskill.storage.runs import redact, timestamp

from ._tool_chat import (
    PassthroughToolError,
    ToolRound,
    format_tool_trace,
    run_tool_chat,
    sanitize_call_log_record,
    sanitize_tool_trace,
)
from .client import TokenUsage, collect_stream_completion, usage_from_openai_dict
from .data import Message, read_json, require, write_json
from .interactive_systems import (
    LearnRecord,
    RespondFailure,
    TurnReply,
    UNIFIED_RESPONDER_BASE_PROMPT,
)
from .systems import Snapshot

DEFAULT_AUTOSKILL_REPO = Path.home() / "codebase" / "AutoSkill"
DEFAULT_SKILLOPT_REPO = Path.home() / "codebase" / "SkillOpt"

_IMPORT_LOCK = threading.Lock()
_SKILLOPT_PROMPTS_LOCAL = threading.local()
_SKILLOPT_ACTIVE_PROMPTS: list[str] = []
_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")

_SKILLOPT_BASE_NEGATIVE_FEEDBACK: tuple[str, ...] = (
    "still broken",
    "still not",
    "still wrong",
    "doesn't work",
    "does not work",
    "not working",
    "that's wrong",
    "thats wrong",
    "incorrect",
    "wrong",
    "no,",
    "nope",
    "fix it",
    "didn't",
    "did not",
    "broken",
    "error again",
    "still failing",
    "still fails",
    "not fixed",
    "revert",
    "undo",
)
_SKILLOPT_BASE_POSITIVE_FEEDBACK: tuple[str, ...] = (
    "thanks",
    "thank you",
    "perfect",
    "great",
    "works now",
    "fixed",
    "that works",
    "lgtm",
    "looks good",
    "nice",
    "awesome",
    "correct",
)


def _ensure_skillopt_prompt_isolation() -> None:
    """Install an isolated overrides_path hook on skillopt_sleep.prompts once."""
    from skillopt_sleep import prompts as prompt_registry

    with _IMPORT_LOCK:
        if getattr(prompt_registry.overrides_path, "_dreamskill_isolated", False):
            return
        orig_overrides_path = prompt_registry.overrides_path

        def _isolated_overrides_path() -> str:
            override = getattr(_SKILLOPT_PROMPTS_LOCAL, "prompts_path", None)
            if override:
                return str(override)
            with _IMPORT_LOCK:
                if _SKILLOPT_ACTIVE_PROMPTS:
                    return _SKILLOPT_ACTIVE_PROMPTS[-1]
            return orig_overrides_path()

        setattr(_isolated_overrides_path, "_dreamskill_isolated", True)
        prompt_registry.overrides_path = _isolated_overrides_path


@contextmanager
def _bind_skillopt_prompts_path(prompts_path: str | Path):
    path_str = str(prompts_path)
    prev = getattr(_SKILLOPT_PROMPTS_LOCAL, "prompts_path", None)
    _SKILLOPT_PROMPTS_LOCAL.prompts_path = path_str
    with _IMPORT_LOCK:
        _SKILLOPT_ACTIVE_PROMPTS.append(path_str)
    try:
        yield
    finally:
        with _IMPORT_LOCK:
            for idx in range(len(_SKILLOPT_ACTIVE_PROMPTS) - 1, -1, -1):
                if _SKILLOPT_ACTIVE_PROMPTS[idx] == path_str:
                    _SKILLOPT_ACTIVE_PROMPTS.pop(idx)
                    break
        _SKILLOPT_PROMPTS_LOCAL.prompts_path = prev


def _safe_name(value: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", str(value or "").strip()).strip("._")
    return cleaned or "item"


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _resolve_repo_path(
    explicit: Path | None,
    *,
    env_var: str,
    sibling_dirname: str,
    fallback: Path,
    package_name: str,
) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    else:
        env_val = os.environ.get(env_var, "").strip()
        if env_val:
            candidates.append(Path(env_val))
        else:
            repo_parent = Path(__file__).resolve().parents[2] / sibling_dirname
            candidates.append(repo_parent)
            candidates.append(fallback)

    checked: list[str] = []
    for cand in candidates:
        resolved = cand.expanduser().resolve()
        checked.append(str(resolved))
        if (resolved / package_name).is_dir():
            return resolved

    raise DataError(
        f"external baseline package {package_name!r} not found (checked: {', '.join(checked)}); "
        f"pass repo_path or set {env_var}"
    )


def _import_external_package(repo_path: Path, package_name: str):
    resolved = repo_path.resolve()
    pkg_dir = (resolved / package_name).resolve()
    if not pkg_dir.is_dir():
        raise DataError(f"missing package directory {pkg_dir}")

    with _IMPORT_LOCK:
        existing = sys.modules.get(package_name)
        if existing is not None:
            existing_file = getattr(existing, "__file__", None)
            if existing_file is not None:
                try:
                    if Path(existing_file).resolve().is_relative_to(resolved):
                        return existing
                except ValueError:
                    pass
            raise DataError(
                f"package {package_name!r} is already imported from {existing_file!r}, "
                f"which differs from requested repository {resolved}"
            )
        repo_str = str(resolved)
        added = repo_str not in sys.path
        if added:
            sys.path.insert(0, repo_str)
        try:
            return importlib.import_module(package_name)
        except Exception as exc:
            raise DataError(f"failed to import {package_name!r} from {resolved}: {exc}") from exc
        finally:
            if added:
                sys.path.remove(repo_str)


class ExternalModelError(RuntimeError):
    """Raised when an OpenAI-compatible HTTP call fails in an external baseline adapter."""


class _CancelGuard:
    """Per-invocation cancellation signal and active async-task tracker."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self._lock = threading.Lock()
        self._tasks: list[tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]]] = []

    def is_cancelled(self) -> bool:
        return self.event.is_set()

    def check(self) -> None:
        if self.event.is_set():
            raise ExternalModelError("learning cancelled")

    def register_task(
        self,
        loop: asyncio.AbstractEventLoop,
        task: asyncio.Task[Any],
    ) -> bool:
        with self._lock:
            if self.event.is_set():
                return False
            self._tasks.append((loop, task))
            return True

    def unregister_task(self, task: asyncio.Task[Any]) -> None:
        with self._lock:
            self._tasks = [(lp, t) for lp, t in self._tasks if t is not task]

    def cancel(self) -> None:
        self.event.set()
        with self._lock:
            items = list(self._tasks)
        current_loop: asyncio.AbstractEventLoop | None
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None
        for loop, task in items:
            try:
                if loop is current_loop:
                    task.cancel()
                else:
                    loop.call_soon_threadsafe(task.cancel)
            except Exception:
                pass

    async def wait_tasks(self) -> None:
        loop = asyncio.get_running_loop()
        with self._lock:
            same_loop_tasks = [t for lp, t in self._tasks if lp is loop and not t.done()]
        if same_loop_tasks:
            await asyncio.gather(*same_loop_tasks, return_exceptions=True)


class _UsageScope:
    """Thread-safe usage and call-record collector for one respond() or learn_session() invocation."""

    def __init__(self, log_path: Path | None = None):
        self._lock = threading.Lock()
        self._usage = TokenUsage()
        self._errors: list[str] = []
        self._log_path = log_path

    def record(
        self,
        *,
        usage: TokenUsage,
        record: dict[str, Any],
        secrets: tuple[str, ...],
        error: str | None = None,
    ) -> None:
        with self._lock:
            self._usage = self._usage + usage
            if error:
                self._errors.append(error)
            if self._log_path is not None:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                line = json.dumps(sanitize_call_log_record(record, secrets), ensure_ascii=False, allow_nan=False)
                with self._log_path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")

    def record_error(
        self,
        *,
        purpose: str,
        error: str,
        secrets: tuple[str, ...],
    ) -> str:
        redacted = redact(error, secrets)
        with self._lock:
            self._errors.append(redacted)
            if self._log_path is not None:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                line = json.dumps({
                    "purpose": redact(purpose, secrets),
                    "status": "validation_error",
                    "timestamp": timestamp(),
                    "error": redacted,
                }, ensure_ascii=False)
                with self._log_path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
        return redacted

    @property
    def usage(self) -> TokenUsage:
        with self._lock:
            return self._usage

    @property
    def errors(self) -> list[str]:
        with self._lock:
            return list(self._errors)


def _external_api_key(env_name: str) -> str:
    key = os.environ.get(env_name, "")
    if not key.strip():
        raise DataError(f"missing credential environment variable: {env_name}")
    return key


class _OpenAIChatCaller:
    """OpenAI-compatible chat completions client sharing DreamSkill's total-deadline semantics."""

    def __init__(self, text_config: RoleConfig):
        self.text_config = text_config
        key = _external_api_key(text_config.api_key_env)
        self._api_key = key
        self._secrets = (key,)
        self._loop_lock = threading.Lock()
        self._active_loops: list[asyncio.AbstractEventLoop] = []

    @contextmanager
    def bind_loop(self, loop: asyncio.AbstractEventLoop):
        with self._loop_lock:
            self._active_loops.append(loop)
        try:
            yield
        finally:
            with self._loop_lock:
                for idx in range(len(self._active_loops) - 1, -1, -1):
                    if self._active_loops[idx] is loop:
                        self._active_loops.pop(idx)
                        break

    def _current_bound_loop(self) -> asyncio.AbstractEventLoop | None:
        with self._loop_lock:
            return self._active_loops[-1] if self._active_loops else None

    async def respond(
        self,
        messages: list[dict[str, Any]],
        *,
        scope: _UsageScope,
        purpose: str,
        cancel_guard: _CancelGuard,
        tools: Sequence[Mapping[str, Any]] | None,
        call_tool: ToolExecutor | None,
        max_tool_calls: int,
        temperature: float | None = None,
    ) -> tuple[str, TokenUsage]:
        request = partial(
            self.achat, scope=scope, purpose=purpose, temperature=temperature, cancel_guard=cancel_guard,
        )
        if not tools:
            return await request(messages)
        return await run_tool_chat(
            messages, tools=tools, call_tool=call_tool, max_tool_calls=max_tool_calls,
            timeout=float(self.text_config.timeout_seconds), request=request, check_cancelled=cancel_guard.check,
        )

    async def achat(
        self,
        messages: list[dict[str, Any]],
        *,
        scope: _UsageScope,
        purpose: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        cancel_guard: _CancelGuard | None = None,
        tool_round: ToolRound | None = None,
    ) -> tuple[str, TokenUsage]:
        if cancel_guard is not None:
            cancel_guard.check()

        total_timeout = float(self.text_config.timeout_seconds)
        deadline = tool_round.deadline if tool_round else time.monotonic() + total_timeout
        network_attempts: list[dict[str, Any]] = []
        error_body_usages: list[tuple[int, int, int] | None] = []

        uses_httpcore = True

        async def _on_request(request: httpx.Request) -> None:
            if cancel_guard is not None:
                cancel_guard.check()
            remaining = max(0.0, deadline - time.monotonic())
            retry_count = int(request.headers.get("x-stainless-retry-count", "0"))
            entry: dict[str, Any] = {
                "retry_count": retry_count,
                "timeout_seconds": remaining,
                "started_at": timestamp(),
                "sent": not uses_httpcore,
            }
            network_attempts.append(entry)
            error_body_usages.append(None)
            request.extensions["benchmark_attempt_idx"] = len(network_attempts) - 1
            if tool_round is not None:
                tool_round.attach_request(request, retry_count, initial_sent=not uses_httpcore)
            existing = request.extensions.get("trace")
            matched = False

            async def _on_trace(event_name: str, info: dict[str, Any]) -> None:
                nonlocal matched
                if event_name.endswith(".send_request_headers.started"):
                    matched = info["request"].method == request.method.encode("ascii")
                elif event_name.endswith(".send_request_headers.complete") and matched:
                    entry["sent"] = True
                if existing is not None:
                    await existing(event_name, info)

            request.extensions["trace"] = _on_trace

        async def _on_response(response: httpx.Response) -> None:
            idx = response.request.extensions.get("benchmark_attempt_idx")
            if isinstance(idx, int) and 0 <= idx < len(network_attempts):
                network_attempts[idx]["sent"] = True
                if response.is_error and tool_round is None:
                    error_body_usages[idx] = _extract_error_response_usage(await response.aread())
            if tool_round is not None:
                await tool_round.observe_http_response(response)

        request_body: dict[str, Any] = {
            "model": self.text_config.model,
            "messages": messages,
        }
        if temperature is not None:
            request_body["temperature"] = float(temperature)
        if max_tokens is not None and int(max_tokens) > 0:
            request_body["max_tokens"] = int(max_tokens)
        if self.text_config.reasoning_effort is not None:
            request_body["reasoning_effort"] = self.text_config.reasoning_effort
        if self.text_config.stream:
            request_body["stream"] = True
            request_body["stream_options"] = {"include_usage": True}
        if tool_round is not None:
            request_body.update(tools=tool_round.tools, tool_choice=tool_round.choice)
            total_timeout = max(deadline - time.monotonic(), 0.0)

        started_at = timestamp()
        recorded_usage: TokenUsage | None = None
        http_client = DefaultAsyncHttpxClient(event_hooks={"request": [_on_request], "response": [_on_response]})
        uses_httpcore = isinstance(getattr(http_client, "_transport", None), httpx.AsyncHTTPTransport)
        client = AsyncOpenAI(
            api_key=self._api_key,
            base_url=self.text_config.base_url,
            timeout=total_timeout,
            max_retries=self.text_config.max_retries,
            http_client=http_client,
        )
        try:
            async with asyncio.timeout(total_timeout):
                async with client:
                    raw_response = await client.chat.completions.create(**request_body)
                    if tool_round is not None:
                        await tool_round.observe(raw_response, stream=self.text_config.stream)
                    else:
                        response = (
                            await collect_stream_completion(raw_response)
                            if self.text_config.stream
                            else raw_response
                        )
                if tool_round is not None:
                    content = await tool_round.finish(messages, stream=self.text_config.stream)
            if tool_round is not None:
                call_usage = tool_round.usage
                raw_usage = None
            else:
                raw_usage = (
                    response.usage.model_dump(mode="json")
                    if getattr(response, "usage", None) is not None
                    else None
                )
                final_usage = usage_from_openai_dict(raw_usage)
                sent_prior = sum(1 for item in network_attempts[:-1] if item.get("sent"))
                prior_usage = TokenUsage()
                for idx, item in enumerate(network_attempts[:-1]):
                    if not item.get("sent"):
                        continue
                    err_u = error_body_usages[idx]
                    if err_u is not None:
                        prior_usage = prior_usage + TokenUsage(
                            calls=1, missing_usage_calls=0,
                            input_tokens=err_u[0], output_tokens=err_u[1], total_tokens=err_u[2],
                        )
                    else:
                        prior_usage = prior_usage + TokenUsage(calls=1, missing_usage_calls=1)
                call_usage = prior_usage + final_usage if sent_prior > 0 else final_usage
                recorded_usage = call_usage
                choices = getattr(response, "choices", None) or []
                if len(choices) != 1:
                    raise ExternalModelError(f"expected exactly one completion choice, got {len(choices)}")
                choice = choices[0]
                finish_reason = getattr(choice, "finish_reason", None)
                if finish_reason != "stop":
                    raise ExternalModelError(f"incomplete completion: finish_reason={finish_reason!r}")
                msg = getattr(choice, "message", None)
                if getattr(msg, "refusal", None):
                    raise ExternalModelError(f"model refusal: {msg.refusal}")
                content = getattr(msg, "content", None)
                if not isinstance(content, str):
                    raise ExternalModelError("completion has no text content")

            if cancel_guard is not None:
                cancel_guard.check()
        except (Exception, asyncio.CancelledError) as exc:
            actual_exc = exc.cause if isinstance(exc, PassthroughToolError) else exc
            cancelled = isinstance(actual_exc, asyncio.CancelledError) or (
                cancel_guard is not None and cancel_guard.is_cancelled()
            )
            error = "learning cancelled" if cancelled else redact(f"{type(actual_exc).__name__}: {actual_exc}", self._secrets)
            if not cancelled or network_attempts or recorded_usage is not None:
                usage = recorded_usage
                if tool_round is not None:
                    usage = tool_round.usage
                elif usage is None:
                    usage = TokenUsage()
                    for idx, item in enumerate(network_attempts):
                        if not item.get("sent"):
                            continue
                        err_u = error_body_usages[idx]
                        if err_u is not None:
                            usage = usage + TokenUsage(
                                calls=1, missing_usage_calls=0,
                                input_tokens=err_u[0], output_tokens=err_u[1], total_tokens=err_u[2],
                            )
                        else:
                            usage = usage + TokenUsage(calls=1, missing_usage_calls=1)
                scope.record(
                    usage=usage,
                    secrets=self._secrets,
                    error=error,
                    record={
                        "purpose": purpose,
                        "status": "cancelled" if cancelled else "failed",
                        "started_at": started_at,
                        "finished_at": timestamp(),
                        "model": self.text_config.model,
                        "network_attempts": network_attempts,
                        "usage": usage.model_dump(),
                        "error": error,
                        **(tool_round.record() if tool_round is not None else {}),
                    },
                )
            if isinstance(exc, asyncio.CancelledError):
                raise
            if isinstance(exc, PassthroughToolError):
                raise exc.cause from None
            raise ExternalModelError(error) from None

        scope.record(
            usage=call_usage,
            secrets=self._secrets,
            record={
                "purpose": purpose,
                "status": "succeeded",
                "started_at": started_at,
                "finished_at": timestamp(),
                "model": self.text_config.model,
                "network_attempts": network_attempts,
                "raw_usage": raw_usage,
                "usage": call_usage.model_dump(),
                **(tool_round.record() if tool_round is not None else {}),
            },
        )
        return content, call_usage

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        scope: _UsageScope,
        purpose: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
        cancel_guard: _CancelGuard | None = None,
    ) -> tuple[str, TokenUsage]:
        if cancel_guard is not None:
            cancel_guard.check()
        loop = self._current_bound_loop()
        coro = self.achat(
            messages,
            scope=scope,
            purpose=purpose,
            temperature=temperature,
            max_tokens=max_tokens,
            cancel_guard=cancel_guard,
        )
        if loop is None:
            return asyncio.run(coro)
        cfut: concurrent.futures.Future[tuple[str, TokenUsage]] = concurrent.futures.Future()

        def _start_on_loop() -> None:
            if cancel_guard is not None and cancel_guard.is_cancelled():
                coro.close()
                cfut.set_exception(ExternalModelError("learning cancelled"))
                return
            task = loop.create_task(coro)
            if cancel_guard is not None and not cancel_guard.register_task(loop, task):
                task.cancel()

            def _on_done(done_task: asyncio.Task[tuple[str, TokenUsage]]) -> None:
                if cancel_guard is not None:
                    cancel_guard.unregister_task(done_task)
                if cfut.done():
                    return
                if done_task.cancelled():
                    cfut.set_exception(ExternalModelError("learning cancelled"))
                    return
                exc = done_task.exception()
                if exc is not None:
                    cfut.set_exception(exc)
                else:
                    cfut.set_result(done_task.result())

            task.add_done_callback(_on_done)

        loop.call_soon_threadsafe(_start_on_loop)
        return cfut.result()




def _serialize_autoskill_skill(skill: Any) -> dict[str, Any]:
    status_val = getattr(skill, "status", "active")
    if hasattr(status_val, "value"):
        status_val = status_val.value
    files = dict(getattr(skill, "files", None) or {})
    return {
        "id": str(getattr(skill, "id", "") or ""),
        "user_id": str(getattr(skill, "user_id", "") or ""),
        "name": str(getattr(skill, "name", "") or ""),
        "description": str(getattr(skill, "description", "") or ""),
        "instructions": str(getattr(skill, "instructions", "") or ""),
        "version": str(getattr(skill, "version", "") or ""),
        "status": str(status_val or "active"),
        "triggers": list(getattr(skill, "triggers", None) or []),
        "tags": list(getattr(skill, "tags", None) or []),
        "files": {str(k): str(v) for k, v in sorted(files.items())},
    }


def _wrap_autoskill_store_writes(store: Any, state_lock: threading.Lock) -> threading.local:
    """Serialize mutating store methods under state_lock so cancelled learning cannot write after rollback."""
    guard_local = threading.local()

    def _check() -> None:
        guard = getattr(guard_local, "cancel_guard", None)
        if guard is not None:
            guard.check()

    for method_name in ("upsert", "update", "delete"):
        orig = getattr(store, method_name, None)
        if callable(orig):

            def _make_wrapper(fn):
                def _wrapped(*args, **kwargs):
                    with state_lock:
                        _check()
                        return fn(*args, **kwargs)

                return _wrapped

            setattr(store, method_name, _make_wrapper(orig))

    return guard_local


def _build_autoskill_llm_class(base_llm_cls: type):
    class _TrackedAutoSkillLLM(base_llm_cls):  # type: ignore[valid-type, misc]
        """AutoSkill LLM connector routing all extractor/maintainer calls through _OpenAIChatCaller."""

        def __init__(self, caller: _OpenAIChatCaller):
            self._caller = caller
            self._thread_local = threading.local()

        def bind_context(self, scope: _UsageScope | None, cancel_guard: _CancelGuard | None = None) -> None:
            self._thread_local.scope = scope
            self._thread_local.cancel_guard = cancel_guard

        def complete(
            self,
            *,
            system: str | None,
            user: str,
            temperature: float = 0.0,
        ) -> str:
            scope = getattr(self._thread_local, "scope", None)
            cancel_guard = getattr(self._thread_local, "cancel_guard", None)
            if cancel_guard is not None:
                cancel_guard.check()
            if scope is None:
                raise RuntimeError("AutoSkill LLM called outside an active usage scope")
            msgs: list[dict[str, str]] = []
            if system and str(system).strip():
                msgs.append({"role": "system", "content": str(system)})
            msgs.append({"role": "user", "content": str(user)})
            content, _ = self._caller.chat(
                msgs,
                scope=scope,
                purpose="autoskill_internal",
                temperature=temperature,
                cancel_guard=cancel_guard,
            )
            if cancel_guard is not None:
                cancel_guard.check()
            return content

    return _TrackedAutoSkillLLM


class AutoSkillSystem:
    """InteractiveSystem adapter wrapping the sibling AutoSkill repository with offline local retrieval."""

    def __init__(
        self,
        config: AppConfig,
        *,
        repo_path: Path | None = None,
        bm25_weight: float = 0.5,
        top_k: int = 5,
        min_score: float = 0.4,
    ):
        self.text_config = config.resolve_role("responder")
        _external_api_key(self.text_config.api_key_env)
        self.original_config = config
        self.repo_path = _resolve_repo_path(
            repo_path,
            env_var="AUTOSKILL_REPO",
            sibling_dirname="AutoSkill",
            fallback=DEFAULT_AUTOSKILL_REPO,
            package_name="autoskill",
        )
        _import_external_package(self.repo_path, "autoskill")

        self.bm25_weight = float(bm25_weight)
        self.top_k = max(1, int(top_k))
        self.min_score = float(min_score)
        self._caller = _OpenAIChatCaller(self.text_config)

        self.persona_id: str | None = None
        self.directory: Path | None = None
        self.store_dir: Path | None = None
        self._sdk: Any = None
        self.last_respond_failure: RespondFailure | None = None
        self._tracked_llm: Any = None
        self._store_guard_local: threading.local | None = None
        self._state_lock = threading.Lock()
        self._frozen = False
        self._frozen_snapshot: Snapshot | None = None

    def _build_sdk_for_store(self, store_path: Path) -> Any:
        from autoskill.client import AutoSkill
        from autoskill.config import AutoSkillConfig
        from autoskill.management.extraction import LLMSkillExtractor
        from autoskill.management.stores.factory import build_store

        sdk_config = AutoSkillConfig(
            llm={"provider": "mock", "model": self.text_config.model},
            embeddings={"provider": "hashing", "dims": 256},
            store={
                "provider": "local",
                "path": str(store_path),
                "include_libraries": False,
                "include_legacy_root": False,
                "cache_vectors": True,
                "bm25_weight": self.bm25_weight,
            },
            maintenance_strategy="llm",
            default_search_limit=self.top_k,
            bm25_weight=self.bm25_weight,
            extra={"raise_on_llm_extract_error": True},
        )
        store = build_store(sdk_config)
        extractor = LLMSkillExtractor(sdk_config, llm=self._tracked_llm)
        sdk = AutoSkill(sdk_config, store=store, extractor=extractor)
        sdk.maintainer._llm = self._tracked_llm
        return sdk

    async def start_trajectory(self, persona_id: str, directory: Path) -> Snapshot:
        directory.mkdir(parents=True, exist_ok=False)
        self.persona_id = persona_id
        self.directory = directory
        self.store_dir = directory / "autoskill_store"
        self.store_dir.mkdir(parents=True, exist_ok=False)
        self._frozen = False
        self._frozen_snapshot = None

        from autoskill.llm.base import LLM

        tracked_cls = _build_autoskill_llm_class(LLM)
        self._tracked_llm = tracked_cls(self._caller)
        self._sdk = self._build_sdk_for_store(self.store_dir)
        self._store_guard_local = _wrap_autoskill_store_writes(self._sdk.store, self._state_lock)

        write_json(
            directory / "config.json",
            {
                "persona_id": persona_id,
                "repo_path": str(self.repo_path),
                "store_path": str(self.store_dir),
                "embeddings": {"provider": "hashing", "dims": 256},
                "bm25_weight": self.bm25_weight,
                "top_k": self.top_k,
                "min_score": self.min_score,
                "text": self.text_config.model_dump(mode="json"),
            },
        )
        return self.snapshot()

    def snapshot(self) -> Snapshot:
        require(
            self._sdk is not None and self.persona_id is not None and self.store_dir is not None,
            "AutoSkillSystem.start_trajectory must be called first",
        )
        skills = self._sdk.list(user_id=self.persona_id)
        serialized = sorted(
            (_serialize_autoskill_skill(s) for s in skills),
            key=lambda item: (item["id"], item["name"]),
        )
        if not serialized:
            version = "autoskill-v0"
        else:
            canonical = json.dumps(serialized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
            version = f"autoskill-n{len(serialized)}-{digest}"
        return Snapshot(
            version=version,
            format="autoskill.local.v1",
            data={
                "user_id": self.persona_id,
                "store_path": str(self.store_dir),
                "skills": serialized,
            },
        )

    def _query_from_messages(self, messages: list[Message]) -> str:
        query_parts = [m.content.strip() for m in messages if m.role == "user" and m.content.strip()]
        return "\n".join(query_parts) if query_parts else messages[-1].content

    def _retrieve_user_hits(self, query: str) -> list[Any]:
        from autoskill.interactive.retrieval import retrieve_hits_by_scope

        assert self._sdk is not None and self.persona_id is not None
        ret = retrieve_hits_by_scope(
            sdk=self._sdk,
            query=query,
            user_id=self.persona_id,
            scope="user",
            top_k=self.top_k,
            min_score=self.min_score,
            allow_partial_vectors=False,
        )
        if ret.get("error"):
            raise RuntimeError(f"AutoSkill retrieval error: {ret['error']}")
        return list(ret.get("hits") or [])

    def _build_respond_messages(self, messages: list[Message]) -> tuple[list[dict[str, str]], list[dict[str, Any]], str]:
        from autoskill.render import render_skills_context, select_skills_for_context

        assert self._sdk is not None and self.persona_id is not None
        query = self._query_from_messages(messages)
        hits = self._retrieve_user_hits(query)
        selected_skills = select_skills_for_context(
            [h.skill for h in hits],
            query=query,
            max_chars=self._sdk.config.max_context_chars,
        )
        skills_context = (
            render_skills_context(
                selected_skills,
                query=query,
                max_chars=self._sdk.config.max_context_chars,
            ).strip()
            if selected_skills
            else ""
        )

        base_system = UNIFIED_RESPONDER_BASE_PROMPT
        system_prompt = f"{base_system}\n\n{skills_context}" if skills_context else base_system
        oa_messages = [{"role": "system", "content": system_prompt}] + [
            {"role": m.role, "content": m.content} for m in messages
        ]
        hit_summary = [
            {
                "id": str(h.skill.id),
                "name": str(h.skill.name),
                "version": str(h.skill.version),
                "score": float(h.score),
            }
            for h in hits
        ]
        return oa_messages, hit_summary, query

    async def respond(
        self, session_id: str, messages: list[Message], *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        call_tool: ToolExecutor | None = None,
        max_tool_calls: int = 16,
    ) -> TurnReply:
        self.last_respond_failure = None
        require(self._sdk is not None and self.directory is not None, "AutoSkillSystem.start_trajectory must be called first")
        require(bool(messages) and messages[-1].role == "user", "respond requires messages ending with a user message")

        before = self.snapshot()
        if self._frozen:
            require(before == self._frozen_snapshot, "AutoSkillSystem state changed after freeze")

        run_dir = (self.directory / "runs" / f"autoskill-respond-{uuid.uuid4().hex}").resolve()
        run_dir.mkdir(parents=True, exist_ok=False)
        scope = _UsageScope(run_dir / "calls.jsonl")
        cancel_guard = _CancelGuard()

        try:
            oa_messages, hit_summary, query = self._build_respond_messages(messages)
        except Exception:
            self.last_respond_failure = RespondFailure(
                session_id=session_id, usage=scope.usage, native_run_dir=str(run_dir),
            )
            raise
        error: str | None = None
        response_text: str | None = None
        try:
            response_text, _ = await self._caller.respond(
                oa_messages,
                scope=scope,
                purpose="autoskill_respond",
                cancel_guard=cancel_guard,
                tools=tools, call_tool=call_tool, max_tool_calls=max_tool_calls,
            )
        except asyncio.CancelledError:
            cancel_guard.cancel()
            raise
        except ExternalModelError as exc:
            error = str(exc)
        except Exception:
            intact = False
            try:
                intact = self.snapshot() == before and (not self._frozen or before == self._frozen_snapshot)
            except Exception:
                intact = False
            self.last_respond_failure = RespondFailure(
                session_id=session_id, usage=scope.usage, native_run_dir=str(run_dir), state_intact=intact,
            )
            raise
        after = self.snapshot()
        require(
            after == before and (not self._frozen or after == self._frozen_snapshot),
            "AutoSkillSystem.respond mutated persistent skill store",
        )
        usage = scope.usage
        write_json(
            run_dir / "respond.json",
            {
                "session_id": session_id,
                "query": query,
                "retrieved_hits": hit_summary,
                "status": "completed" if error is None else "failed",
                "error": error,
                "usage": usage.model_dump(),
            },
        )
        return TurnReply(
            session_id=session_id,
            response=response_text if error is None else None,
            status="completed" if error is None else "failed",
            snapshot=after,
            usage=usage,
            native_run_dir=str(run_dir),
            error=error,
        )

    async def learn_session(
        self, session_id: str, messages: list[Message], *, tool_trace: Sequence[Mapping[str, Any]] | None = None,
    ) -> LearnRecord:
        require(
            self._sdk is not None and self.directory is not None and self.persona_id is not None,
            "AutoSkillSystem.start_trajectory must be called first",
        )
        require(not self._frozen, "AutoSkillSystem cannot learn after freeze")
        require(bool(messages), "learn_session requires non-empty messages")

        before = self.snapshot()
        run_dir = (self.directory / "runs" / f"autoskill-learn-{uuid.uuid4().hex}").resolve()
        run_dir.mkdir(parents=True, exist_ok=False)
        scope = _UsageScope(run_dir / "calls.jsonl")
        cancel_guard = _CancelGuard()
        oa_messages = [{"role": m.role, "content": m.content} for m in messages]
        if tool_trace:
            trace = sanitize_tool_trace(tool_trace, self._caller._secrets)
            assistant_msg = next((m for m in reversed(oa_messages) if m["role"] == "assistant"), None)
            if assistant_msg is not None:
                assistant_msg["content"] += f"\n\n{format_tool_trace(trace)}"
            else:
                oa_messages.append({"role": "assistant", "content": format_tool_trace(trace)})
        query = self._query_from_messages(messages)

        backup_store_dir = run_dir / "backup_autoskill_store"
        assert self.store_dir is not None
        shutil.copytree(self.store_dir, backup_store_dir)

        def _restore_autoskill_backup() -> None:
            assert self.store_dir is not None
            if backup_store_dir.is_dir():
                shutil.rmtree(self.store_dir, ignore_errors=True)
                shutil.copytree(backup_store_dir, self.store_dir)
                self._sdk = self._build_sdk_for_store(self.store_dir)
                self._store_guard_local = _wrap_autoskill_store_writes(self._sdk.store, self._state_lock)

        def _sync_learn() -> tuple[str, str | None, list[dict[str, Any]], dict[str, Any] | None]:
            from autoskill.interactive.session import _top_reference_from_hits

            cancel_guard.check()
            self._tracked_llm.bind_context(scope, cancel_guard)
            if self._store_guard_local is not None:
                self._store_guard_local.cancel_guard = cancel_guard
            top_ref: dict[str, Any] | None = None
            try:
                assert self.store_dir is not None and self.persona_id is not None
                hits = self._retrieve_user_hits(query)
                top_ref = _top_reference_from_hits(hits, user_id=self.persona_id)
                cancel_guard.check()
                updated = self._sdk.ingest(
                    messages=oa_messages,
                    user_id=self.persona_id,
                    metadata={
                        "session_id": session_id,
                        "channel": "l1_interactive",
                        "extraction_reference": top_ref,
                    },
                )
                cancel_guard.check()
                updated_summary = [
                    {
                        "id": str(s.id),
                        "name": str(s.name),
                        "version": str(s.version),
                    }
                    for s in (updated or [])
                ]
                if scope.errors:
                    return "completed_with_errors", "\n".join(scope.errors), updated_summary, top_ref
                return "completed", None, updated_summary, top_ref
            except Exception as exc:
                if cancel_guard.is_cancelled():
                    with self._state_lock:
                        _restore_autoskill_backup()
                redacted = redact(str(exc), self._caller._secrets)
                return "failed", redacted or type(exc).__name__, [], top_ref
            finally:
                self._tracked_llm.bind_context(None, None)
                if self._store_guard_local is not None:
                    self._store_guard_local.cancel_guard = None

        loop = asyncio.get_running_loop()
        with self._caller.bind_loop(loop):
            worker_fut = loop.run_in_executor(None, _sync_learn)
            try:
                status, error, updated_summary, top_ref = await asyncio.shield(worker_fut)
            except asyncio.CancelledError:
                with self._state_lock:
                    cancel_guard.cancel()
                    _restore_autoskill_backup()
                await cancel_guard.wait_tasks()
                while not worker_fut.done():
                    try:
                        await asyncio.shield(worker_fut)
                    except asyncio.CancelledError:
                        pass
                    except Exception:
                        break
                await cancel_guard.wait_tasks()
                shutil.rmtree(backup_store_dir, ignore_errors=True)
                raise
        shutil.rmtree(backup_store_dir, ignore_errors=True)
        after = self.snapshot()
        usage = scope.usage
        write_json(
            run_dir / "learn.json",
            {
                "session_id": session_id,
                "status": status,
                "error": error,
                "extraction_reference": top_ref,
                "updated_skills": updated_summary,
                "snapshot_before": before.version,
                "snapshot_after": after.version,
                "usage": usage.model_dump(),
            },
        )
        return LearnRecord(
            session_id=session_id,
            before=before,
            after=after,
            status=status,  # type: ignore[arg-type]
            usage=usage,
            native_run_dir=str(run_dir),
            error=error,
        )

    async def freeze(self) -> Snapshot:
        require(self._sdk is not None, "AutoSkillSystem.start_trajectory must be called first")
        snap = self.snapshot()
        if self._frozen:
            require(snap == self._frozen_snapshot, "AutoSkillSystem state changed after freeze")
            return snap
        self._frozen = True
        self._frozen_snapshot = snap
        return snap




_CONFIRMATION_APPROVAL_RE = re.compile(
    r"(?:^\s*(?:yes|yeah|exact(?:ly)?|right)\b|"
    r"\b(?:"
    r"i\s+(?:really\s+)?(?:like|love|appreciate)\b|"
    r"matches\s+what\s+i\s+prefer|suits\s+my|fits\s+my|aligns\s+(?:right\s+)?with|"
    r"works\s+well\s+for\s+me|keep\s+using\s+that\s+style|preferred\s+(?:\w+\s+)?style"
    r"))",
    re.IGNORECASE,
)
_CORRECTION_REQUEST_RE = re.compile(
    r"(?:\?|"
    r"\b(?:"
    r"unfortunately|"
    r"(?:doesn't|does\s+not|didn't|did\s+not)\s+(?:work|fit|match|suit|address|include|follow)|"
    r"wrong|incorrect|missing|not\s+what\s+i|"
    r"(?:could|can|would)\s+you\b|"
    r"please\s+(?!keep\s+using\b)|"
    r"suggest|recommend|include|add|change|revise|rewrite|make|fix|remove|avoid|switch|update|"
    r"instead\s+of|should\s+be|need\s+you\s+to"
    r")\b)",
    re.IGNORECASE,
)


def _detect_feedback_signals(
    user_prompts: list[str],
    assistant_finals: list[str],
    neg_phrases: tuple[str, ...],
    pos_phrases: tuple[str, ...],
) -> list[str]:
    signals: list[str] = []
    for idx, prompt in enumerate(user_prompts):
        lower = prompt.lower()
        hit_neg = False
        hit_pos = False
        for phrase in pos_phrases:
            if phrase and phrase in lower:
                hit_pos = True
                break
        has_explicit_neg = any(p and p != "didn't" and p in lower for p in neg_phrases)
        is_turn1_style_confirmation = (
            idx == 1
            and len(assistant_finals) == 1
            and len(user_prompts) == 2
            and not has_explicit_neg
            and not _CORRECTION_REQUEST_RE.search(lower)
            and (hit_pos or bool(_CONFIRMATION_APPROVAL_RE.search(lower)))
        )
        if not is_turn1_style_confirmation:
            for phrase in neg_phrases:
                if phrase and phrase in lower:
                    signals.append(f"neg:{phrase}")
                    hit_neg = True
                    break
        for phrase in pos_phrases:
            if phrase and phrase in lower:
                signals.append(f"pos:{phrase}")
                break
        if is_turn1_style_confirmation and not hit_pos:
            signals.append("pos:confirmed")
        elif idx > 0 and not is_turn1_style_confirmation and not hit_neg and not hit_pos:
            if "neg:follow_up_correction" not in signals:
                signals.append("neg:follow_up_correction")
    return signals


def _is_valid_mined_task_item(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    intent = item.get("intent")
    if not isinstance(intent, str) or len(intent.strip()) < 8:
        return False
    if "satisfied" in item and not isinstance(item["satisfied"], bool):
        return False
    if "rubric" in item and item["rubric"] is not None and not isinstance(item["rubric"], str):
        return False
    if "checks" in item and item["checks"] is not None and not isinstance(item["checks"], list):
        return False
    return True


def _build_skillopt_backend_class(cli_backend_cls: type):
    class _OpenAISkillOptBackend(cli_backend_cls):  # type: ignore[valid-type, misc]
        """SkillOpt-Sleep backend delegating all mining, replay, judging, and reflection to _OpenAIChatCaller."""

        name = "openai-compat"

        def __init__(
            self,
            caller: _OpenAIChatCaller,
            scope: _UsageScope,
            prompts_path: str | Path,
            cancel_guard: _CancelGuard | None = None,
        ):
            super().__init__(
                model=caller.text_config.model,
                timeout=int(caller.text_config.timeout_seconds),
            )
            self._caller = caller
            self._scope = scope
            self._prompts_path = str(prompts_path)
            self._cancel_guard = cancel_guard
            self._mining_tool_evidence: str | None = None
            self.last_raw_reply = ""
            self._judge_lock = threading.Lock()
            self._judge_errors: list[str] = []

        @contextmanager
        def _thread_prompts(self):
            prev = getattr(_SKILLOPT_PROMPTS_LOCAL, "prompts_path", None)
            _SKILLOPT_PROMPTS_LOCAL.prompts_path = self._prompts_path
            try:
                yield
            finally:
                _SKILLOPT_PROMPTS_LOCAL.prompts_path = prev

        def attempt(self, task: Any, skill: str, memory: str, *, sample_id: int = 0) -> str:
            with self._thread_prompts():
                return super().attempt(task, skill, memory, sample_id=sample_id)

        def attempt_with_tools(
            self,
            task: Any,
            skill: str,
            memory: str,
            tools: list[str],
            *,
            sample_id: int = 0,
        ) -> tuple[str, list[str]]:
            with self._thread_prompts():
                return super().attempt_with_tools(task, skill, memory, tools, sample_id=sample_id)

        def reflect(self, *args: Any, **kwargs: Any) -> Any:
            with self._thread_prompts():
                return super().reflect(*args, **kwargs)

        @property
        def judge_errors(self) -> list[str]:
            with self._judge_lock:
                return list(self._judge_errors)

        def _record_judge_error(self, message: str) -> None:
            redacted = self._scope.record_error(
                purpose="skillopt_judge",
                error=message,
                secrets=self._caller._secrets,
            )
            with self._judge_lock:
                self._judge_errors.append(redacted)

        @contextmanager
        def mining_tool_evidence(self, evidence: str | None):
            self._mining_tool_evidence = evidence
            try:
                yield
            finally:
                self._mining_tool_evidence = None

        def _call(self, prompt: str, *, max_tokens: int = 1024) -> str:
            if self._cancel_guard is not None:
                self._cancel_guard.check()
            self.last_call_error = ""
            if self._mining_tool_evidence is not None:
                prompt = f"{prompt}\n\n{self._mining_tool_evidence}"
            try:
                text, call_usage = self._caller.chat(
                    [{"role": "user", "content": prompt}],
                    scope=self._scope,
                    purpose="skillopt_sleep",
                    max_tokens=max_tokens,
                    cancel_guard=self._cancel_guard,
                )
            except ExternalModelError as exc:
                self.last_call_error = str(exc)[:500]
                raise
            if self._cancel_guard is not None:
                self._cancel_guard.check()
            self.last_raw_reply = text
            self._record_delta(call_usage.total_tokens)
            self._thread_local.charged_in_call = True
            return text

        def judge(self, task: Any, response: str) -> tuple[float, float, str]:
            with self._thread_prompts():
                if (
                    (task.reference_kind == "answer" and task.judge)
                    or (task.reference_kind == "rule" and task.judge)
                    or (task.reference_kind == "exact" and task.reference)
                ):
                    return super().judge(task, response)

                from skillopt_sleep import prompts as prompt_registry
                from skillopt_sleep.backend import _extract_json, skill_hash

                prompt = prompt_registry.render(
                    "judge",
                    {
                        "__RUBRIC__": task.reference or task.intent,
                        "__RESPONSE__": response,
                    },
                )
                key = "judge:" + skill_hash(prompt)
                raw = self._cached_call(key, prompt, max_tokens=200)
                obj = _extract_json(raw, "object")
                if not isinstance(obj, dict):
                    self._record_judge_error(f"judge-parse-failed: task={task.id}")
                    return 0.0, 0.0, "judge-parse-failed"
                if "score" not in obj:
                    self._record_judge_error(f"judge-missing-score: task={task.id}")
                    return 0.0, 0.0, "judge-missing-score"
                raw_score = obj["score"]
                try:
                    soft = float(raw_score)
                except (ValueError, TypeError):
                    soft = None
                if (
                    soft is None
                    or isinstance(raw_score, bool)
                    or not math.isfinite(soft)
                    or not (0.0 <= soft <= 1.0)
                ):
                    self._record_judge_error(
                        f"judge-score-out-of-range: task={task.id} score={str(raw_score)[:40]!r}"
                    )
                    return 0.0, 0.0, f"judge-score-out-of-range: {str(raw_score)[:40]}"
                return (1.0 if soft >= 0.8 else 0.0), soft, str(obj.get("reason", ""))[:200]

    return _OpenAISkillOptBackend


@dataclass(frozen=True)
class SkillOptLearnFailure:
    """In-memory evidence captured when SkillOptSystem.learn_session raises before returning."""

    session_id: str
    native_run_dir: str | None
    usage: TokenUsage
    error: str


def _skillopt_learning_error(scope: _UsageScope | None, *later_errors: str | None) -> str:
    reasons = scope.errors if scope is not None else []
    for error in later_errors:
        if error and error not in reasons:
            reasons.append(error)
    return "\n".join(reasons)


class SkillOptSystem:
    """InteractiveSystem adapter wrapping the sibling SkillOpt skillopt_sleep consolidation loop."""

    def __init__(
        self,
        config: AppConfig,
        *,
        repo_path: Path | None = None,
        edit_budget: int = 4,
        recall_k: int = 2,
    ):
        self.text_config = config.resolve_role("responder")
        _external_api_key(self.text_config.api_key_env)
        self.original_config = config
        self.repo_path = _resolve_repo_path(
            repo_path,
            env_var="SKILLOPT_REPO",
            sibling_dirname="SkillOpt",
            fallback=DEFAULT_SKILLOPT_REPO,
            package_name="skillopt_sleep",
        )
        _import_external_package(self.repo_path, "skillopt_sleep")

        self.edit_budget = max(1, int(edit_budget))
        self.recall_k = max(0, int(recall_k))
        self._caller = _OpenAIChatCaller(self.text_config)

        self.persona_id: str | None = None
        self.directory: Path | None = None
        self.skill_path: Path | None = None
        self.memory_path: Path | None = None
        self.tasks_path: Path | None = None
        self.sleep_state_path: Path | None = None
        self.prompts_path: Path | None = None
        self._state_lock = threading.Lock()
        self._frozen = False
        self._frozen_snapshot: Snapshot | None = None
        self._last_learn_failure: SkillOptLearnFailure | None = None

    @property
    def last_learn_failure(self) -> SkillOptLearnFailure | None:
        return self._last_learn_failure

    def _read_state(self) -> tuple[str, str]:
        require(
            self.skill_path is not None and self.memory_path is not None,
            "SkillOptSystem.start_trajectory must be called first",
        )
        skill_text = self.skill_path.read_text(encoding="utf-8") if self.skill_path.is_file() else ""
        mem_doc = read_json(self.memory_path) if self.memory_path.is_file() else {"text": ""}
        memory_text = str(mem_doc.get("text", "") if isinstance(mem_doc, dict) else "")
        return skill_text, memory_text

    def _write_state(self, skill_text: str, memory_text: str) -> None:
        from skillopt_sleep.memory import current_learned_lines

        assert self.skill_path is not None and self.memory_path is not None
        _atomic_write_text(self.skill_path, skill_text)
        write_json(
            self.memory_path,
            {
                "text": memory_text,
                "learned_lines": current_learned_lines(memory_text),
            },
        )

    def _read_tasks(self) -> list[Any]:
        from skillopt_sleep.types import TaskRecord

        assert self.tasks_path is not None
        if not self.tasks_path.is_file():
            return []
        raw = read_json(self.tasks_path)
        if not isinstance(raw, list):
            raise DataError(f"malformed SkillOpt tasks archive: {self.tasks_path}")
        return [TaskRecord.from_dict(item) for item in raw if isinstance(item, dict)]

    def _write_tasks(self, tasks: list[Any]) -> None:
        assert self.tasks_path is not None
        write_json(self.tasks_path, [t.to_dict() for t in tasks])

    async def start_trajectory(self, persona_id: str, directory: Path) -> Snapshot:
        from skillopt_sleep import prompts as prompt_registry
        from skillopt_sleep.state import SleepState

        directory.mkdir(parents=True, exist_ok=False)
        self.persona_id = persona_id
        self.directory = directory
        self.skill_path = directory / "skill.md"
        self.memory_path = directory / "memory.json"
        self.tasks_path = directory / "tasks.json"
        self.sleep_state_path = directory / "sleep_state.json"
        self.prompts_path = directory / "prompts.json"
        self._frozen = False
        self._frozen_snapshot = None
        self._last_learn_failure = None
        self.last_respond_failure: RespondFailure | None = None

        _ensure_skillopt_prompt_isolation()
        self._write_state("", "")
        self._write_tasks([])
        write_json(self.prompts_path, {})
        SleepState(str(self.sleep_state_path)).save()

        default_prompts = {k: str(v["text"]) for k, v in sorted(prompt_registry.DEFAULTS.items())}
        prompts_defaults_sha256 = hashlib.sha256(
            json.dumps(default_prompts, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        write_json(
            directory / "config.json",
            {
                "persona_id": persona_id,
                "repo_path": str(self.repo_path),
                "edit_budget": self.edit_budget,
                "recall_k": self.recall_k,
                "prompts_path": str(self.prompts_path),
                "prompts_defaults_sha256": prompts_defaults_sha256,
                "sleep_state_path": str(self.sleep_state_path),
                "text": self.text_config.model_dump(mode="json"),
            },
        )
        return self.snapshot()

    def snapshot(self) -> Snapshot:
        from skillopt_sleep.memory import current_learned_lines

        require(
            self.persona_id is not None and self.directory is not None,
            "SkillOptSystem.start_trajectory must be called first",
        )
        skill_text, memory_text = self._read_state()
        archived_tasks = self._read_tasks()
        archived_payload = sorted(
            (
                {
                    "id": str(t.id),
                    "intent": str(t.intent),
                    "split": str(t.split),
                    "reference_kind": str(t.reference_kind),
                    "reference": str(t.reference),
                    "outcome": str(t.outcome),
                    "source_sessions": list(t.source_sessions or []),
                }
                for t in archived_tasks
            ),
            key=lambda item: (item["id"], item["intent"]),
        )
        payload = {
            "persona_id": self.persona_id,
            "skill": skill_text,
            "memory": memory_text,
            "skill_learned_lines": current_learned_lines(skill_text),
            "memory_learned_lines": current_learned_lines(memory_text),
            "archived_task_count": len(archived_payload),
            "archived_tasks": archived_payload,
        }
        if not skill_text.strip() and not memory_text.strip() and not archived_payload:
            version = "skillopt-v0"
        else:
            canonical = json.dumps(
                {
                    "skill": skill_text,
                    "memory": memory_text,
                    "archived_tasks": archived_payload,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
            version = f"skillopt-{digest}"
        return Snapshot(version=version, format="skillopt.sleep.v1", data=payload)

    def _build_respond_messages(self, messages: list[Message], skill_text: str, memory_text: str) -> list[dict[str, str]]:
        sections = [UNIFIED_RESPONDER_BASE_PROMPT]
        if skill_text.strip():
            sections.append(f"# Skill\n{skill_text.strip()}")
        if memory_text.strip():
            sections.append(f"# Memory\n{memory_text.strip()}")
        if skill_text.strip() or memory_text.strip():
            sections.append(
                "Follow the learned skill and memory guidance above when relevant to the user's request."
            )
        system_prompt = "\n\n".join(sections)
        return [{"role": "system", "content": system_prompt}] + [
            {"role": m.role, "content": m.content} for m in messages
        ]

    async def respond(
        self, session_id: str, messages: list[Message], *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        call_tool: ToolExecutor | None = None,
        max_tool_calls: int = 16,
    ) -> TurnReply:
        self.last_respond_failure = None
        require(self.directory is not None, "SkillOptSystem.start_trajectory must be called first")
        require(bool(messages) and messages[-1].role == "user", "respond requires messages ending with a user message")

        before = self.snapshot()
        if self._frozen:
            require(before == self._frozen_snapshot, "SkillOptSystem state changed after freeze")

        run_dir = (self.directory / "runs" / f"skillopt-respond-{uuid.uuid4().hex}").resolve()
        run_dir.mkdir(parents=True, exist_ok=False)
        scope = _UsageScope(run_dir / "calls.jsonl")
        cancel_guard = _CancelGuard()
        skill_text, memory_text = self._read_state()
        oa_messages = self._build_respond_messages(messages, skill_text, memory_text)

        error: str | None = None
        response_text: str | None = None
        try:
            response_text, _ = await self._caller.respond(
                oa_messages,
                scope=scope,
                purpose="skillopt_respond",
                cancel_guard=cancel_guard,
                tools=tools, call_tool=call_tool, max_tool_calls=max_tool_calls,
            )
        except asyncio.CancelledError:
            cancel_guard.cancel()
            raise
        except ExternalModelError as exc:
            error = str(exc)
        except Exception:
            intact = False
            try:
                intact = self.snapshot() == before and (not self._frozen or before == self._frozen_snapshot)
            except Exception:
                intact = False
            self.last_respond_failure = RespondFailure(
                session_id=session_id, usage=scope.usage, native_run_dir=str(run_dir), state_intact=intact,
            )
            raise
        after = self.snapshot()
        require(
            after == before and (not self._frozen or after == self._frozen_snapshot),
            "SkillOptSystem.respond mutated persistent skill/memory state",
        )
        usage = scope.usage
        write_json(
            run_dir / "respond.json",
            {
                "session_id": session_id,
                "status": "completed" if error is None else "failed",
                "error": error,
                "usage": usage.model_dump(),
            },
        )
        return TurnReply(
            session_id=session_id,
            response=response_text if error is None else None,
            status="completed" if error is None else "failed",
            snapshot=after,
            usage=usage,
            native_run_dir=str(run_dir),
            error=error,
        )

    async def learn_session(
        self, session_id: str, messages: list[Message], *, tool_trace: Sequence[Mapping[str, Any]] | None = None,
    ) -> LearnRecord:
        self._last_learn_failure = None
        run_dir: Path | None = None
        scope: _UsageScope | None = None
        worker_error: str | None = None
        try:
            require(
                self.directory is not None
                and self.persona_id is not None
                and self.sleep_state_path is not None
                and self.prompts_path is not None,
                "SkillOptSystem.start_trajectory must be called first",
            )
            require(not self._frozen, "SkillOptSystem cannot learn after freeze")
            require(bool(messages), "learn_session requires non-empty messages")

            before = self.snapshot()
            candidate_run_dir = (self.directory / "runs" / f"skillopt-learn-{uuid.uuid4().hex}").resolve()
            candidate_run_dir.mkdir(parents=True, exist_ok=False)
            run_dir = candidate_run_dir
            scope = _UsageScope(run_dir / "calls.jsonl")
            cancel_guard = _CancelGuard()

            from skillopt_sleep.backend import CliBackend, _extract_json
            from skillopt_sleep.consolidate import task_content_key
            from skillopt_sleep.dream import dream_consolidate
            from skillopt_sleep.llm_miner import make_llm_miner
            from skillopt_sleep.mine import assign_splits, dedup_tasks
            from skillopt_sleep.state import SleepState
            from skillopt_sleep.types import SessionDigest, TaskRecord

            user_prompts = [m.content for m in messages if m.role == "user"]
            assistant_finals = [m.content for m in messages if m.role == "assistant"]
            tool_evidence = (
                format_tool_trace(sanitize_tool_trace(tool_trace, self._caller._secrets)) if tool_trace else None
            )
            digest = SessionDigest(
                session_id=session_id,
                project=f"persona:{self.persona_id}",
                user_prompts=user_prompts,
                assistant_finals=assistant_finals,
                feedback_signals=_detect_feedback_signals(
                    user_prompts,
                    assistant_finals,
                    _SKILLOPT_BASE_NEGATIVE_FEEDBACK,
                    _SKILLOPT_BASE_POSITIVE_FEEDBACK,
                ),
                n_user_turns=len(user_prompts),
                n_assistant_turns=len(assistant_finals),
            )

            backend_cls = _build_skillopt_backend_class(CliBackend)
            backend = backend_cls(self._caller, scope, self.prompts_path, cancel_guard=cancel_guard)

            def _sync_learn() -> tuple[str, str | None, dict[str, Any]]:
                cancel_guard.check()
                _ensure_skillopt_prompt_isolation()
                night_idx = 0
                try:
                    with _bind_skillopt_prompts_path(self.prompts_path):
                        sleep_state = SleepState.load(str(self.sleep_state_path))
                        night_idx = sleep_state.begin_night()
                        cancel_guard.check()
                        assert self.directory is not None

                        skill_text, memory_text = self._read_state()
                        history_tasks = self._read_tasks()

                        miner = make_llm_miner(backend, max_sessions=1, max_tasks=3)
                        with backend.mining_tool_evidence(tool_evidence):
                            raw_mined = miner([digest]) or []
                        cancel_guard.check()
                        if digest.user_prompts:
                            parsed_arr = _extract_json(backend.last_raw_reply, "array")
                            if not isinstance(parsed_arr, list) or not all(
                                _is_valid_mined_task_item(item) for item in parsed_arr
                            ):
                                err = scope.record_error(
                                    purpose="skillopt_miner",
                                    error="miner-parse-failed: response is not a valid JSON array of task objects",
                                    secrets=self._caller._secrets,
                                )
                                return (
                                    "failed",
                                    err,
                                    {
                                        "night": night_idx,
                                        "mined_tasks": [],
                                        "accepted": False,
                                        "gate_action": "miner_parse_failed",
                                    },
                                )

                        mined = dedup_tasks(raw_mined)
                        if not mined:
                            with self._state_lock:
                                cancel_guard.check()
                                write_json(
                                    self.directory / "sessions" / f"{night_idx:04d}-{_safe_name(session_id)}.json",
                                    {
                                        "session_id": session_id,
                                        "messages": [m.model_dump() for m in messages],
                                        "digest": digest.to_dict(),
                                    },
                                )
                            details = {
                                "night": night_idx,
                                "mined_tasks": [],
                                "accepted": False,
                                "gate_action": "no_tasks_mined",
                            }
                            return "completed", None, details

                        real_history = [
                            replace(t, origin="real", source_sessions=list(t.source_sessions))
                            for t in history_tasks
                        ]
                        real_mined = [
                            replace(t, origin="real", source_sessions=list(t.source_sessions))
                            for t in mined
                        ]
                        combined = dedup_tasks(real_mined + real_history)
                        distinct_keys = {task_content_key(t) for t in combined}
                        pool = assign_splits(combined, val_fraction=0.34, test_fraction=0.0, seed=42)
                        if len(distinct_keys) >= 2:
                            prior_exposure = sleep_state.data.get("split_exposure", {})

                            def _was_exposed_train(task: Any) -> bool:
                                proj_map = prior_exposure.get(task.project, {}) if isinstance(prior_exposure, dict) else {}
                                return proj_map.get(task.id) == "train"

                            surviving_val = [t for t in pool if t.split == "val" and not _was_exposed_train(t)]
                            if not surviving_val:
                                exposed_train_keys = {task_content_key(t) for t in pool if _was_exposed_train(t)}
                                unexposed = sorted(
                                    (
                                        t
                                        for t in pool
                                        if not _was_exposed_train(t) and task_content_key(t) not in exposed_train_keys
                                    ),
                                    key=lambda t: t.id,
                                )
                                if unexposed:
                                    chosen = unexposed[0]
                                    chosen_key = task_content_key(chosen)
                                    if any(task_content_key(t) != chosen_key for t in pool):
                                        chosen.split = "val"

                        sleep_state.protect_splits(pool)
                        prior_archive = [
                            TaskRecord.from_dict(d) for d in sleep_state.task_archive() if isinstance(d, dict)
                        ]

                        cancel_guard.check()
                        consolidation = dream_consolidate(
                            backend,
                            pool,
                            skill_text,
                            memory_text,
                            history_tasks=prior_archive,
                            recall_k=min(self.recall_k, len(prior_archive)),
                            dream_rollouts=1,
                            dream_factor=0,
                            edit_budget=self.edit_budget,
                            gate_metric="mixed",
                            gate_mixed_weight=0.5,
                            gate_mode="on",
                            evolve_skill=True,
                            evolve_memory=True,
                            night=night_idx,
                        )
                        cancel_guard.check()

                        judge_errors = backend.judge_errors
                        effective_accepted = bool(consolidation.accepted) and not judge_errors
                        effective_gate_action = (
                            "rejected_judge_error"
                            if (consolidation.accepted and judge_errors)
                            else consolidation.gate_action
                        )

                        with self._state_lock:
                            cancel_guard.check()
                            write_json(
                                self.directory / "sessions" / f"{night_idx:04d}-{_safe_name(session_id)}.json",
                                {
                                    "session_id": session_id,
                                    "messages": [m.model_dump() for m in messages],
                                    "digest": digest.to_dict(),
                                },
                            )
                            if not judge_errors:
                                self._write_tasks(pool)
                                sleep_state.data["task_archive"] = [
                                    t.to_dict() for t in pool if t.origin != "dream"
                                ][-300:]
                                sleep_state.record_night(
                                    {
                                        "night": night_idx,
                                        "session_id": session_id,
                                        "accepted": effective_accepted,
                                        "gate_action": effective_gate_action,
                                        "holdout_leaked": bool(consolidation.holdout_leaked),
                                        "n_tasks": len(pool),
                                    }
                                )
                                sleep_state.save()
                                if effective_accepted:
                                    self._write_state(consolidation.new_skill, consolidation.new_memory)

                        details = {
                            "night": night_idx,
                            "mined_tasks": [t.to_dict() for t in mined],
                            "accepted": effective_accepted,
                            "gate_action": effective_gate_action,
                            "baseline_score": consolidation.baseline_score,
                            "candidate_score": consolidation.candidate_score,
                            "holdout_leaked": bool(consolidation.holdout_leaked),
                            "judge_errors": judge_errors,
                            "applied_edits": [asdict(e) for e in consolidation.applied_edits] if effective_accepted else [],
                            "rejected_edits": [asdict(e) for e in consolidation.rejected_edits],
                            "unmatched_edits": [asdict(e) for e in consolidation.unmatched_edits],
                        }
                        return "completed", None, details
                except Exception as exc:
                    redacted = redact(str(exc), self._caller._secrets)
                    return "failed", redacted or type(exc).__name__, {"night": night_idx}

            loop = asyncio.get_running_loop()
            with self._caller.bind_loop(loop):
                worker_fut = loop.run_in_executor(None, _sync_learn)
                try:
                    status, worker_error, details = await asyncio.shield(worker_fut)
                except asyncio.CancelledError:
                    with self._state_lock:
                        cancel_guard.cancel()
                    await cancel_guard.wait_tasks()
                    while not worker_fut.done():
                        try:
                            await asyncio.shield(worker_fut)
                        except asyncio.CancelledError:
                            pass
                        except Exception:
                            break
                    await cancel_guard.wait_tasks()
                    raise
            error = _skillopt_learning_error(scope, worker_error) or None
            if status == "completed" and error is not None:
                status = "completed_with_errors"
            after = self.snapshot()
            usage = scope.usage
            write_json(
                run_dir / "learn.json",
                {
                    "session_id": session_id,
                    "status": status,
                    "error": error,
                    "snapshot_before": before.version,
                    "snapshot_after": after.version,
                    "usage": usage.model_dump(),
                    **details,
                },
            )
            return LearnRecord(
                session_id=session_id,
                before=before,
                after=after,
                status=status,  # type: ignore[arg-type]
                usage=usage,
                native_run_dir=str(run_dir),
                error=error,
            )
        except Exception as exc:
            redacted = redact(f"{type(exc).__name__}: {exc}", self._caller._secrets)
            self._last_learn_failure = SkillOptLearnFailure(
                session_id=session_id,
                native_run_dir=str(run_dir) if run_dir is not None else None,
                usage=scope.usage if scope is not None else TokenUsage(),
                error=_skillopt_learning_error(scope, worker_error, redacted),
            )
            raise

    async def freeze(self) -> Snapshot:
        self.last_respond_failure = None
        require(self.directory is not None, "SkillOptSystem.start_trajectory must be called first")
        snap = self.snapshot()
        if self._frozen:
            require(snap == self._frozen_snapshot, "SkillOptSystem state changed after freeze")
            return snap
        self._frozen = True
        self._frozen_snapshot = snap
        return snap
