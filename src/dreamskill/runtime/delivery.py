"""Typed 4-role model runtime built on pydantic-ai-slim[openai]==2.31.1."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
import json
import time
from typing import Any, TypeVar

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel
from pydantic_ai import Agent, AgentRunResultEvent, ModelRetry, NativeOutput, ToolOutput, capture_run_messages
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.openai import OpenAIChatModelSettings
from pydantic_ai.providers.openai import OpenAIProvider

from dreamskill.config import (
    ROLE_NAMES,
    AppConfig,
    DataError,
    RoleConfig,
    RoleName,
    collect_secrets,
    resolve_credential,
)
from dreamskill.contracts.conversation import InputMessage
from dreamskill.contracts.runs import CallRecord
from dreamskill.contracts.types import RunFailure, TokenUsage
from dreamskill.runtime.openai_adapter import (
    ACTIVE_TRACE,
    CallTrace,
    DeliveryCapability,
    DeliveryMode,
    DreamSkillOpenAIChatModel,
    RawTerminationError,
    RetryableOutput,
    build_traced_http_client,
    explicit_openai_profile,
    json_safe,
)
from dreamskill.json_input import model_json_text, read_json
from dreamskill.runtime.delivery_errors import _ValidatorBugError, _classify_error, _recover_partial_response
from dreamskill.runtime.tool_loop import ToolCallbackError, ToolLoop
from dreamskill.runtime.types import (
    CallArchiveError, CallSpec, ChatMessage, ModelCallError, ToolExecutor, ToolInput,
    normalize_messages, normalize_tools,
)
from dreamskill.storage.runs import RunArchive, redact, timestamp

T = TypeVar("T", bound=BaseModel)
type TransportFactory = Callable[[RoleName, CallSpec], httpx.AsyncBaseTransport]


def _build_pydantic_inputs(messages: tuple[ChatMessage, ...]) -> tuple[str | None, list[ModelMessage]]:
    """Map normalized ChatMessages into PydanticAI (user_prompt, message_history) preserving exact order."""
    if messages[-1].role == "user":
        user_prompt: str | None = messages[-1].content
        prefix = messages[:-1]
    else:
        user_prompt = None
        prefix = messages

    history: list[ModelMessage] = []
    for msg in prefix:
        if msg.role == "system":
            history.append(ModelRequest(parts=[SystemPromptPart(content=msg.content)]))
        elif msg.role == "user":
            history.append(ModelRequest(parts=[UserPromptPart(content=msg.content)]))
        else:
            history.append(ModelResponse(parts=[TextPart(content=msg.content)]))
    return user_prompt, history


class _RoleClient:
    """Pooled per-role httpx + AsyncOpenAI + DreamSkillOpenAIChatModel bundle."""

    def __init__(self, role_config: RoleConfig, api_key: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.role_config = role_config
        self.http_client = build_traced_http_client(transport)
        self.openai_client = AsyncOpenAI(
            base_url=role_config.base_url,
            api_key=api_key,
            max_retries=role_config.max_retries,
            timeout=role_config.timeout_seconds,
            http_client=self.http_client,
        )
        self.model = DreamSkillOpenAIChatModel(
            role_config.model,
            provider=OpenAIProvider(openai_client=self.openai_client),
            profile=explicit_openai_profile(),
        )

    async def aclose(self) -> None:
        await self.openai_client.close()
        await self.http_client.aclose()


class ModelRuntime:
    """Role-aware text and structured model delivery with shared deadlines and credential-safe archiving."""

    def __init__(
        self,
        config: AppConfig | Mapping[RoleName, RoleConfig],
        *,
        archive: RunArchive | None = None,
        roles: Sequence[RoleName] | None = None,
        env: Mapping[str, str] | None = None,
        transport_factory: TransportFactory | None = None,
    ) -> None:
        self._transport_factory = transport_factory
        self._app_config = config if isinstance(config, AppConfig) else None
        self._preset_roles: dict[RoleName, RoleConfig] = {}
        if isinstance(config, Mapping):
            for name, cfg in config.items():
                if name not in ROLE_NAMES or not isinstance(cfg, RoleConfig) or cfg.role != name:
                    raise DataError(f"invalid role config mapping entry for {name!r}")
                self._preset_roles[name] = cfg
        elif not isinstance(config, AppConfig):
            raise DataError("ModelRuntime requires AppConfig or Mapping[RoleName, RoleConfig]")

        if transport_factory is not None:
            env = {}
        self._env = dict(env) if env is not None else None
        self._archive = archive
        self._entered = False
        self._closed = False
        self._clients: dict[RoleName, _RoleClient] = {}
        self._effective_roles: dict[RoleName, RoleConfig] = {}
        self._call_records: dict[str, CallRecord] = {}
        self._active_call_ids: set[str] = set()
        self._usage = TokenUsage()

        if roles is not None:
            for role in roles:
                self.role_config(role)

        env_names = (
            self._app_config.configured_api_key_envs()
            if self._app_config is not None
            else tuple(dict.fromkeys(cfg.api_key_env for cfg in self._preset_roles.values()))
        )
        self._secrets: tuple[str, ...] = collect_secrets(
            self._preset_roles.values(), api_key_envs=env_names, env=self._env
        )
        if self._archive is not None and self._secrets:
            self._archive.register_secrets(self._secrets)

    async def __aenter__(self) -> ModelRuntime:
        if self._closed:
            raise DataError("cannot re-enter a closed ModelRuntime")
        self._entered = True
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        self._closed = True
        clients = list(self._clients.values())
        self._clients.clear()
        for bundle in clients:
            await bundle.aclose()

    @property
    def usage(self) -> TokenUsage:
        return self._usage

    @property
    def effective_roles(self) -> dict[RoleName, RoleConfig]:
        return dict(self._effective_roles)

    @property
    def call_records(self) -> dict[str, CallRecord]:
        return dict(self._call_records)

    @property
    def secrets(self) -> tuple[str, ...]:
        return self._secrets

    def role_config(self, role: RoleName) -> RoleConfig:
        if role not in ROLE_NAMES:
            raise DataError(f"unknown model role: {role!r}")
        if role in self._preset_roles:
            return self._preset_roles[role]
        assert self._app_config is not None
        resolved = self._app_config.resolve_role(role)
        self._preset_roles[role] = resolved
        return resolved

    def _register_secret(self, value: str) -> None:
        if value not in self._secrets:
            self._secrets = (*self._secrets, value)
        if self._archive is not None:
            self._archive.register_secrets((value,))

    def _acquire_client(self, config: RoleConfig, api_key: str, call: CallSpec) -> tuple[_RoleClient, bool]:
        if self._transport_factory is not None:
            return _RoleClient(config, api_key, self._transport_factory(config.role, call)), True
        if not self._entered:
            return _RoleClient(config, api_key), True
        if config.role not in self._clients:
            self._clients[config.role] = _RoleClient(config, api_key)
        return self._clients[config.role], False

    async def text(
        self,
        role: RoleName,
        messages: Sequence[ChatMessage | InputMessage | Mapping[str, Any]],
        *,
        call: CallSpec,
        deadline: float | None = None,
    ) -> str:
        """Deliver visible text, retrying confirmed empty and truncated completions."""
        result = await self._deliver(
            role=role,
            messages=messages,
            mode="text",
            output_type=None,
            validate=None,
            call=call,
            tool_name=None,
            deadline=deadline,
        )
        assert isinstance(result, str)
        return result

    async def structured(
        self,
        role: RoleName,
        messages: Sequence[ChatMessage | InputMessage | Mapping[str, Any]],
        output_type: type[T],
        *,
        validate: Callable[[T], None] | None = None,
        call: CallSpec,
        tool_name: str | None = None,
        deadline: float | None = None,
    ) -> T:
        """Deliver a schema-validated and domain-validated structured object with bounded output repair.

        ``validate`` is validation-only: it receives a deep copy of the parsed ``output_type``
        instance, raises ``ValueError`` (including ``DataError``) to request output repair, and
        must return ``None`` without mutating or replacing the model result.
        """
        if role == "responder":
            raise DataError("responder role uses text delivery and does not support structured output")
        if not (isinstance(output_type, type) and issubclass(output_type, BaseModel)):
            raise DataError("output_type must be a Pydantic BaseModel subclass")
        if validate is not None and not callable(validate):
            raise DataError("validate must be a callable returning None or None")
        cfg = self.role_config(role)
        assert cfg.output_mode is not None
        return await self._deliver(
            role=role,
            messages=messages,
            mode=cfg.output_mode,
            output_type=output_type,
            validate=validate,
            call=call,
            tool_name=tool_name,
            deadline=deadline,
        )

    async def text_with_tools(
        self,
        role: RoleName,
        messages: Sequence[ChatMessage | InputMessage | Mapping[str, Any]],
        *,
        tools: Sequence[ToolInput],
        tool_executor: ToolExecutor | None,
        max_tool_calls: int,
        tool_prompt: Callable[[int], str] | None = None,
        call: CallSpec,
        deadline: float | None = None,
    ) -> str:
        """Deliver one text response, replaying native tool calls and their observations."""
        specs = normalize_tools(tools, tool_executor, max_tool_calls)
        if not specs or tool_executor is None:
            raise DataError("text_with_tools requires tools and a tool_executor")
        result = await self._deliver(
            role=role, messages=messages, mode="tool", output_type=None, validate=None,
            call=call, tool_name=None, deadline=deadline,
            tool_loop=ToolLoop(specs, tool_executor, max_tool_calls, tool_prompt),
        )
        assert isinstance(result, str)
        return result

    def _build_record(
        self,
        *,
        call: CallSpec,
        role_config: RoleConfig,
        status: str,
        started_at: str,
        finished_at: str | None,
        trace: CallTrace,
        result: Any = None,
        error: RunFailure | None = None,
    ) -> CallRecord:
        run_id = self._archive.run_id if self._archive is not None else "in-memory"
        return CallRecord(
            call_id=call.call_id,
            run_id=run_id,
            kind=call.kind,
            stage=call.stage,
            action=call.action,
            role=role_config.role,
            decision_id=call.decision_id,
            round_number=call.round_number,
            task_id=call.task_id,
            repeat_index=call.repeat_index,
            effective_config=role_config,
            status=status,  # type: ignore[arg-type]
            started_at=started_at,
            finished_at=finished_at,
            attempts=[attempt.to_call_attempt() for attempt in trace.attempts],
            usage=trace.total_usage(),
            result=result,
            error=error,
        )

    async def _deliver(
        self,
        *,
        role: RoleName,
        messages: Sequence[ChatMessage | InputMessage | Mapping[str, Any]],
        mode: DeliveryMode,
        output_type: type[BaseModel] | None,
        validate: Callable[[Any], None] | None,
        call: CallSpec,
        tool_name: str | None,
        deadline: float | None,
        tool_loop: ToolLoop | None = None,
    ) -> Any:
        if self._closed:
            raise DataError("ModelRuntime is closed")
        if not isinstance(call, CallSpec):
            raise DataError("call must be a CallSpec instance")
        if call.call_id in self._call_records or call.call_id in self._active_call_ids:
            raise DataError(f"duplicate call_id in runtime: {call.call_id!r}")

        normalized = normalize_messages(messages)
        role_config = self.role_config(role)
        api_key = "managed"
        if self._transport_factory is None:
            api_key = resolve_credential(role_config, env=self._env)
            self._register_secret(api_key)
        self._effective_roles[role] = role_config

        effective_deadline = time.monotonic() + role_config.timeout_seconds if deadline is None else deadline
        started_at = timestamp()
        trace = CallTrace(
            mode=mode,
            streamed=role_config.stream,
            stage=call.stage,
            call_id=call.call_id,
            deadline=effective_deadline,
            secrets=self._secrets,
        )

        self._active_call_ids.add(call.call_id)
        if self._archive is not None:
            initial = self._build_record(
                call=call,
                role_config=role_config,
                status="running",
                started_at=started_at,
                finished_at=None,
                trace=trace,
            )
            try:
                self._archive.write_call(initial)
            except Exception as archive_exc:
                self._active_call_ids.discard(call.call_id)
                safe_msg = redact(str(archive_exc) or type(archive_exc).__name__, self._secrets)
                raise CallArchiveError(initial, archive_exc, archive_message=safe_msg) from archive_exc

        max_repairs = role_config.max_repair_attempts
        if effective_deadline <= time.monotonic():
            failure = RunFailure(
                kind="timeout",
                message="shared delivery deadline already exhausted before request",
                stage=call.stage,
                call_id=call.call_id,
            )
            try:
                record = self._finalize_and_archive(
                    call=call,
                    role_config=role_config,
                    status="failed",
                    started_at=started_at,
                    trace=trace,
                    error=failure,
                )
            finally:
                self._active_call_ids.discard(call.call_id)
            raise ModelCallError(failure, record)

        bundle, ephemeral = self._acquire_client(role_config, api_key, call)
        settings: OpenAIChatModelSettings = {}
        if role_config.temperature is not None:
            settings["temperature"] = role_config.temperature
        if role_config.reasoning_effort is not None:
            settings["openai_reasoning_effort"] = role_config.reasoning_effort

        if output_type is None:
            output_spec: Any = str
        elif mode == "native":
            output_spec = NativeOutput(output_type, strict=True)
        else:
            output_spec = ToolOutput(output_type, name=tool_name or output_type.__name__, strict=True)

        agent: Agent[None, Any] | None = None if tool_loop is not None else Agent(
            bundle.model,
            output_type=output_spec,
            retries={"output": max_repairs, "tools": max_repairs},
            capabilities=[DeliveryCapability(trace, max_repairs)],
        )

        if output_type is not None:
            assert agent is not None

            @agent.output_validator
            def _validate_structured(value: Any) -> Any:
                attempt = trace.current
                original_json: str | None = None
                try:
                    if attempt is not None:
                        if mode == "native" and attempt.text_parts:
                            read_json(model_json_text("".join(attempt.text_parts)))
                        elif mode == "tool":
                            for tool in attempt.tool_calls_by_index.values():
                                if tool["arguments"]:
                                    read_json(model_json_text(tool["arguments"]))
                    if isinstance(value, BaseModel):
                        dumped = value.model_dump(mode="json")
                        original_json = json.dumps(dumped, ensure_ascii=False, sort_keys=True, default=str)
                        if attempt is not None:
                            attempt.parsed_output = json_safe(dumped)
                    if validate is None:
                        return value
                    candidate = value.model_copy(deep=True) if isinstance(value, BaseModel) else value
                    returned = validate(candidate)
                except (ValueError, ModelRetry) as exc:
                    reason = exc.message if isinstance(exc, ModelRetry) else str(exc)
                    if trace.current is not None:
                        trace.current.validation_error = reason
                    raise ModelRetry(reason) from exc
                except Exception as exc:
                    raise _ValidatorBugError(exc) from exc
                if returned is not None:
                    raise _ValidatorBugError(
                        TypeError(f"structured output validator must return None; got {type(returned).__name__}")
                    )
                if isinstance(candidate, BaseModel):
                    try:
                        after_json = json.dumps(
                            candidate.model_dump(mode="json"), ensure_ascii=False, sort_keys=True, default=str
                        )
                    except Exception as exc:
                        raise _ValidatorBugError(
                            TypeError(f"structured output validator corrupted parsed model output: {exc}")
                        ) from exc
                    if after_json != original_json:
                        raise _ValidatorBugError(
                            TypeError("structured output validator must not mutate the parsed model output")
                        )
                return value

        history_len = 0
        token = ACTIVE_TRACE.set(trace)
        captured_messages: list[ModelMessage] = []
        try:
            remaining_budget = max(0.0, effective_deadline - time.monotonic())
            async with asyncio.timeout(remaining_budget):
                if tool_loop is not None:
                    output = await tool_loop.run(bundle.openai_client, role_config, normalized, trace)
                else:
                    assert agent is not None
                    messages_to_send = normalized
                    while True:
                        user_prompt, history = _build_pydantic_inputs(messages_to_send)
                        history_len = len(history)
                        try:
                            with capture_run_messages() as captured_messages:
                                if role_config.stream:
                                    result_events: list[AgentRunResultEvent[Any]] = []
                                    async with agent.run_stream_events(
                                        user_prompt, message_history=history or None, model_settings=settings
                                    ) as events:
                                        async for event in events:
                                            if isinstance(event, AgentRunResultEvent):
                                                result_events.append(event)
                                    if len(result_events) != 1:
                                        raise RawTerminationError(
                                            "incomplete", f"expected 1 streamed result, got {len(result_events)}",
                                        )
                                    output = result_events[0].result.output
                                else:
                                    result = await agent.run(
                                        user_prompt, message_history=history or None, model_settings=settings
                                    )
                                    output = result.output
                            break
                        except RetryableOutput as error:
                            if not trace.retry_output(error, max_repairs):
                                raise
                            first = normalized[0]
                            if first.role == "system":
                                prompt = first.model_copy(update={"content": first.content + "\n\n" + error.feedback})
                                messages_to_send = (prompt, *normalized[1:])
                            else:
                                messages_to_send = (ChatMessage(role="system", content=error.feedback), *normalized)
        except (_ValidatorBugError, ToolCallbackError) as wrapper:
            safe_message = redact(str(wrapper.original) or type(wrapper.original).__name__, self._secrets)
            failure = RunFailure(kind="validator_error", message=safe_message, stage=call.stage, call_id=call.call_id)
            trace.finalize_current(status="failed", error=failure)
            self._finalize_and_archive(
                call=call, role_config=role_config, status="failed", started_at=started_at,
                trace=trace, error=failure, original_error=wrapper.original,
            )
            raise wrapper.original from None
        except asyncio.CancelledError as exc:
            _recover_partial_response(exc, captured_messages, trace, history_len=history_len)
            failure = RunFailure(kind="cancelled", message="model call cancelled", stage=call.stage, call_id=call.call_id)
            trace.finalize_current(status="cancelled", error=failure)
            self._finalize_and_archive(
                call=call, role_config=role_config, status="cancelled", started_at=started_at,
                trace=trace, error=failure, cancelled=exc,
            )
            raise
        except Exception as exc:
            _recover_partial_response(exc, captured_messages, trace, history_len=history_len)
            kind, raw_message = _classify_error(exc, trace, max_repairs=max_repairs)
            safe_message = redact(raw_message, self._secrets)
            attempt_msg = (
                redact(trace.current.validation_error, self._secrets)
                if trace.current is not None and trace.current.validation_error and kind == "repair_exhausted"
                else safe_message
            )
            attempt_kind = "invalid_output" if kind == "repair_exhausted" else kind
            trace.finalize_current(
                status="failed",
                error=RunFailure(kind=attempt_kind, message=attempt_msg, stage=call.stage, call_id=call.call_id),
            )
            failure = RunFailure(kind=kind, message=safe_message, stage=call.stage, call_id=call.call_id)
            record = self._finalize_and_archive(
                call=call, role_config=role_config, status="failed", started_at=started_at,
                trace=trace, error=failure, original_error=exc,
            )
            raise ModelCallError(failure, record) from exc
        else:
            trace.finalize_current(status="succeeded")
            serialized_result = json_safe(output.model_dump(mode="json")) if isinstance(output, BaseModel) else output
            self._finalize_and_archive(
                call=call, role_config=role_config, status="succeeded", started_at=started_at,
                trace=trace, result=serialized_result,
            )
            return output
        finally:
            ACTIVE_TRACE.reset(token)
            self._active_call_ids.discard(call.call_id)
            if ephemeral:
                await bundle.aclose()

    def _finalize_and_archive(
        self,
        *,
        call: CallSpec,
        role_config: RoleConfig,
        status: str,
        started_at: str,
        trace: CallTrace,
        result: Any = None,
        error: RunFailure | None = None,
        original_error: BaseException | None = None,
        cancelled: asyncio.CancelledError | None = None,
    ) -> CallRecord:
        record = self._build_record(
            call=call,
            role_config=role_config,
            status=status,
            started_at=started_at,
            finished_at=timestamp(),
            trace=trace,
            result=result,
            error=error,
        )
        self._call_records[call.call_id] = record
        self._usage = self._usage + record.usage
        if self._archive is not None:
            try:
                self._archive.write_call(record)
            except Exception as archive_exc:
                safe_msg = redact(str(archive_exc) or type(archive_exc).__name__, self._secrets)
                if cancelled is not None:
                    cancelled.add_note(f"Could not save call archive {call.call_id}: {safe_msg}")
                    return record
                raise CallArchiveError(
                    record,
                    archive_exc,
                    original_error=original_error,
                    archive_message=safe_msg,
                ) from archive_exc
        return record
