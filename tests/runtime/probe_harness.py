"""Isolated PydanticAI + OpenAI SDK probe harness for T02 adoption verification."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import time
from typing import Any, Literal

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict

from pydantic_ai import (
    Agent,
    AgentRunResultEvent,
    ModelRetry,
    NativeOutput,
    RunContext,
    ToolOutput,
    capture_run_messages,
)
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelResponse, PartStartEvent, TextPart, ThinkingPart, ToolCallPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.openai import OpenAIProvider


class TargetDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_id: str
    rationale: str


@dataclass
class AttemptRecord:
    attempt_index: int
    timeout_remaining: float
    finish_reason: str | None
    thinking: str | None
    visible_text: str | None
    tool_calls: list[dict[str, Any]]
    usage_present: bool
    input_tokens: int
    output_tokens: int
    total_tokens: int
    provider_details: dict[str, Any] | None


@dataclass
class ProbeRunResult:
    output: Any
    result_event_count: int
    stream_events: list[Any]
    attempts: list[AttemptRecord]
    http_attempts: list[dict[str, Any]]
    all_messages: list[Any]
    run_requests: int
    run_input_tokens: int
    run_output_tokens: int
    run_total_tokens: int


class IncompleteResponseError(RuntimeError):
    def __init__(self, kind: Literal["truncated", "incomplete"], message: str):
        self.kind = kind
        super().__init__(message)


class ProbeCapability(AbstractCapability[Any]):
    """Enforce a shared cumulative deadline and capture every ModelResponse attempt."""

    def __init__(
        self,
        *,
        deadline: float,
        strict_finish: bool = False,
        expected_finish: frozenset[str] = frozenset({"stop", "tool_call"}),
    ) -> None:
        super().__init__()
        self.deadline = deadline
        self.strict_finish = strict_finish
        self.expected_finish = expected_finish
        self.attempts: list[AttemptRecord] = []
        self._pending_remaining = 0.0

    async def before_model_request(
        self, ctx: RunContext[Any], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("cumulative delivery deadline exhausted before request")
        self._pending_remaining = remaining
        settings = dict(request_context.model_settings or {})
        settings["timeout"] = remaining
        request_context.model_settings = settings
        return request_context

    async def after_model_request(
        self, ctx: RunContext[Any], *, request_context: ModelRequestContext, response: ModelResponse
    ) -> ModelResponse:
        thinking = [p.content for p in response.parts if isinstance(p, ThinkingPart)]
        texts = [p.content for p in response.parts if isinstance(p, TextPart)]
        tools = [
            {"id": p.tool_call_id, "name": p.tool_name, "args": p.args}
            for p in response.parts
            if isinstance(p, ToolCallPart)
        ]
        self.attempts.append(AttemptRecord(
            attempt_index=len(self.attempts),
            timeout_remaining=self._pending_remaining,
            finish_reason=response.finish_reason,
            thinking="\n".join(thinking) if thinking else None,
            visible_text="".join(texts) if texts else None,
            tool_calls=tools,
            usage_present=response.usage.has_values(),
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            total_tokens=response.usage.total_tokens,
            provider_details=response.provider_details,
        ))
        if self.strict_finish and response.finish_reason != "content_filter":
            if response.finish_reason == "length":
                raise IncompleteResponseError("truncated", "model response truncated (finish_reason=length)")
            if response.finish_reason not in self.expected_finish:
                raise IncompleteResponseError("incomplete", f"missing/unexpected finish_reason={response.finish_reason!r}")
        return response


@dataclass
class RoleSpec:
    base_url: str
    api_key: str
    model: str
    stream: bool = True
    output_mode: Literal["native", "tool", "text"] = "native"
    temperature: float | None = None
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] | None = None
    timeout_seconds: float = 10.0
    max_retries: int = 0
    max_repair_attempts: int = 2
    strict_finish: bool = False


async def run_probe_call(
    role: RoleSpec,
    *,
    system_prompt: str,
    user_prompt: str,
    output_model: type[BaseModel] | None = TargetDecision,
    allowed_ids: set[str] | None = None,
    tool_name: str = "submit_decision",
    trace_out: dict[str, Any] | None = None,
    text_started: asyncio.Event | None = None,
) -> ProbeRunResult:
    http_attempts: list[dict[str, Any]] = []

    async def on_http_request(request: httpx.Request) -> None:
        http_attempts.append({
            "retry_count": int(request.headers.get("x-stainless-retry-count", "0")),
            "url": str(request.url),
            "started_at": time.monotonic(),
        })

    settings: OpenAIChatModelSettings = {}
    if role.temperature is not None:
        settings["temperature"] = role.temperature
    if role.reasoning_effort is not None:
        settings["openai_reasoning_effort"] = role.reasoning_effort

    deadline = time.monotonic() + role.timeout_seconds
    expected_finish = frozenset({"tool_call", "stop"}) if role.output_mode == "tool" else frozenset({"stop"})
    capability = ProbeCapability(deadline=deadline, strict_finish=role.strict_finish, expected_finish=expected_finish)

    if role.output_mode == "text":
        output_spec: Any = str
    elif role.output_mode == "native":
        assert output_model is not None
        output_spec = NativeOutput(output_model, strict=True)
    else:
        assert output_model is not None
        output_spec = ToolOutput(output_model, name=tool_name, strict=True)

    async with httpx.AsyncClient(event_hooks={"request": [on_http_request]}) as http_client:
        client = AsyncOpenAI(
            base_url=role.base_url, api_key=role.api_key,
            max_retries=role.max_retries, timeout=role.timeout_seconds, http_client=http_client,
        )
        model = OpenAIChatModel(role.model, provider=OpenAIProvider(openai_client=client))
        agent: Agent[None, Any] = Agent(
            model,
            output_type=output_spec,
            instructions=system_prompt,
            retries={"output": role.max_repair_attempts, "tools": role.max_repair_attempts},
            capabilities=[capability],
        )

        if allowed_ids is not None and role.output_mode != "text":
            @agent.output_validator
            def _check_id(value: TargetDecision) -> TargetDecision:
                if value.target_id not in allowed_ids:
                    allowed = ", ".join(sorted(allowed_ids))
                    raise ModelRetry(f"Unknown target_id {value.target_id!r}; choose one of: {allowed}")
                return value

        stream_events: list[Any] = []
        result_events: list[AgentRunResultEvent[Any]] = []
        with capture_run_messages() as captured_messages:
            if trace_out is not None:
                trace_out["attempts"] = capability.attempts
                trace_out["http_attempts"] = http_attempts
                trace_out["messages"] = captured_messages
            async with asyncio.timeout(role.timeout_seconds):
                if role.stream:
                    async with agent.run_stream_events(user_prompt, model_settings=settings) as events:
                        async for event in events:
                            if isinstance(event, AgentRunResultEvent):
                                result_events.append(event)
                            else:
                                stream_events.append(event)
                                if text_started is not None and isinstance(event, PartStartEvent):
                                    if isinstance(event.part, TextPart) and event.part.content:
                                        text_started.set()
                    assert len(result_events) == 1
                    run_result = result_events[0].result
                else:
                    run_result = await agent.run(user_prompt, model_settings=settings)

        usage = run_result.usage
        return ProbeRunResult(
            output=run_result.output,
            result_event_count=len(result_events),
            stream_events=stream_events,
            attempts=capability.attempts,
            http_attempts=http_attempts,
            all_messages=list(captured_messages),
            run_requests=usage.requests,
            run_input_tokens=usage.input_tokens,
            run_output_tokens=usage.output_tokens,
            run_total_tokens=usage.total_tokens,
        )
