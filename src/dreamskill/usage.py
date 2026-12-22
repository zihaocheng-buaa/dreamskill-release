"""Public read-only use() API: select pinned skills from a formal snapshot and answer."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any
import uuid

from pydantic import ValidationError

from dreamskill.config import (
    AppConfig,
    DataError,
    RoleConfig,
    RoleName,
    collect_secrets,
    resolve_credential,
)
from dreamskill.contracts.errors import UseErrorDetails, UseRunError
from dreamskill.contracts.conversation import InputMessage, Message, SelectedSkill, ToolActivity
from dreamskill.contracts.runs import EffectiveRunConfig, UseRun
from dreamskill.contracts.types import Ablation, RunFailure, SkillSelection, TokenUsage, UseRequest
from dreamskill.execution import respond
from dreamskill.retrieval import recalled_skills
from dreamskill.runtime import CallArchiveError, CallSpec, ModelCallError, ModelRuntime
from dreamskill.runtime.delivery import TransportFactory
from dreamskill.runtime.tool_loop import parse_tool_arguments
from dreamskill.runtime.types import ToolExecutor, ToolInput, normalize_tools
from dreamskill.selection import select
from dreamskill.storage.library import (
    DEFAULT_LIBRARY_ID,
    load_library,
    load_or_init_personal,
    storage_id,
)
from dreamskill.storage.runs import RunArchive, redact, timestamp

type ContextMessage = InputMessage | Message | Mapping[str, Any]


def _normalize_use_request(
    request: Any, context: Sequence[ContextMessage] | None
) -> tuple[UseRequest, list[InputMessage]]:
    """Validate and deep-copy caller request/context before touching storage or models."""
    if type(request) is not str or not request.strip():
        raise DataError("use request must be a nonempty string")
    if context is None:
        normalized_context: list[InputMessage] = []
    elif isinstance(context, (str, bytes, Mapping)) or not isinstance(context, Sequence):
        raise DataError("use context must be a sequence of user/assistant messages or None")
    else:
        normalized_context = []
        for idx, item in enumerate(context):
            try:
                if isinstance(item, (InputMessage, Message)):
                    normalized_context.append(InputMessage(role=item.role, content=item.content))
                elif isinstance(item, Mapping):
                    normalized_context.append(InputMessage.model_validate(dict(item), strict=True))
                else:
                    raise DataError(f"context[{idx}] must be an InputMessage, Message or mapping")
            except ValidationError as exc:
                raise DataError(f"invalid context[{idx}]: {exc}") from exc
    try:
        submitted = UseRequest(request=request, context=normalized_context)
    except ValidationError as exc:
        raise DataError(f"invalid use request: {exc}") from exc
    messages = [*submitted.context, InputMessage(role="user", content=submitted.request)]
    return submitted, messages


def _use_io_error(
    *,
    run_id: str,
    run_dir: Any,
    library_id: str,
    snapshot_id: str | None,
    usage: TokenUsage,
    selection: SkillSelection | None,
    response: str | None,
    error: RunFailure | None,
    archive_error: str,
) -> UseRunError:
    details = UseErrorDetails(
        run_id=run_id,
        run_dir=run_dir,
        library_id=library_id,
        snapshot_id=snapshot_id,
        usage=usage,
        selection=selection,
        response=response,
        error=error or RunFailure(kind="io_error", message=archive_error, stage="use"),
        archive_error=archive_error,
    )
    return UseRunError(details)


async def use(
    config: AppConfig,
    *,
    request: str,
    context: Sequence[ContextMessage] | None = None,
    library_id: str = DEFAULT_LIBRARY_ID,
    tools: Sequence[ToolInput] | None = None,
    tool_executor: ToolExecutor | None = None,
    max_tool_calls: int = 20,
    transport_factory: TransportFactory | None = None,
    ablation: Ablation | None = None,
) -> UseRun:
    """Select skills from one library snapshot and answer without learning.

    When tools are supplied, the executor handles each valid call and returns its observation.
    After max_tool_calls invocations, the responder synthesizes the answer without further calls.
    An optional per-call transport supplies its own credentials.
    """
    if not isinstance(config, AppConfig):
        raise DataError("config must be a validated AppConfig")
    resolved_library_id = storage_id(library_id)
    submitted, input_messages = _normalize_use_request(request, context)
    tool_specs = normalize_tools(tools, tool_executor, max_tool_calls)

    responder_cfg = config.resolve_role("responder")
    if transport_factory is None:
        resolve_credential(responder_cfg)

    if resolved_library_id == DEFAULT_LIBRARY_ID:
        library = load_or_init_personal(config.libraries_dir)
    else:
        library = load_library(config.libraries_dir, resolved_library_id)

    active_roles: dict[RoleName, RoleConfig] = {}
    if library.skills and not (ablation and ablation.variant == "bm25"):
        selector_cfg = config.resolve_role("skill_selector")
        if transport_factory is None:
            resolve_credential(selector_cfg)
        active_roles["skill_selector"] = selector_cfg
    active_roles["responder"] = responder_cfg

    secrets = ()
    if transport_factory is None:
        secrets = collect_secrets(active_roles.values(), api_key_envs=config.configured_api_key_envs())
    effective_config = EffectiveRunConfig(roles=active_roles, ablation=ablation)
    snapshot_id = library.snapshot.snapshot_id
    run_id = f"use-{uuid.uuid4().hex}"
    started_at = timestamp()

    try:
        archive = RunArchive.create(config.runs_dir, run_id=run_id, secrets=secrets)
    except Exception as exc:
        safe_msg = redact(str(exc) or type(exc).__name__, secrets)
        raise _use_io_error(
            run_id=run_id,
            run_dir=None,
            library_id=resolved_library_id,
            snapshot_id=snapshot_id,
            usage=TokenUsage(),
            selection=None,
            response=None,
            error=None,
            archive_error=safe_msg,
        ) from exc

    input_payload = {
        "library_id": resolved_library_id,
        "snapshot_id": snapshot_id,
        "request": submitted.request,
        "context": [m.model_dump(mode="json") for m in submitted.context],
        "input_messages": [m.model_dump(mode="json") for m in input_messages],
        "skills": [{"skill_id": s.skill_id, "version": s.version} for s in library.skills],
    }
    if tool_specs:
        input_payload["tools"] = [tool.to_openai_tool() for tool in tool_specs]
        input_payload["max_tool_calls"] = max_tool_calls
    running_record = UseRun(
        run_id=run_id,
        run_dir=archive.run_dir,
        library_id=resolved_library_id,
        snapshot_id=snapshot_id,
        status="running",
        input_messages=input_messages,
        selection=None,
        response=None,
        respond_call_id=None,
        usage=TokenUsage(),
        error=None,
        effective_config=effective_config,
        started_at=started_at,
        finished_at=None,
    )
    try:
        archive.write_input(input_payload)
        archive.write_run(running_record)
    except Exception as exc:
        safe_msg = redact(str(exc) or type(exc).__name__, secrets)
        raise _use_io_error(
            run_id=run_id,
            run_dir=archive.run_dir,
            library_id=resolved_library_id,
            snapshot_id=snapshot_id,
            usage=TokenUsage(),
            selection=None,
            response=None,
            error=None,
            archive_error=safe_msg,
        ) from exc

    selection: SkillSelection | None = None
    respond_call_id: str | None = None
    runtime = ModelRuntime(active_roles, archive=archive, transport_factory=transport_factory)
    try:
        async with runtime:
            selection = await select(
                input_messages,
                library,
                runtime,
                ablation=ablation,
                call=CallSpec(call_id="select", kind="use", stage="use", action="select"),
            )
            if selection.blocks_response:
                outcome = UseRun(
                    run_id=run_id,
                    run_dir=archive.run_dir,
                    library_id=resolved_library_id,
                    snapshot_id=snapshot_id,
                    status="selection_failed",
                    input_messages=input_messages,
                    selection=selection,
                    response=None,
                    respond_call_id=None,
                    usage=runtime.usage,
                    error=selection.error,
                    effective_config=effective_config,
                    started_at=started_at,
                    finished_at=timestamp(),
                )
            else:
                respond_call_id = "respond"
                try:
                    answer = await respond(
                        input_messages,
                        selection.skills,
                        runtime,
                        call=CallSpec(
                            call_id=respond_call_id, kind="use", stage="use", action="respond"
                        ),
                        tools=tool_specs,
                        neutral_context=ablation is not None,
                        tool_executor=tool_executor,
                        max_tool_calls=max_tool_calls,
                    )
                except ModelCallError as exc:
                    outcome = UseRun(
                        run_id=run_id,
                        run_dir=archive.run_dir,
                        library_id=resolved_library_id,
                        snapshot_id=snapshot_id,
                        status="execution_failed",
                        input_messages=input_messages,
                        selection=selection,
                        response=None,
                        respond_call_id=respond_call_id,
                        usage=runtime.usage,
                        error=exc.failure,
                        effective_config=effective_config,
                        started_at=started_at,
                        finished_at=timestamp(),
                    )
                else:
                    activity = []
                    if tool_specs:
                        for attempt in runtime.call_records[respond_call_id].attempts:
                            if attempt.status != "succeeded" or not attempt.tool_calls:
                                continue
                            results = attempt.parsed_output["tool_results"]
                            for call, result in zip(attempt.tool_calls, results, strict=True):
                                try:
                                    arguments = parse_tool_arguments(call["arguments"], None)
                                except (ValueError, RecursionError):
                                    arguments = call["arguments"]
                                activity.append(ToolActivity(
                                    call_id=result["call_id"], name=result["name"], arguments=arguments,
                                    output=result["content"], is_error=result["is_error"],
                                ))
                    outcome = UseRun(
                        run_id=run_id,
                        run_dir=archive.run_dir,
                        library_id=resolved_library_id,
                        snapshot_id=snapshot_id,
                        status="completed",
                        input_messages=input_messages,
                        selection=selection,
                        candidate_skills=[
                            SelectedSkill(skill_id=s.skill_id, version=s.version, name=s.name)
                            for s in recalled_skills(selection.retrieval, library.skills)
                        ],
                        tool_activity=activity,
                        response=answer,
                        respond_call_id=respond_call_id,
                        usage=runtime.usage,
                        error=None,
                        effective_config=effective_config,
                        started_at=started_at,
                        finished_at=timestamp(),
                    )
    except asyncio.CancelledError as exc:
        cancelled_record = UseRun(
            run_id=run_id,
            run_dir=archive.run_dir,
            library_id=resolved_library_id,
            snapshot_id=snapshot_id,
            status="cancelled",
            input_messages=input_messages,
            selection=selection,
            response=None,
            respond_call_id=respond_call_id,
            usage=runtime.usage,
            error=RunFailure(kind="cancelled", message="use run cancelled", stage="use"),
            effective_config=effective_config,
            started_at=started_at,
            finished_at=timestamp(),
        )
        try:
            archive.write_run(cancelled_record)
        except Exception as save_exc:
            safe_save = redact(str(save_exc) or type(save_exc).__name__, secrets)
            exc.add_note(f"Could not save cancelled use run state: {safe_save}")
        raise
    except CallArchiveError as exc:
        result = exc.call_record.result
        known_response = (
            result if exc.call_record.action == "respond"
            and exc.call_record.status == "succeeded" and isinstance(result, str) else None
        )
        failure = exc.failure or RunFailure(
            kind="archive_error",
            message=redact(str(exc) or type(exc).__name__, secrets),
            stage="use",
            call_id=exc.call_id,
        )
        archive_msg = redact(exc.archive_message, secrets)
        failed_record = UseRun(
            run_id=run_id,
            run_dir=archive.run_dir,
            library_id=resolved_library_id,
            snapshot_id=snapshot_id,
            status="failed",
            input_messages=input_messages,
            selection=selection,
            response=None,
            respond_call_id=respond_call_id,
            usage=runtime.usage,
            error=failure,
            effective_config=effective_config,
            started_at=started_at,
            finished_at=timestamp(),
        )
        try:
            archive.write_run(failed_record)
        except Exception as save_exc:
            safe_save = redact(str(save_exc) or type(save_exc).__name__, secrets)
            archive_msg = f"{archive_msg}; could not save run.json: {safe_save}"
        raise _use_io_error(
            run_id=run_id,
            run_dir=archive.run_dir,
            library_id=resolved_library_id,
            snapshot_id=snapshot_id,
            usage=runtime.usage,
            selection=selection,
            response=known_response,
            error=failure,
            archive_error=archive_msg,
        ) from exc
    except Exception as exc:
        cb_failure = RunFailure(
            kind="validator_error",
            message=redact(str(exc) or type(exc).__name__, secrets),
            stage="use",
            call_id=respond_call_id,
        )
        failed_cb_record = UseRun(
            run_id=run_id,
            run_dir=archive.run_dir,
            library_id=resolved_library_id,
            snapshot_id=snapshot_id,
            status="failed",
            input_messages=input_messages,
            selection=selection,
            response=None,
            respond_call_id=respond_call_id,
            usage=runtime.usage,
            error=cb_failure,
            effective_config=effective_config,
            started_at=started_at,
            finished_at=timestamp(),
        )
        try:
            archive.write_run(failed_cb_record)
        except Exception as save_exc:
            exc.add_note(f"Could not save failed use run state: {redact(str(save_exc) or type(save_exc).__name__, secrets)}")
        setattr(
            exc,
            "_dreamskill_use_details",
            UseErrorDetails(
                run_id=run_id,
                run_dir=archive.run_dir,
                library_id=resolved_library_id,
                snapshot_id=snapshot_id,
                usage=runtime.usage,
                selection=selection,
                response=None,
                error=cb_failure,
            ),
        )
        raise

    try:
        archive.write_run(outcome)
    except Exception as exc:
        safe_msg = redact(str(exc) or type(exc).__name__, secrets)
        raise _use_io_error(
            run_id=run_id,
            run_dir=archive.run_dir,
            library_id=resolved_library_id,
            snapshot_id=snapshot_id,
            usage=outcome.usage,
            selection=outcome.selection,
            response=outcome.response,
            error=outcome.error,
            archive_error=safe_msg,
        ) from exc
    return outcome
