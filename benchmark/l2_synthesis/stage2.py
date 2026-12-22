import json
from functools import partial

from benchmark.data import loads_llm_object, read_json, require, write_json

from benchmark.l1_synthesis.stage2_probe import probe_preference_plan
from benchmark.l1_synthesis.stage2_repair import repair_outlines as revise_materials
from benchmark.l1_synthesis.stage2_repair import validate_revised_plan
from benchmark.l1_synthesis.stage2_workflows import SESSION_WORKFLOW_KEYS, workflow_domains

from .stage2_plan import (
    SCHEDULE_LLM_KEYS,
    array,
    build_preference_plan_input,
    build_schedule_input,
    validate_and_enrich_schedule,
    validate_preference_plan,
    validate_schedule_checkpoint,
)
from .stage2_prompts import LEARNING_DETAIL, LEARNING_SCHEDULE, PREFERENCE_PLAN, TERMINAL_OUTLINE
from .stage2_sessions import (
    DETAIL_LLM_KEYS,
    build_batch_input,
    build_learning_outline,
    build_terminal_input,
    checkpoint_session_input,
    compute_batch_ranges,
    validate_and_assemble_outline,
    validate_and_merge_batch,
    validate_outline_checkpoint,
)


def validate_checkpoint(stage1: dict, stage2_data: dict) -> dict:
    require(
        isinstance(stage2_data, dict) and {"pid", "preference_plan", "learning_sessions"} <= stage2_data.keys(),
        "saved outline: missing pid, preference_plan or learning_sessions",
    )
    pid = stage2_data["pid"]
    require(type(pid) is type(stage1["pid"]) and pid == stage1["pid"], "saved outline: persona mismatch")
    plan = validate_preference_plan(stage2_data["preference_plan"], stage1)
    saved_sessions = array(stage2_data["learning_sessions"], "saved learning_sessions")
    schedule_keys = SCHEDULE_LLM_KEYS | (SESSION_WORKFLOW_KEYS if workflow_domains(stage1) else set())
    raw_schedule = [checkpoint_session_input(row, schedule_keys, "learning") for row in saved_sessions]
    schedule = validate_and_enrich_schedule({"learning_sessions": raw_schedule}, stage1, plan)
    raw_details = [checkpoint_session_input(row, DETAIL_LLM_KEYS, "learning") for row in saved_sessions]
    schedule_sessions = schedule["learning_sessions"]
    rules_by_id = {rule["rule_id"]: rule for rule in plan["rules"]}
    merged, _ = validate_and_merge_batch(
        {"sessions": raw_details}, schedule_sessions, 0, len(schedule_sessions), 1, rules_by_id,
    )
    learning_outline = build_learning_outline(stage1, plan, merged)
    return validate_outline_checkpoint(stage2_data, stage1, learning_outline)


def _record_validation_retry(client, label: str, error: Exception) -> None:
    record = {"stage": client.stage, "label": label, "error": str(error)}
    with (client.output / "validation_retries.jsonl").open("a", encoding="utf-8") as stream:
        print(json.dumps(record, ensure_ascii=False), file=stream)


async def _ask_with_retry(client, label_prefix: str, prompt: str, payload: dict, validate, retries: int, *, probe=None):
    messages = [
        {"role": "system", "content": prompt + "\nReturn exactly one JSON object."},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    for attempt in range(retries + 1):
        label = f"{label_prefix}-{attempt + 1}"
        try:
            content = await client.ask_messages(label, messages, cache=False)
        except ValueError as exc:
            if not str(exc).startswith("incomplete response:"):
                raise
            _record_validation_retry(client, label, exc)
            if attempt == retries:
                raise
            continue
        try:
            response = loads_llm_object(content)
            validated = validate(response)
            if probe is not None:
                await probe(validated)
            return response, validated
        except (ValueError, KeyError, TypeError) as exc:
            _record_validation_retry(client, label, exc)
            if attempt == retries:
                raise
            messages = [
                *messages,
                {"role": "assistant", "content": content or ""},
                {"role": "user", "content": f"Correct this validation error and return the complete JSON: {exc}"},
            ]


async def repair_outlines(client, stage1: dict, outline: dict, rejections: dict, *, max_validation_retries: int) -> dict:
    return await revise_materials(
        client, outline, rejections, validate_outline=partial(validate_checkpoint, stage1),
        ask=_ask_with_retry, max_validation_retries=max_validation_retries,
    )


async def run(
    client, stage1: dict, *, batch_size: int = 5, max_validation_retries: int = 2,
    probe_client=None, revision: dict | None = None,
) -> dict:
    require(type(batch_size) is int and batch_size >= 1, "batch_size must be a positive integer")
    require(
        type(max_validation_retries) is int and max_validation_retries >= 0,
        "max_validation_retries must be a non-negative integer",
    )
    stage2_dir = client.output / ("stage2_revision" if revision else "stage2")
    stage2_dir.mkdir(parents=True, exist_ok=True)

    client.stage = "2.1"
    probe = None
    if probe_client is not None:
        probe_client.stage = "2.1_probe"
        probe = partial(probe_preference_plan, stage2_dir, probe_client)
    plan_path = stage2_dir / "preference_plan.json"
    plan_input = build_preference_plan_input(stage1)

    def validate_plan(response):
        plan = validate_preference_plan(response, stage1)
        if revision is not None:
            validate_revised_plan(plan, revision["previous_plan"], revision["repeated_hits"])
        return plan

    if revision is not None:
        plan_input.update(revision)
        plan_input["instruction"] = (
            "Replace only the personal choices and examples for the listed rules that repeatedly "
            "matched the default in different conversations. Keep the assigned workflow and lifecycle. "
            "Copy all other rules exactly. Return the complete ordered rule list."
        )
    if plan_path.exists():
        plan = validate_plan(read_json(plan_path))
        if probe is not None:
            await probe(plan)
    else:
        _, plan = await _ask_with_retry(
            client, "preference_plan", PREFERENCE_PLAN, plan_input,
            validate_plan, max_validation_retries, probe=probe,
        )
        write_json(plan_path, plan)

    client.stage = "2.2a"
    schedule_path = stage2_dir / "learning_schedule.json"
    if schedule_path.exists():
        schedule = validate_schedule_checkpoint(read_json(schedule_path), stage1, plan)
    else:
        _, schedule = await _ask_with_retry(
            client, "learning_schedule", LEARNING_SCHEDULE, build_schedule_input(stage1, plan),
            lambda response: validate_and_enrich_schedule(response, stage1, plan), max_validation_retries,
        )
        write_json(schedule_path, schedule)

    client.stage = "2.2b"
    schedule_sessions = schedule["learning_sessions"]
    rules_by_id = {rule["rule_id"]: rule for rule in plan["rules"]}
    completed = []
    next_ot_index = 1
    for number, (start, end) in enumerate(compute_batch_ranges(schedule_sessions, batch_size), 1):
        label = f"learning_batch_{number:02d}"
        batch_path = stage2_dir / f"{label}.json"
        validate_batch = partial(
            validate_and_merge_batch, schedule_sessions=schedule_sessions, batch_start=start, batch_end=end,
            next_ot_index=next_ot_index, plan_rules_by_id=rules_by_id, completed_sessions=completed,
        )
        saved = None
        if batch_path.exists():
            saved = read_json(batch_path)
            require(isinstance(saved, dict) and "raw_response" in saved, f"saved {label}: missing raw_response")
            response = saved["raw_response"]
            merged_batch, updated_ot = validate_batch(response)
        else:
            payload = build_batch_input(stage1, schedule_sessions, completed, start, end, next_ot_index)
            response, (merged_batch, updated_ot) = await _ask_with_retry(
                client, label, LEARNING_DETAIL, payload, validate_batch, max_validation_retries,
            )
        batch_checkpoint = {
            "batch_index": number,
            "start_index": start,
            "end_index": end,
            "next_ot_index_before": next_ot_index,
            "next_ot_index_after": updated_ot,
            "raw_response": response,
            "sessions": merged_batch,
        }
        if saved is None:
            write_json(batch_path, batch_checkpoint)
        else:
            require(saved == batch_checkpoint, f"saved {label} checkpoint does not match deterministic batch")
        completed.extend(merged_batch)
        next_ot_index = updated_ot

    learning_outline = build_learning_outline(stage1, plan, completed)
    learning_path = stage2_dir / "learning_outline.json"
    if learning_path.exists():
        require(
            read_json(learning_path) == learning_outline,
            "saved learning_outline checkpoint does not match deterministic learning state",
        )
    else:
        write_json(learning_path, learning_outline)

    client.stage = "2.3"
    _, outline = await _ask_with_retry(
        client, "terminal_outline", TERMINAL_OUTLINE, build_terminal_input(stage1, learning_outline),
        lambda response: validate_and_assemble_outline(response, stage1, learning_outline), max_validation_retries,
    )
    return outline
