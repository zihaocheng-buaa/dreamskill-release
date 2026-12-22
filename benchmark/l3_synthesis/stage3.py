"""Compile tool sessions and check them with a stateless assistant."""

import asyncio
import json
from collections import defaultdict
from functools import partial
from pathlib import Path

from pydantic import TypeAdapter

from benchmark.data import loads, read_json, require, write_json
from benchmark.l1_synthesis.client import Client
from benchmark.l1_synthesis.stage2_plan import refs
from benchmark.l1_synthesis.stage2_repair import RejectedOutlines
from benchmark.l1_synthesis.stage3_digest import input_digest
from benchmark.l1_synthesis.stage3_probe_checks import _validate_probe_judge
from eval._tool_session import ToolSession
from eval.dataset import PublicSession as EvalPublicSession
from eval.tools import ToolEnvSpec

from ._validation import ask_validated, object_keys, validate_retry_count
from .stage3_prompts import (
    AGENTDOJO_SLACK_COMPILE, AUTONOMY_GATE_COMPILE, BLIND_PROBE_JUDGE, BLIND_TOOL_ASSISTANT_SYSTEM, LEARNING_COMPILE,
    LEARNING_GATE_REMEDIATION, LEARNING_GATE_RUBRIC_REVIEW, TERMINAL_COMPILE,
)
from .stage3_state import build_bundle, compile_session, prepare
from .tool_client import run_blind_tool_turn

_ENV_SPEC = TypeAdapter(ToolEnvSpec)


class CompilationError(ValueError):
    pass


class PairedSessionError(ValueError):
    pass


def _append_jsonl(path: Path, entry: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        print(json.dumps(entry, ensure_ascii=False, allow_nan=False), file=stream)


def _validate_tool_probe_judge(raw: dict, task_items: list[dict], personalization_items: list[dict], label: str):
    object_keys(raw, {"prompt_leaked_slots", "rubric_issues", "task_checks", "checks"}, f"{label}: probe judge")
    slot_ids = {item["slot_id"] for item in personalization_items}
    prompt_leaked = refs(
        raw["prompt_leaked_slots"], slot_ids,
        minimum=0, label=f"{label}.prompt_leaked_slots",
    )
    rubric_issues = raw["rubric_issues"]
    require(isinstance(rubric_issues, dict) and rubric_issues.keys() <= slot_ids | {item["item_id"] for item in task_items},
            f"{label}: rubric_issues must be keyed by affected item IDs")
    require(all(isinstance(issue, str) and issue.strip() for issue in rubric_issues.values()),
            f"{label}: rubric_issues must contain specific corrections")
    checks = raw["checks"]
    require(isinstance(checks, list), f"{label}: expected a checks array")
    choices = []
    for entry in checks:
        require(isinstance(entry, dict) and "choice" in entry, f"{label}: each check needs a choice classification")
        choices.append(entry["choice"])
    tasks, preferences = _validate_probe_judge(
        {"task_checks": raw["task_checks"], "checks": [{k: v for k, v in e.items() if k != "choice"} for e in checks]},
        task_items, personalization_items, label,
    )
    for entry, choice, item in zip(preferences, choices, personalization_items, strict=True):
        require(choice in ("preferred", "competent_alternative", "other_competent", "incomplete", "not_triggered"),
                f"{label}: invalid blind choice {choice!r}")
        require(entry["applicable"] == (choice != "not_triggered")
                and entry["satisfied_by_blind_reply"] == (choice == "preferred"),
                f"{label}: blind choice disagrees with applicability or fulfillment for {entry['slot_id']}")
        entry.update(rule_id=item["rule_id"], choice=choice)
    for entry in tasks + preferences:
        entry["status"] = (
            "not_applicable" if not entry["applicable"] else "pass" if entry["satisfied_by_blind_reply"] else "fail"
        )
    return prompt_leaked, rubric_issues, tasks, preferences


async def _probe(
    client: Client, label: str, compiled: dict, max_tool_calls: int, retries: int, *, judge_prompt: str = BLIND_PROBE_JUDGE,
    decision_statements: dict[str, str] | None = None,
) -> dict:
    public = EvalPublicSession.model_validate(compiled["public"])
    spec = _ENV_SPEC.validate_python(compiled["tool_env"]["env_spec"])
    session = ToolSession(public, spec)
    qc = compiled["qc"]
    reply = await run_blind_tool_turn(
        client, f"{label}-blind", system_prompt=BLIND_TOOL_ASSISTANT_SYSTEM,
        initial_prompt=public.initial_prompt, tool_session=session, tools=public.tools, max_tool_calls=max_tool_calls,
    )
    evidence = dict(
        blind_assistant_reply=reply, blind_tool_trace=[entry.model_dump(mode="json") for entry in session.trace],
        blind_env_diff=session.turn1_diff,
    )
    task_items = []
    personalization_items = []
    slots = {slot["slot_id"]: slot for slot in qc["slots"]}
    decisions = decision_statements or {}
    for rubric_item in compiled["rubric"]["rubric_items"]:
        item = {key: rubric_item[key] for key in ("requirement", "applies_when")}
        if rubric_item["category"] == "task":
            task_items.append(dict(item, item_id=rubric_item["item_id"]))
        else:
            slot_id = rubric_item["item_id"]
            slot = slots[slot_id]
            behavior = decisions.get(slot_id, slot["expected_tool_behavior"])
            personalization_items.append(item | slot | {"expected_tool_behavior": behavior})
    payload = dict(
        initial_prompt=public.initial_prompt, **evidence, task_items=task_items, personalization_items=personalization_items,
        competent_alternative_path=qc["competent_alternative_path"],
    )
    if qc["cross_domain_controls"]:
        payload["cross_domain_controls"] = qc["cross_domain_controls"]
        payload["preferred_tool_calls"] = qc["preferred_tool_calls"]
    try:
        prompt_leaked, rubric_issues, task_checks, checks = await ask_validated(
            client, f"{label}-probe", judge_prompt, payload,
            partial(_validate_tool_probe_judge, task_items=task_items, personalization_items=personalization_items,
                    label=label), retries,
        )
    except Exception as exc:
        write_json(client.output / "probe_errors" / f"{label}.json", dict(**payload, error=str(exc)))
        raise
    failed = [entry for entry in task_checks if entry["status"] == "fail"]
    no_applicable_tasks = not any(entry["applicable"] for entry in task_checks)
    matched = [entry for entry in checks if entry["choice"] == "preferred"]
    untriggered = [entry for entry in checks if not entry["applicable"]]
    rejected = [entry for entry in checks if entry["choice"] != "competent_alternative"]
    reasons = {entry["item_id"]: entry["reason"] for entry in failed}
    if no_applicable_tasks:
        reasons["task_applicability"] = "At least one public task requirement must apply on Turn 1."
    reasons.update({entry["slot_id"]: entry["reason"] for entry in rejected})
    for entry in checks:
        if entry["slot_id"] in prompt_leaked:
            reasons[entry["slot_id"]] = entry["reason"]
    reasons.update(rubric_issues)
    matched_slots = [entry["slot_id"] for entry in matched]
    failed_ids = [entry["item_id"] for entry in failed] + (["task_applicability"] if no_applicable_tasks else [])
    verdict = dict(
        **evidence, initial_prompt=public.initial_prompt, task_checks=task_checks, checks=checks,
        blind_probe_passed=not (failed_ids or prompt_leaked or rejected or rubric_issues),
        rubric_issues=rubric_issues,
        blind_probe_failed_tasks=failed_ids,
        blind_probe_prompt_leaked_slots=prompt_leaked, blind_probe_matched_slots=matched_slots,
        blind_probe_leaked_slots=sorted(set(prompt_leaked) | set(matched_slots)),
        blind_probe_untriggered_slots=[entry["slot_id"] for entry in untriggered], reasons=reasons,
    )
    return verdict


def _probe_feedback(record: dict) -> str:
    evidence = {key: record[key] for key in (
        "blind_probe_failed_tasks", "blind_probe_prompt_leaked_slots", "blind_probe_matched_slots",
        "blind_probe_untriggered_slots",
        "reasons", "initial_prompt", "blind_assistant_reply", "blind_tool_trace", "blind_env_diff", "task_checks", "checks",
    )}
    return (
        "The newcomer check failed. Use this evidence to repair the opening request, starting records or rubric. "
        "Make the public task feasible and preference-neutral and give each private preference a viable trigger. "
        "Return the complete object.\n" + json.dumps(evidence, ensure_ascii=False)
    )


def _session_prompts(item: dict) -> tuple[str, str]:
    prompt = LEARNING_COMPILE if item["phase"] == "learning" else TERMINAL_COMPILE
    judge_prompt = BLIND_PROBE_JUDGE
    if item["payload"]["backend"] == "agentdojo" and item["payload"]["sandbox_plan"]["units"] == ["slack"]:
        prompt += AGENTDOJO_SLACK_COMPILE
    if any("gate" in slot for slot in item["personalization_slots"]):
        prompt += AUTONOMY_GATE_COMPILE
    if any(slot["disclosed_in_follow_up"] and slot.get("gate", {}).get("write_turn") == 2
           for slot in item["personalization_slots"]):
        prompt += LEARNING_GATE_REMEDIATION
        judge_prompt += LEARNING_GATE_RUBRIC_REVIEW
    return prompt, judge_prompt


def _session_digest(item: dict) -> str:
    prompt, judge_prompt = _session_prompts(item)
    return input_digest(item, prompt, BLIND_TOOL_ASSISTANT_SYSTEM, judge_prompt, env_digest=item["env_digest"])


def read_blind_probe_summary(work_dir: Path, prepared: list[dict] | None = None) -> dict:
    path = work_dir / "blind_probe_results.jsonl"
    checkpoints = work_dir / "stage3"
    expected = None if prepared is None else {item["session_id"]: _session_digest(item) for item in prepared}
    paths = (checkpoints.glob("*.json") if prepared is None else
             (checkpoints / f"{item['raw_session_id']}.json" for item in prepared))
    latest = {}
    digests = {} if expected is None else dict(expected)
    observed = set()
    for checkpoint in paths:
        if checkpoint.is_file():
            saved = read_json(checkpoint)
            record = saved.get("blind_probe")
            if record is None:
                continue
            sid = record["session_id"]
            if expected is not None and saved.get("input_digest") != expected[sid]:
                continue
            latest[sid] = record
            digests[sid] = saved.get("input_digest")
            observed.add(sid)
    log_records = []
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.endswith("\n") and line.strip():
                    record = loads(line)
                    if expected is None or record["session_id"] in expected:
                        log_records.append(record)
    if expected is None:
        latest_log_digests = {record["session_id"]: record.get("input_digest") for record in log_records}
        for sid, digest in latest_log_digests.items():
            digests.setdefault(sid, digest)
    matches = defaultdict(set)
    for sid, record in latest.items():
        for check in record["checks"]:
            if check["choice"] == "preferred":
                matches[check["rule_id"]].add(sid)
    for record in log_records:
        sid = record["session_id"]
        if sid in digests and record.get("input_digest") != digests[sid]:
            continue
        observed.add(sid)
        for check in record["checks"]:
            if check["choice"] == "preferred":
                matches[check["rule_id"]].add(sid)
        if record.get("strict_rejected") and sid not in latest:
            latest[sid] = record
    first = retried = 0
    exhausted = []
    for sid, record in sorted(latest.items()):
        if record["blind_probe_passed"]:
            first += int(record["probe_attempts_used"] == 1)
            retried += int(record["probe_attempts_used"] > 1)
        else:
            raw_sid = record["raw_session_id"]
            checkpoint = checkpoints / f"{raw_sid}.json"
            exhausted.append(dict(
                session_id=sid, raw_session_id=raw_sid, phase=record["phase"], session_kind=record["session_kind"],
                leaked_slots=record["blind_probe_leaked_slots"], failed_tasks=record["blind_probe_failed_tasks"],
                prompt_leaked_slots=record["blind_probe_prompt_leaked_slots"],
                matched_slots=record["blind_probe_matched_slots"],
                untriggered_slots=record["blind_probe_untriggered_slots"], reasons=record["reasons"],
                checkpoint_path=str(checkpoint) if checkpoint.is_file() else None,
            ))
    return dict(total_probed=len(observed), passed_first_try=first, passed_after_retry=retried,
                exhausted_sessions=exhausted,
                rule_matches=[dict(rule_id=rid, matched_session_count=len(sids), session_ids=sorted(sids))
                              for rid, sids in sorted(matches.items())])


async def generate_session(
    client: Client, item: dict, *, probe_client: Client | None = None, max_validation_retries: int = 2,
    max_probe_tool_calls: int = 20, skip_blind_probe: bool = False, strict_blind_probe: bool = True,
    retry_exhausted_probes: bool = False,
) -> dict:
    validate_retry_count(max_validation_retries)
    client.stage = "3"
    raw_sid, sid, phase = item["raw_session_id"], item["session_id"], item["phase"]
    path = client.output / "stage3" / f"{raw_sid}.json"
    pending_path = client.output / "pending_probe" / f"{raw_sid}.json"
    probe_log = client.output / "blind_probe_results.jsonl"
    should_probe = not skip_blind_probe
    prompt, judge_prompt = _session_prompts(item)
    decisions = {slot["slot_id"]: slot["statement"] for slot in item["personalization_slots"]
                 if "gate" not in slot}
    digest = input_digest(item, prompt, BLIND_TOOL_ASSISTANT_SYSTEM, judge_prompt, env_digest=item["env_digest"])
    saved = read_json(path) if path.exists() else {}
    if saved and saved.get("input_digest") != digest:
        path.unlink()
    if saved.get("input_digest") == digest:
        object_keys(saved, {"public", "user_card", "rubric", "tool_env", "qc", "compiler_response", "blind_probe", "input_digest"},
                    f"{sid}: checkpoint")
        record = saved["blind_probe"]
        saved_verdict = None
        if record is not None:
            require(isinstance(record, dict) and record.get("session_id") == sid
                    and record.get("raw_session_id") == raw_sid and type(record.get("blind_probe_passed")) is bool,
                    f"{sid}: invalid checkpoint probe record")
            saved_verdict = record["blind_probe_passed"]
        compiled = compile_session(item, saved["compiler_response"])
        require(all(saved[key] == value for key, value in compiled.items()),
                f"{sid}: checkpoint does not match its compiler response")
        require(not should_probe or saved_verdict is not None, f"{sid}: checkpoint has no blind-probe verdict")
        if not (should_probe and saved_verdict is False and (strict_blind_probe or retry_exhausted_probes)):
            return dict(compiled, blind_probe_passed=saved_verdict)

    probe = probe_client or client
    if probe is not client:
        probe.stage = "3_probe"
    original = payload = item["payload"]
    pending = read_json(pending_path) if should_probe and pending_path.is_file() else None
    if pending is not None:
        if pending.get("input_digest") != digest:
            pending = None
        else:
            object_keys(pending, {"input_digest", "response"}, f"{sid}: pending probe")
    probe_count = 0
    rejection = None
    for attempt in range(1, max_validation_retries + 2):
        label = f"{raw_sid}-a{attempt}"
        response = None
        final = attempt == max_validation_retries + 1
        try:
            if pending is not None:
                response, pending = pending["response"], None
            else:
                response = await client.ask(label, prompt, payload, cache=False)
            compiled = compile_session(item, response)
        except ValueError as exc:
            _append_jsonl(client.output / "validation_retries.jsonl", dict(
                stage="3", label=label, kind="validation", attempt=attempt, error=str(exc),
            ))
            if final:
                if rejection is not None:
                    rejection["reasons"]["compilation"] = str(exc)
                    _append_jsonl(probe_log, dict(rejection, strict_rejected=True, attempts_used=attempt))
                    raise RejectedOutlines({raw_sid: rejection}) from exc
                raise CompilationError(f"{sid}: compilation failed after {attempt} attempts: {exc}") from exc
            payload = dict(original, previous_response=response, correction=str(exc))
            continue

        if not should_probe:
            write_json(path, dict(compiled, compiler_response=response, blind_probe=None, input_digest=digest))
            return dict(compiled, blind_probe_passed=None)
        write_json(pending_path, dict(input_digest=digest, response=response))
        probe_count += 1
        verdict = await _probe(probe, label, compiled, max_probe_tool_calls, max_validation_retries,
                               judge_prompt=judge_prompt, decision_statements=decisions)
        record = dict(
            session_id=sid, raw_session_id=raw_sid, phase=phase, session_kind=item["session_kind"],
            attempts_used=attempt, probe_attempts_used=probe_count, input_digest=digest, **verdict,
        )
        passed = record["blind_probe_passed"]
        if strict_blind_probe and final and not passed:
            record["strict_rejected"] = True
        _append_jsonl(probe_log, record)
        pending_path.unlink()
        if passed or final:
            if strict_blind_probe and not passed:
                write_json(client.output / "rejected_stage3" / f"{raw_sid}.json",
                           dict(compiled, compiler_response=response, blind_probe=record, input_digest=digest))
                raise RejectedOutlines({raw_sid: record})
            write_json(path, dict(compiled, compiler_response=response, blind_probe=record, input_digest=digest))
            return dict(compiled, blind_probe_passed=passed)

        rejection = record
        correction = _probe_feedback(record)
        _append_jsonl(client.output / "validation_retries.jsonl", dict(
            stage="3", label=label, kind="blind_probe", attempt=attempt, error=correction,
        ))
        payload = dict(original, previous_response=response, correction=correction)


async def run(
    client: Client, stage1_data: dict, outline: dict, *, persona_seed: dict | None = None,
    agentdojo_repo: Path | None = None, vitabench_repo: Path | None = None, probe_client: Client | None = None,
    session_concurrency: int = 16, max_validation_retries: int = 2, max_probe_tool_calls: int = 20,
    skip_blind_probe: bool = False, strict_blind_probe: bool = True, retry_exhausted_probes: bool = False,
) -> tuple[list[dict], dict, dict]:
    require(session_concurrency > 0, "session_concurrency must be positive")
    prepared = prepare(
        stage1_data, outline, persona_seed=persona_seed, agentdojo_repo=agentdojo_repo, vitabench_repo=vitabench_repo,
    )
    limit = asyncio.Semaphore(session_concurrency)

    async def work(item):
        async with limit:
            return await generate_session(
                client, item, probe_client=probe_client, max_validation_retries=max_validation_retries,
                max_probe_tool_calls=max_probe_tool_calls, skip_blind_probe=skip_blind_probe,
                strict_blind_probe=strict_blind_probe, retry_exhausted_probes=retry_exhausted_probes,
            )

    tasks = {}

    async def work_control(item):
        controls = item["payload"]["cross_domain_controls"]
        for control in controls.values():
            partner = control["triggered_session_id"]
            try:
                paired = await tasks[partner]
            except Exception as exc:
                raise PairedSessionError(f"paired session {partner} failed: {exc}") from exc
            control["triggered_initial_prompt"] = paired["public"]["initial_prompt"]
            control["triggered_preferred_tool_calls"] = paired["qc"]["preferred_tool_calls"]
        return await work(item)

    for item in prepared:
        if not item["payload"].get("cross_domain_controls"):
            tasks[item["raw_session_id"]] = asyncio.create_task(work(item))
    for item in prepared:
        if item["payload"].get("cross_domain_controls"):
            tasks[item["raw_session_id"]] = asyncio.create_task(work_control(item))
    results = await asyncio.gather(*(tasks[item["raw_session_id"]] for item in prepared), return_exceptions=True)
    failures = [
        dict(session_id=item["session_id"], kind={
            CompilationError: "compilation", PairedSessionError: "paired_session",
        }.get(type(result), "error"),
             error=f"{type(result).__name__}: {result}")
        for item, result in zip(prepared, results, strict=True) if isinstance(result, Exception)
    ]
    write_json(client.output / "stage3_failures.json", failures)
    rejections = {sid: rejection for result in results if isinstance(result, RejectedOutlines)
                  for sid, rejection in result.rejections.items()}
    if rejections:
        raise RejectedOutlines(rejections)
    compiled = []
    for result in results:
        if isinstance(result, BaseException):
            raise result
        compiled.append(result)
    disk_bundle, _ = build_bundle(stage1_data["persona_id"], compiled)
    write_json(client.output / "compiled_sessions.json", compiled)
    summary = read_blind_probe_summary(client.output, [] if skip_blind_probe else prepared)
    require(skip_blind_probe or summary["total_probed"] == len(prepared), "missing blind-probe records for compiled sessions")
    return compiled, disk_bundle, summary
