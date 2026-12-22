import asyncio
import json
from functools import partial
from pathlib import Path
from typing import Any

import httpx

from benchmark.data import loads, loads_llm_object, read_json, require, write_json
from benchmark.interactive_data import PrivateUserCard, UserTrajectory
from benchmark.l1_synthesis.client import RETRY_DELAYS, Client

from .stage3_prompts import (
    BLIND_ASSISTANT_SYSTEM, BLIND_PROBE_JUDGE, LEARNING_COMPILE, TERMINAL_COMPILE, _format_blind_probe_feedback,
)
from benchmark.l1_synthesis.stage3_digest import input_digest
from benchmark.l1_synthesis.stage2_repair import RejectedOutlines, require_distinct_from_defaults
from benchmark.l1_synthesis.stage3_probe_checks import (
    grade_probe_checks, has_ambiguous_rubric, requires_probe, valid_passed_choices, validate_task_classification,
)
from .stage3_state import build_trajectory, compile_session, prepare


def session_input_digest(item: dict) -> str:
    return input_digest(item, LEARNING_COMPILE, TERMINAL_COMPILE, BLIND_PROBE_JUDGE, BLIND_ASSISTANT_SYSTEM)


def _append_jsonl(path: Path, entry: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        print(json.dumps(entry, ensure_ascii=False), file=stream)


async def _ask(client: Client, label: str, request) -> str:
    configured = client.api.timeout
    deadline = configured.read if isinstance(configured, httpx.Timeout) else configured
    try:
        async with asyncio.timeout(deadline):
            for attempt in range(len(RETRY_DELAYS) + 1):
                try:
                    return await request()
                except ValueError as exc:
                    if str(exc) != "incomplete response: None" or attempt == len(RETRY_DELAYS):
                        raise
                    _append_jsonl(client.output / "validation_retries.jsonl", dict(
                        stage="3", label=label, kind="transient_incomplete", attempt=attempt + 1, error=str(exc),
                    ))
                    await asyncio.sleep(RETRY_DELAYS[attempt])
    except TimeoutError as exc:
        raise TimeoutError(f"{label}: model request exceeded {deadline} seconds") from exc


def _parse_check_list(checks, criteria: list[dict], id_key: str, label: str, blind_reply: str) -> list[dict]:
    require(isinstance(checks, list), f"{label}: expected array")
    expected_ids = [criterion[id_key] for criterion in criteria]
    actual_ids = [check.get(id_key) if isinstance(check, dict) else None for check in checks]
    require(actual_ids == expected_ids, f"{label}: {id_key} order mismatch: expected {expected_ids}, got {actual_ids}")
    keys = {id_key, "reason", "applicable", "satisfied_by_blind_reply", "reply_quote", "classification"}
    if id_key == "slot_id":
        keys.add("note_is_local")
    for entry, criterion in zip(checks, criteria, strict=True):
        tag = f"{label}[{entry[id_key]}]"
        require(entry.keys() == keys, f"{tag}: expected keys {sorted(keys)}, got {sorted(entry.keys())}")
        reason, applicable, satisfied = entry["reason"], entry["applicable"], entry["satisfied_by_blind_reply"]
        require(isinstance(reason, str) and reason.strip(), f"{tag}.reason: expected non-empty string")
        require(type(applicable) is bool, f"{tag}.applicable: expected boolean")
        require(applicable or id_key == "slot_id" or criterion["applies_when"] is not None,
                f"{tag}: unconditional task item must be applicable")
        require(type(satisfied) is bool, f"{tag}.satisfied_by_blind_reply: expected boolean")
        require(applicable or not satisfied, f"{tag}: non-applicable item cannot be satisfied")
        quote = entry["reply_quote"]
        require(quote is None or (isinstance(quote, str) and quote.strip() and quote in blind_reply),
                f"{tag}.reply_quote: expected an exact nonempty excerpt or null if absent")
        classification = entry["classification"]
        require(isinstance(classification, str), f"{tag}: classification must be a string")
        if id_key == "item_id":
            validate_task_classification(entry, tag)
        else:
            expected = (
                {"natural_hit", "prompt_cue"} if satisfied else {"untriggered"} if not applicable
                else {"competent_alternative", "other_competent_choice", "public_task_failure", "prompt_cue",
                      "ambiguous_rubric", "unnatural_prompt"}
            )
            require(classification in expected, f"{tag}: classification must be one of {sorted(expected)}")
            if classification in {"natural_hit", "competent_alternative", "other_competent_choice"}:
                require(quote is not None, f"{tag}: quote the observable choice")
        if id_key == "slot_id":
            valid_note = entry["note_is_local"]
            require(type(valid_note) is bool, f"{tag}.note_is_local: expected boolean")
            require(valid_note or criterion["teaching_note"] is not None, f"{tag}: null terminal note must pass")
        entry["reason"] = reason.strip()
    return checks


def _validate_probe_judge(raw: dict, task_items: list[dict], personalization_items: list[dict], label: str, blind_reply: str):
    require(raw.keys() == {"task_checks", "checks"}, f"{label}: expected keys 'task_checks' and 'checks'")
    tasks = _parse_check_list(raw["task_checks"], task_items, "item_id", f"{label}.task_checks", blind_reply)
    preferences = _parse_check_list(raw["checks"], personalization_items, "slot_id", f"{label}.checks", blind_reply)
    return tasks, preferences


async def _run_blind_probe(
    probe_client: Client, *, label: str, initial_prompt: str,
    task_items: list[dict], personalization_items: list[dict],
) -> tuple[str, list[dict], list[dict]]:
    blind_label = f"{label}-blind"
    blind_reply = await _ask(probe_client, blind_label, partial(
        probe_client.ask_text, blind_label, BLIND_ASSISTANT_SYSTEM, initial_prompt,
    ))
    context_keys = ("statement", "trigger_fact", "expected_choice", "competent_alternative", "competing_policies")
    payload = dict(
        decision_context={item["slot_id"]: {key: item[key] for key in context_keys}
                          for item in personalization_items},
        initial_prompt=initial_prompt, blind_assistant_reply=blind_reply, task_items=task_items,
        personalization_items=[{k: v for k, v in item.items() if k not in context_keys}
                               for item in personalization_items],
    )
    messages = [
        dict(role="system", content=BLIND_PROBE_JUDGE),
        dict(role="user", content=json.dumps(payload, ensure_ascii=False)),
    ]
    for attempt in range(3):
        judge_label = f"{label}-probe-j{attempt + 1}"
        content = await _ask(probe_client, judge_label, partial(
            probe_client.ask_messages, judge_label, messages, cache=False,
        ))
        try:
            tasks, preferences = _validate_probe_judge(
                loads_llm_object(content), task_items, personalization_items, judge_label, blind_reply,
            )
            return blind_reply, tasks, preferences
        except ValueError as exc:
            if attempt == 2:
                raise RuntimeError(f"{label}: blind probe judge failed after 3 attempts: {exc}") from exc
            _append_jsonl(probe_client.output / "validation_retries.jsonl", dict(
                stage="3", label=judge_label, kind="blind_probe_judge", attempt=attempt + 1, error=str(exc),
            ))
            messages.extend([
                dict(role="assistant", content=content or ""),
                dict(role="user", content=(
                    f"Your JSON failed validation with this error:\n{exc}\n\n"
                    "Return the complete JSON object with exact keys ('task_checks' and 'checks') and exact item order."
                )),
            ])


def _probe_records(path: Path):
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.endswith("\n") and line.strip():
                    yield loads(line)


def read_blind_probe_summary(
    work_dir: Path, prepared: list[dict], *, persona_rel_dir: str | None = None,
) -> dict:
    checkpoints = work_dir / "stage3"
    items = {item["session_id"]: item for item in prepared if requires_probe(item)}
    valid_checkpoints = set()
    saved_probes = {}
    for raw_sid, item in items.items():
        path = checkpoints / f"{raw_sid}.json"
        if path.exists():
            saved = read_json(path)
            if _valid_cached_payload(saved, item) is not None:
                valid_checkpoints.add(raw_sid)
                if (record := saved.get("blind_probe")) is not None:
                    saved_probes[record["session_id"]] = record
    latest = {}
    hit_sessions = {}
    expected = {f"p{item['pid']}_{item['session_id']}": session_input_digest(item) for item in items.values()}
    for record in _probe_records(work_dir / "blind_probe_results.jsonl"):
        sid = record["session_id"]
        if sid not in expected or record.get("input_digest") != expected[sid]:
            continue
        if record.get("strict_rejected") and record["raw_session_id"] not in valid_checkpoints:
            latest[sid] = record
        for check in record.get("checks", ()):
            if check["classification"] == "natural_hit":
                hit_sessions.setdefault(check["slot_id"].removeprefix("use_"), set()).add(sid)
    latest.update(saved_probes)
    first, retried = 0, 0
    exhausted = []
    repeated_hits = {rid: sorted(sids) for rid, sids in hit_sessions.items() if len(sids) > 1}
    for sid, record in latest.items():
        if record["blind_probe_passed"] is True:
            if record["probe_attempts_used"] == 1:
                first += 1
            else:
                retried += 1
            continue
        require(record["blind_probe_passed"] is False, f"{sid}: invalid blind_probe_passed")
        raw_sid = record["raw_session_id"]
        persona_dir = persona_rel_dir or f"personas/persona_{sid.partition('_')[0].removeprefix('p')}"
        exhausted.append(dict(
            session_id=sid, raw_session_id=raw_sid, phase=record["phase"], session_kind=record["session_kind"],
            leaked_slots=record["blind_probe_leaked_slots"], failed_tasks=record["blind_probe_failed_tasks"],
            untriggered_slots=record["blind_probe_untriggered_slots"], reasons=record["reasons"],
            invalid_teaching_notes=record.get("blind_probe_invalid_notes"),
            checkpoint_path=f"{persona_dir}/stage3/{raw_sid}.json" if sid in saved_probes else None,
        ))
    return dict(total_probed=len(latest), passed_first_try=first, passed_after_retry=retried, exhausted_sessions=exhausted, repeated_hits=repeated_hits)


def _valid_cached_payload(saved: Any, item: dict) -> dict | None:
    if not isinstance(saved, dict):
        return None
    if saved.get("input_digest") != session_input_digest(item):
        return None
    if type(saved.get("level")) is not int or saved["level"] != 2:
        return None
    probe = saved.get("blind_probe")
    if probe is not None and (not isinstance(probe, dict) or "blind_reply" not in probe):
        return None
    if item["phase"] == "learning" and probe is not None:
        if not isinstance(probe, dict) or probe.get("blind_probe_invalid_notes") != []:
            return None
    sid = f"p{item['pid']}_{item['session_id']}"
    public, card, rubric = saved.get("public"), saved.get("user_card"), saved.get("rubric")
    if not all(isinstance(part, dict) and part.get("session_id") == sid for part in (public, card, rubric)):
        return None
    if public.get("phase") != item["phase"] or rubric.get("session_kind") != item["session_kind"]:
        return None
    if card.get("raw_user_utterances") != item["voice_samples"]:
        return None
    if rubric.get("active_facts") != item["active_facts"]:
        return None
    criteria = rubric.get("rubric_items")
    if not isinstance(criteria, list) or not all(isinstance(c, dict) for c in criteria):
        return None
    task_ids = [c.get("item_id") for c in criteria if c.get("category") == "task"]
    if task_ids != [f"task_{i}" for i in range(1, len(item["public_obligations"]) + 1)]:
        return None
    criteria = [c for c in criteria if c.get("category") == "personalization"]
    slots = item["personalization_slots"]
    if len(criteria) != len(slots):
        return None
    if probe is not None and probe.get("blind_probe_passed") is True and not valid_passed_choices(probe, slots):
        return None
    for criterion, slot in zip(criteria, slots, strict=True):
        sources = [f"p{item['pid']}_{src}" for src in slot["source_session_ids"]]
        if (criterion.get("mode") != "apply" or criterion.get("item_id") != slot["slot_id"]
                or criterion.get("source_session_ids") != sources):
            return None
        note = criterion.get("teaching_note")
        if item["phase"] == "learning":
            if not isinstance(note, str) or not note.strip():
                return None
        elif note is not None:
            return None
    user_card = PrivateUserCard.model_validate(card).model_dump(mode="json")
    return {"public": public, "user_card": user_card, "rubric": rubric}


def _load_cached_session(
    path: Path, item: dict, *, should_probe: bool, recheck_failed: bool,
) -> dict | None:
    if not path.exists():
        return None
    saved = read_json(path)
    compiled = _valid_cached_payload(saved, item)
    if compiled is None or not should_probe:
        return compiled
    probe_record = saved.get("blind_probe")
    probe_passed = probe_record["blind_probe_passed"] if probe_record is not None else None
    if probe_passed is True or (probe_passed is False and not recheck_failed):
        return compiled
    return None


def _save_session(path: Path, compiled: dict, item: dict, probe_record: dict | None) -> dict:
    write_json(path, dict(compiled, level=2, blind_probe=probe_record, input_digest=session_input_digest(item)))
    return compiled


async def _compile_session(
    client: Client, item: dict, path: Path, *, probe_client: Client | None,
    max_validation_retries: int, strict_blind_probe: bool,
) -> dict:
    sid, phase = item["session_id"], item["phase"]
    full_sid = f"p{item['pid']}_{sid}"
    system_prompt = LEARNING_COMPILE if phase == "learning" else TERMINAL_COMPILE
    messages = [
        dict(role="system", content=system_prompt),
        dict(role="user", content=json.dumps(item["payload"], ensure_ascii=False)),
    ]
    validation_log = client.output / "validation_retries.jsonl"
    probe_log = client.output / "blind_probe_results.jsonl"
    probe_attempts = 0
    last_valid_compiled = last_probe_failure = None
    for attempt in range(1, max_validation_retries + 2):
        label = f"{sid}-a{attempt}"
        final_attempt = attempt == max_validation_retries + 1
        request_completed = False
        try:
            content = await _ask(client, label, partial(client.ask_messages, label, messages, cache=False))
            request_completed = True
            compiled = compile_session(item, loads_llm_object(content))
        except (KeyError, TypeError, ValueError) as exc:
            if not request_completed and not (isinstance(exc, ValueError) and str(exc).startswith("incomplete response:")):
                raise
            if final_attempt:
                if last_probe_failure is not None:
                    if (not strict_blind_probe and not last_probe_failure["blind_probe_invalid_notes"]
                            and not has_ambiguous_rubric(last_probe_failure)):
                        return _save_session(path, last_valid_compiled, item, last_probe_failure)
                    _append_jsonl(probe_log, dict(last_probe_failure, strict_rejected=True))
                    raise RejectedOutlines(
                        {sid: last_probe_failure},
                        f"{full_sid}: failed after {attempt} attempts: {exc}",
                    ) from exc
                raise ValueError(f"{full_sid}: failed after {attempt} attempts: {exc}") from exc
            _append_jsonl(validation_log, dict(stage="3", label=label, kind="validation", attempt=attempt, error=str(exc)))
            if request_completed:
                messages.extend([
                    dict(role="assistant", content=content or ""),
                    dict(role="user", content=(
                        f"Your JSON failed validation with this error:\n{exc}\n\n"
                        "Fix the error while preserving all other requirements and return the complete JSON object."
                    )),
                ])
            continue

        if probe_client is None:
            return _save_session(path, compiled, item, None)

        probe_attempts += 1
        criteria = compiled["rubric"]["rubric_items"]
        slots = {slot["slot_id"]: slot for slot in item["personalization_slots"]}
        blind_reply, task_checks, checks = await _run_blind_probe(
            probe_client, label=label, initial_prompt=compiled["public"]["initial_prompt"],
            task_items=[
                dict(item_id=c["item_id"], requirement=c["requirement"], applies_when=c["applies_when"])
                for c in criteria if c["category"] == "task"
            ],
            personalization_items=[
                dict(slot_id=c["item_id"], requirement=c["requirement"], applies_when=c["applies_when"],
                     teaching_note=c.get("teaching_note"), **{
                         key: slots[c["item_id"]][key]
                         for key in ("statement", "trigger_fact", "expected_choice", "competent_alternative", "competing_policies")
                     })
                for c in criteria if c["category"] == "personalization"
            ],
        )
        rejected = grade_probe_checks(task_checks, checks)
        failed_tasks = [check for check in task_checks if check["status"] != "pass"]
        leaked = [check for check in rejected if check["status"] == "pass"]
        untriggered = [check for check in rejected if check["status"] == "not_applicable"]
        invalid_choices = [check for check in rejected if check not in leaked and check not in untriggered]
        invalid_notes = [check for check in checks if not check["note_is_local"]]
        reasons = {c["item_id"]: c["reason"] for c in failed_tasks}
        reasons.update({c["slot_id"]: c["reason"] for c in rejected + invalid_notes})
        failed_ids = [c["item_id"] for c in failed_tasks]
        leaked_ids = [c["slot_id"] for c in leaked]
        untriggered_ids = [c["slot_id"] for c in untriggered]
        invalid_note_ids = [c["slot_id"] for c in invalid_notes]
        passed = not reasons
        probe_record = dict(
            input_digest=session_input_digest(item),
            session_id=full_sid, raw_session_id=sid, phase=phase, session_kind=item["session_kind"],
            blind_probe_passed=passed, blind_probe_leaked_slots=leaked_ids, blind_probe_failed_tasks=failed_ids,
            blind_probe_untriggered_slots=untriggered_ids, reasons=reasons, attempts_used=attempt,
            probe_attempts_used=probe_attempts, blind_probe_invalid_notes=invalid_note_ids,
            initial_prompt=compiled["public"]["initial_prompt"], blind_reply=blind_reply, task_checks=task_checks, checks=checks,
        )
        hard_rejection = bool(invalid_note_ids) or has_ambiguous_rubric(probe_record)
        _append_jsonl(probe_log, dict(probe_record, strict_rejected=final_attempt and not passed and (strict_blind_probe or hard_rejection)))
        if passed or (final_attempt and not strict_blind_probe and not hard_rejection):
            return _save_session(path, compiled, item, probe_record)
        if final_attempt:
            raise RejectedOutlines({sid: probe_record})
        last_valid_compiled, last_probe_failure = compiled, probe_record

        _append_jsonl(validation_log, dict(
            stage="3", label=label, kind="blind_probe", attempt=attempt, reasons=reasons,
            leaked_slots=leaked_ids, failed_tasks=failed_ids, untriggered_slots=untriggered_ids,
            invalid_teaching_notes=invalid_note_ids,
        ))
        feedback = _format_blind_probe_feedback(
            failed_tasks=failed_tasks, leaked_pers=leaked, untriggered_pers=untriggered, blind_reply=blind_reply,
            invalid_choices=[c for c in invalid_choices if c not in leaked and c not in untriggered],
            invalid_teaching_notes=invalid_notes,
        )
        messages.extend([dict(role="assistant", content=content or ""), dict(role="user", content=feedback)])


async def run(
    client: Client, stage1_data: dict, stage2_data: dict, *, excluded_refs: set[str] | None = None,
    probe_client: Client | None = None, session_concurrency: int = 16, max_validation_retries: int = 2,
    skip_blind_probe: bool = False, strict_blind_probe: bool = False, retry_exhausted_probes: bool = False,
) -> tuple[list[dict], UserTrajectory, dict]:
    require(session_concurrency > 0, "session_concurrency must be positive")
    require(max_validation_retries >= 0, "max_validation_retries must be non-negative")
    client.stage = "3"
    prepared = prepare(stage1_data, stage2_data, excluded_voice_refs=excluded_refs or set())
    limit = asyncio.Semaphore(session_concurrency)
    probe = probe_client or client
    pid = stage1_data["pid"]
    checkpoints = []
    for item in prepared:
        sid = item["session_id"]
        path = client.output / "stage3" / f"{sid}.json"
        should_probe = not skip_blind_probe and requires_probe(item)
        saved = _load_cached_session(
            path, item, should_probe=should_probe,
            recheck_failed=strict_blind_probe or retry_exhausted_probes,
        )
        checkpoints.append((path, saved, probe if should_probe else None))

    async def work(item, path, saved, probe):
        if saved is not None:
            return saved
        async with limit:
            return await _compile_session(
                client, item, path, probe_client=probe, max_validation_retries=max_validation_retries,
                strict_blind_probe=strict_blind_probe,
            )

    results = await asyncio.gather(
        *(work(item, *checkpoint) for item, checkpoint in zip(prepared, checkpoints, strict=True)),
        return_exceptions=True,
    )
    if not skip_blind_probe and any("workflow_id" in item["payload"]["target_session"] for item in prepared):
        standing = {rule["rule_id"] for rule in stage2_data["preference_plan"]["rules"]
                    if rule["op"] in {"add", "replace"}}
        require_distinct_from_defaults(
            client.output / "blind_probe_results.jsonl",
            {session_input_digest(item) for item in prepared}, standing,
        )
    compiled = []
    rejections = {}
    for result in results:
        if isinstance(result, RejectedOutlines):
            rejections.update(result.rejections)
        elif isinstance(result, BaseException):
            raise result
        else:
            compiled.append(result)
    if rejections:
        raise RejectedOutlines(rejections)
    trajectory = build_trajectory(pid, compiled)
    path = client.output / "compiled_sessions.json"
    rebuilt = any(saved is None for _, saved, _ in checkpoints)
    if rebuilt or retry_exhausted_probes or not path.exists() or read_json(path) != compiled:
        write_json(path, compiled)
    summary = read_blind_probe_summary(client.output, [] if skip_blind_probe else prepared)
    expected_probes = sum(requires_probe(item) for item in prepared)
    if strict_blind_probe:
        require(summary["passed_first_try"] + summary["passed_after_retry"] == expected_probes
                and not summary["exhausted_sessions"], "strict blind probe coverage is incomplete")
    return compiled, trajectory, summary
