import hashlib
from pathlib import Path

from benchmark.data import read_json, require, write_json

from .b4_editor import validate_session_record
from .b4_frozen_prompts import FROZEN_SESSION_PROMPT, FROZEN_SESSION_RUBRIC, frozen_rubric_markdown
from .b4_prompts import SESSION_PROMPT, SESSION_RUBRIC
from .b4_publish import assemble_user_dataset, session_dataset_rows as _dataset_rows
from .b4_session_io import (
    PROMPT_FIELDS, RUBRIC_FIELDS, build_session_prompt_markdown, build_session_rubric_markdown,
    teaching_slots, validate_session_card, validate_session_prompt, validate_session_rubric,
)
from .b4_voices import _build_voice_pool, _collect_voices, _dedupe_texts, _role_and_style_markdown, _select_voices
from .common import ask_checked, fields, is_text
from .contracts import effective_slot, identity_facts


def _digest(prompt_template: str, markdown: str) -> str:
    return hashlib.sha256(f"{prompt_template}\n---\n{markdown}".encode("utf-8")).hexdigest()[:16]


def prepare_session_specs(raw: dict, blueprint: dict, *, level: int = 1) -> list[dict]:
    pid = blueprint["pid"]
    require(raw["pid"] == pid, "persona source pid differs from blueprint pid")
    b1, b2_list, ledger = blueprint["b1"], blueprint["b2"], blueprint["dimension_ledger"]
    workflows_by_id = {w["workflow_id"]: w for w in b1["workflows"]}
    dims_by_id = {dim["dimension_id"]: dim for wf in b2_list for dim in wf["dimensions"]}
    ledger = {did: dict(ledger[did], **dim) for did, dim in dims_by_id.items()}
    by_workflow_voices, other_voices = _build_voice_pool(raw, b1, level=level)
    role_style_md = _role_and_style_markdown(b1["profile"])
    frozen_role_style_md = _role_and_style_markdown(dict(b1["profile"], identity={}, summary=None))

    identity = identity_facts(raw)
    active_rules: dict[str, str] = {}
    specs: list[dict] = []

    all_rows = [
        *(("learning", row) for row in blueprint["learning_sessions"]),
        *(("terminal", row) for row in blueprint["terminal_sessions"]),
    ]
    final_facts = _dedupe_texts([
        *identity,
        *(f"{dims_by_id[did]['scope'].strip().rstrip('.')}: {dims_by_id[did]['prefer'].strip()}" for did in dims_by_id),
    ])

    wf_offsets: dict[str, int] = {}
    for phase, row in all_rows:
        wid = row["workflow_id"]
        wf = workflows_by_id[wid]
        offset = wf_offsets.get(wid, 0)
        wf_offsets[wid] = offset + 1
        voices = _select_voices(by_workflow_voices, other_voices, wid, offset)

        if level == 2:
            session_active_facts = list(identity)
        elif phase == "learning":
            replacing_today = {e["dimension_id"] for e in row["dimensions"] if e["state"] == "replace"}
            session_active_facts = _dedupe_texts([
                *identity,
                *(f"{dims_by_id[d_id]['scope'].strip().rstrip('.')}: {rule}"
                  for d_id, rule in active_rules.items() if d_id not in replacing_today),
            ])
        else:
            session_active_facts = list(final_facts)

        active_slots, inactive_slots = [], []
        for entry in row["dimensions"]:
            dim_id, state = entry["dimension_id"], entry["state"]
            dim = dims_by_id[dim_id]
            if state == "not_applicable":
                inactive_slots.append(dict(dimension_id=dim_id, scope=dim["scope"]))
                continue

            if state == "introduce" and "earlier_prefer" not in dim:
                ledger[dim_id]["earlier_prefer"] = entry.get("earlier_prefer")
            if state == "introduce" and ledger[dim_id]["replaced_in"] is not None:
                require(is_text(ledger[dim_id]["earlier_prefer"]), f"{dim_id}: missing earlier_prefer before replace")
            slot = effective_slot(entry, ledger)
            if level == 2:
                slot["teaching_note"] = None
            elif slot["teaching_note"]:
                active_rules[dim_id] = slot["prefer"]
            active_slots.append(slot)

        require(bool(active_slots), f"{row['session_id']}: expected at least one active preference")
        specs.append(dict(
            pid=pid,
            session_id=row["session_id"],
            public_session_id=row["public_session_id"],
            phase=phase,
            session_kind=row["session_kind"],
            workflow_id=wid,
            workflow_step=row["workflow_step"],
            workflow_name=wf["name"],
            deliverable=wf["deliverable"],
            query=row["query"],
            materials=row["materials"],
            role_style_md=role_style_md,
            frozen_role_style_md=frozen_role_style_md,
            voice_samples=voices,
            identity_facts=list(identity),
            active_facts=session_active_facts,
            active_slots=active_slots,
            inactive_slots=inactive_slots,
        ))
        if level == 2:
            specs[-1]["level"] = level
        elif "earlier_prefer" not in dims_by_id[active_slots[0]["dimension_id"]]:
            active = [entry for entry in row["dimensions"] if entry["state"] != "not_applicable"]
            if all("reason" in entry for entry in active):
                specs[-1]["frozen_applications"] = [entry["reason"] for entry in active]

    return specs


def with_teaching_notes(spec, record):
    notes = record["rubric"]["teaching_notes"]
    updated = dict(spec, active_slots=[dict(slot) for slot in spec["active_slots"]])
    for slot, note in zip(teaching_slots(updated), notes, strict=True):
        slot["teaching_note"] = note
    return updated


def session_dataset_rows(spec, record):
    if "teaching_notes" in record["rubric"]:
        spec = with_teaching_notes(spec, record)
    return _dataset_rows(spec, record)


def _generation_prompts(spec):
    if spec.get("level") == 2:
        from benchmark.l2_synthesis.blueprint.b4_prompts import (
            L2_SESSION_PROMPT, L2_SESSION_RUBRIC_LEARNING, L2_SESSION_RUBRIC_TERMINAL,
        )

        return L2_SESSION_PROMPT, L2_SESSION_RUBRIC_LEARNING if spec["phase"] == "learning" else L2_SESSION_RUBRIC_TERMINAL
    return SESSION_PROMPT, SESSION_RUBRIC


def session_candidate_checkpoint(spec, record):
    opening, rubric = _generation_prompts(spec)
    prompt_md = build_session_prompt_markdown(spec)
    rubric_md = build_session_rubric_markdown(spec, record["prompt"])
    return dict(
        **record,
        location=session_location(spec),
        prompt_input=_digest(opening, prompt_md),
        rubric_input=_digest(rubric, rubric_md),
    )


def session_location(spec):
    return [spec["workflow_id"], spec["phase"], spec["workflow_step"]]


def matches_frozen_session_checkpoint(spec, saved):
    if "frozen_applications" not in spec or {"location", "prompt_input", "rubric_input"}.intersection(saved):
        return False
    prompt_md = build_session_prompt_markdown(spec, frozen=True)
    role = spec["role_style_md"]
    without_name = [line for line in role.splitlines() if not line.startswith("- Name: ")]
    legacy = without_name
    if any(line.startswith("- ") and not line.startswith(("- Summary: ", "- Speaking style: "))
           for line in without_name):
        legacy = [line for line in without_name if not line.startswith("- Summary: ")]
    variants = (prompt_md, *(
        variant + prompt_md[len(role):]
        for variant in ("\n".join(without_name), spec.get("frozen_role_style_md", "\n".join(legacy)))
    ))
    return (
        saved.get("prompt_digest") in {_digest(FROZEN_SESSION_PROMPT, variant) for variant in variants}
        and saved.get("rubric_digest") == _digest(FROZEN_SESSION_RUBRIC, frozen_rubric_markdown(spec, saved["prompt"]))
    )


def saved_session_candidates(output, specs):
    candidates = {}
    for spec in specs:
        sid = spec["session_id"]
        path = output / "sessions" / f"{sid}.json"
        if not path.exists():
            continue
        saved = read_json(path)
        require(isinstance(saved, dict) and saved.get("session_id") == sid, f"{sid}: mismatched session_id")
        location = session_location(spec)
        if "location" in saved and saved["location"] != location:
            continue
        if "prompt_input" not in saved or "rubric_input" not in saved:
            record = {key: saved[key] for key in ("session_id", "prompt", "rubric")}
            bound = session_candidate_checkpoint(spec, record)
            saved = dict(bound, **saved)
        saved.setdefault("location", location)
        candidates[tuple(location)] = saved
    return candidates


def approved_session_round(audit, candidate):
    if candidate is None or audit.get("pending") is not None or not audit.get("rounds"):
        return None
    final = audit["rounds"][-1]
    record = {key: candidate[key] for key in ("session_id", "prompt", "rubric")}
    if audit.get("category") == "b4_static":
        if final["verdict"] == {"decision": "pass", "findings": []} and final["candidate"] == record:
            return final
    elif audit.get("status") == "passed" and final["audit"]["decision"] == "pass" and final["record"] == record:
        return final
    return None


async def run_b4_session(client, spec: dict, *, max_validation_retries: int = 3, previous=None,
                         reuse_checkpoint=True, candidate_dir=None) -> dict:
    sid = spec["session_id"]
    sessions_dir = candidate_dir if candidate_dir is not None else client.output / "sessions"
    prompt_path = sessions_dir / f"{sid}_prompt.json"
    full_path = sessions_dir / f"{sid}.json"
    opening, rubric = _generation_prompts(spec)

    prompt_md = build_session_prompt_markdown(spec)
    prompt_input = _digest(opening, prompt_md)

    prompt_res = None
    candidates = []
    if previous is not None:
        candidates.append(previous)
    if reuse_checkpoint and full_path.exists():
        candidates.append(read_json(full_path))
    for saved in candidates:
        require(isinstance(saved, dict) and saved.get("session_id") == sid, f"{sid}: mismatched session_id")
        if saved.get("location", session_location(spec)) != session_location(spec):
            continue
        if "prompt" in saved and saved.get("prompt_input") == prompt_input:
            prompt_res = saved["prompt"]
            validate_session_card(prompt_res, spec)
            rubric_md = build_session_rubric_markdown(spec, prompt_res)
            rubric_input = _digest(rubric, rubric_md)
            if "rubric" in saved and saved.get("rubric_input") == rubric_input:
                return validate_session_record(spec, dict(session_id=sid, prompt=prompt_res, rubric=saved["rubric"]))

    if prompt_res is None and reuse_checkpoint and prompt_path.exists():
        saved_prompt = read_json(prompt_path)
        if (isinstance(saved_prompt, dict) and saved_prompt.get("location", session_location(spec)) == session_location(spec)
                and saved_prompt.get("prompt_input") == prompt_input):
            prompt_res = {k: v for k, v in saved_prompt.items() if k in PROMPT_FIELDS}
            validate_session_card(prompt_res, spec)

    if prompt_res is None:
        prompt_res = await ask_checked(
            client, f"b4-{sid}-prompt", opening, prompt_md,
            lambda value: validate_session_card(value, spec), max_validation_retries,
        )
        write_json(prompt_path, dict(prompt_input=prompt_input, location=session_location(spec), **prompt_res))

    rubric_md = build_session_rubric_markdown(spec, prompt_res)

    def validate(value):
        fields(value, RUBRIC_FIELDS, "session rubric")
        if spec.get("level") == 2 and spec["phase"] == "learning":
            items = value["personalization_items"]
            require(isinstance(items, list), "expected personalization_items list")
            for item in items:
                fields(item, {"dimension_id", "requirement", "teaching_note"}, "learning personalization item")
            teaching_notes = [item.pop("teaching_note") for item in items]
        else:
            teaching_notes = [slot["teaching_note"] for slot in teaching_slots(spec)]
        return validate_session_record(spec, dict(
            session_id=sid, prompt=prompt_res, rubric=dict(value, teaching_notes=teaching_notes),
        ))

    record = await ask_checked(client, f"b4-{sid}-rubric", rubric, rubric_md, validate, max_validation_retries)
    write_json(full_path, session_candidate_checkpoint(spec, record))
    return record


async def run_b4_selected_sessions(client, raw: dict, blueprint: dict, session_ids: set[str],
                                   *, session_concurrency: int = 16, max_validation_retries: int = 3,
                                   audit_client=None) -> list[dict]:
    from .b4_flow import audit_sessions

    _, results = await audit_sessions(
        client, raw, blueprint, session_ids=session_ids, audit_client=audit_client or client,
        session_concurrency=session_concurrency, max_validation_retries=max_validation_retries,
    )
    return results


async def run_b4_persona(client, raw: dict, blueprint: dict, *, dataset_dir: Path,
                         session_concurrency: int = 16, max_validation_retries: int = 3,
                         audit_client=None) -> dict:
    from .b4_flow import audit_sessions

    specs, results = await audit_sessions(
        client, raw, blueprint, audit_client=audit_client or client,
        session_concurrency=session_concurrency, max_validation_retries=max_validation_retries,
    )
    return assemble_user_dataset(blueprint["pid"], specs, results, dataset_dir)
