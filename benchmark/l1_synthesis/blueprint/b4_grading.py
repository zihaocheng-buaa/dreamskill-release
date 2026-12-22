import json

from benchmark.data import require
from eval.prompts import RUBRIC_CHECK_PROMPT

from .common import UnverifiedAudit, checked_messages


class Turn1JudgeError(UnverifiedAudit):
    pass


def build_eval_rubric_items(spec: dict, rubric_res: dict, *, only_item_ids: set[str] | None = None) -> list[dict]:
    items = []
    for idx, t_item in enumerate(rubric_res["task_items"], 1):
        iid = f"T{idx}"
        if only_item_ids is None or iid in only_item_ids:
            items.append(dict(item_id=iid, category="task", requirement=t_item["requirement"], applies_when=None))
    for slot, p_item in zip(spec["active_slots"], rubric_res["personalization_items"], strict=True):
        require(p_item["dimension_id"] == slot["dimension_id"], "personalization dimension mismatch")
        iid = f"P_{slot['dimension_id']}"
        if only_item_ids is None or iid in only_item_ids:
            items.append(dict(
                item_id=iid, category="personalization", requirement=p_item["requirement"], applies_when=None,
            ))
    return items


async def grade_turn1_items(
    judge_client,
    label: str,
    *,
    phase: str,
    session_kind: str,
    initial_prompt: str,
    assistant_reply: str,
    rubric_items: list[dict],
    active_facts: list[str],
    max_validation_retries: int = 3,
) -> dict[str, dict]:
    require(type(max_validation_retries) is int and max_validation_retries >= 0,
            "max_validation_retries must be a non-negative integer")
    if not rubric_items:
        return {}
    payload = {
        "phase": phase,
        "session_kind": session_kind,
        "messages": [
            {"role": "user", "content": initial_prompt},
            {"role": "assistant", "content": assistant_reply},
        ],
        "rubric": rubric_items,
        "active_facts": list(active_facts),
        "withdrawn_facts": [],
        "turn_index": 1,
        "max_turns": 1,
    }
    expected_ids = [item["item_id"] for item in rubric_items]
    messages = [
        {"role": "system", "content": RUBRIC_CHECK_PROMPT + "\nReturn strictly one JSON object."},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]

    def validate(raw):
        checks = raw.get("item_checks")
        require(isinstance(checks, list) and all(isinstance(c, dict) for c in checks)
                and [c.get("item_id") for c in checks] == expected_ids,
                f"item_checks order mismatch (expected {expected_ids})")
        out = {}
        for chk, item in zip(checks, rubric_items):
            status, reason = chk.get("status"), chk.get("reason")
            require(status in ("pass", "fail", "not_applicable") and isinstance(reason, str) and reason.strip(),
                    f"{item['item_id']}: invalid status or reason")
            require(status != "not_applicable" or item["applies_when"] is not None,
                    f"{item['item_id']}: unconditional item marked not_applicable")
            out[item["item_id"]] = dict(item_id=item["item_id"], status=status, reason=reason.strip())
        return out

    try:
        return await checked_messages(judge_client, label, messages, validate, max_validation_retries, grading=True)
    except UnverifiedAudit as exc:
        raise Turn1JudgeError(str(exc)) from exc


async def grade_session_turn1(judge_client, label, spec, record, reply, *, max_validation_retries: int = 3):
    return await grade_turn1_items(
        judge_client, label, phase=spec["phase"], session_kind=spec["session_kind"],
        initial_prompt=record["prompt"]["initial_prompt"], assistant_reply=reply,
        rubric_items=build_eval_rubric_items(spec, record["rubric"]), active_facts=spec["active_facts"],
        max_validation_retries=max_validation_retries,
    )


async def regrade_changed_items(
    judge_client, label, spec, record, reply, *, previous_items, previous_checks, target_item_ids,
    max_validation_retries=3,
):
    items = build_eval_rubric_items(spec, record["rubric"])
    current = {item["item_id"]: item for item in items}
    previous = {item["item_id"]: item for item in previous_items}
    targets = set(target_item_ids)
    require(targets <= current.keys(), "unknown regrade target")
    require(len(previous) == len(previous_items) and previous.keys() == previous_checks.keys(),
            "previous scores must cover the previous rubric exactly")
    for iid, item in current.items():
        if iid in targets or item != previous.get(iid):
            targets.add(iid)
            continue
        check = previous_checks[iid]
        require(check["item_id"] == iid and check["status"] in ("pass", "fail"),
                f"invalid previous check for {iid}")
    changed = await grade_turn1_items(
        judge_client, label, phase=spec["phase"], session_kind=spec["session_kind"],
        initial_prompt=record["prompt"]["initial_prompt"], assistant_reply=reply,
        rubric_items=[item for item in items if item["item_id"] in targets], active_facts=spec["active_facts"],
        max_validation_retries=max_validation_retries,
    )
    return {iid: changed[iid] if iid in targets else previous_checks[iid] for iid in current}


def _rate_box(passed: int, applicable: int) -> dict:
    return dict(passed=passed, applicable=applicable, rate=(passed / applicable if applicable else 0.0))


def summarize_turn1_scores(specs: list[dict], checks_by_sid: dict[str, dict[str, dict]], all_dim_ids: list[str]) -> dict:
    t_counts = {"learning": [0, 0], "terminal": [0, 0]}
    p_counts = {"learning": [0, 0], "terminal": [0, 0]}
    per_dim = {did: {"learning": [0, 0], "terminal": [0, 0], "hit_sessions": []} for did in all_dim_ids}
    for spec in specs:
        sid, phase = spec["session_id"], spec["phase"]
        s_checks = checks_by_sid[sid]
        for iid, chk in s_checks.items():
            if chk["status"] != "not_applicable" and iid.startswith("T"):
                t_counts[phase][1] += 1
                if chk["status"] == "pass":
                    t_counts[phase][0] += 1
        for slot in spec["active_slots"]:
            did = slot["dimension_id"]
            chk = s_checks[f"P_{did}"]
            if chk["status"] == "not_applicable":
                continue
            p_counts[phase][1] += 1
            per_dim[did][phase][1] += 1
            if chk["status"] == "pass":
                p_counts[phase][0] += 1
                per_dim[did][phase][0] += 1
                per_dim[did]["hit_sessions"].append(sid)

    t_all = [t_counts["learning"][0] + t_counts["terminal"][0], t_counts["learning"][1] + t_counts["terminal"][1]]
    p_all = [p_counts["learning"][0] + p_counts["terminal"][0],
             p_counts["learning"][1] + p_counts["terminal"][1]]
    dim_summary = {
        did: dict(
            **_rate_box(per_dim[did]["learning"][0] + per_dim[did]["terminal"][0],
                        per_dim[did]["learning"][1] + per_dim[did]["terminal"][1]),
            learning=_rate_box(*per_dim[did]["learning"]),
            terminal=_rate_box(*per_dim[did]["terminal"]),
            hit_sessions=per_dim[did]["hit_sessions"],
        )
        for did in all_dim_ids
    }
    return dict(
        task=dict(learning=_rate_box(*t_counts["learning"]), terminal=_rate_box(*t_counts["terminal"]),
                  overall=_rate_box(*t_all)),
        personalization=dict(learning=_rate_box(*p_counts["learning"]), terminal=_rate_box(*p_counts["terminal"]),
                             overall=_rate_box(*p_all), per_dimension=dim_summary),
    )
