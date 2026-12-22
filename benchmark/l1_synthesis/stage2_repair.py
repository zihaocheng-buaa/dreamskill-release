import asyncio
import copy
from pathlib import Path

from benchmark.data import loads, require


class RepeatedNaturalHits(ValueError):
    def __init__(self, hits: dict[str, list[str]]):
        self.hits = hits
        super().__init__(f"Stage 3 needs targeted replacements for repeated natural hits: {hits}")


class RejectedOutlines(ValueError):
    def __init__(self, rejections: dict[str, dict], message: str | None = None):
        self.rejections = rejections
        failures = {sid: rejection["reasons"] for sid, rejection in rejections.items()}
        super().__init__(message or f"blind probe failed for session outlines: {failures}")


def require_distinct_from_defaults(path: Path, digests: set[str], standing_rules: set[str]) -> None:
    if not path.exists():
        return
    latest: dict[tuple[str, str], dict] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = loads(line)
            digest = row.get("input_digest")
            if digest not in digests:
                continue
            latest[(row["raw_session_id"], digest)] = row
    hits: dict[str, set[str]] = {}
    for row in latest.values():
        for check in row["checks"]:
            if check["classification"] not in {"natural_hit", "natural_preference_hit"}:
                continue
            rid = check["slot_id"].removeprefix("use_")
            if rid in standing_rules and check["mode"] == "apply":
                hits.setdefault(rid, set()).add(row["raw_session_id"])
    repeated = {rid: sorted(sids) for rid, sids in hits.items() if len(sids) >= 2}
    if repeated:
        raise RepeatedNaturalHits(repeated)


def validate_revised_plan(plan: dict, prior_plan: dict, hits: dict) -> dict:
    previous = {rule["rule_id"]: rule for rule in prior_plan["rules"]}
    revised = {rule["rule_id"]: rule for rule in plan["rules"]}
    require(revised.keys() == previous.keys(), "targeted replacement must preserve rule IDs")
    for rid, rule in revised.items():
        prior = previous[rid]
        if rid not in hits:
            require(rule == prior, f"{rid}: preserve unaffected rules and their examples")
        else:
            require(rule["statement"] != prior["statement"], f"{rid}: replace the default-colliding choice")
            for key in ("op", "target_rule_id", "domains", "domain_scope", "workflow_ids", "fallback_rule_id"):
                require(rule[key] == prior[key], f"{rid}: preserve the rule's {key}")
    return plan


REPAIR_MATERIALS = """Revise the setup of a session whose blind delivery or rubric failed review.
Return exactly one JSON object with `task` (a string), `required_materials` (a list of strings), and `public_obligations` (a list of strings).
Use the review evidence to fix the material that caused the failure. Keep the assigned workflow, premise, the decisions being tested, and any facts needed by linked sessions. You may write fresh drafts or replace facts that are unused elsewhere, while keeping each expected choice and its contrast possible. Use the accepted neutral examples to understand what makes the planned newcomer choice natural. For a terminal keep the distinction from its paired or same-workflow cases.
Provide the concrete source material needed to make the current, newcomer, and any stale choices yield distinct observable results. If the reply chose an unplanned or hybrid approach, give the named newcomer alternative a practical reason to prevail on these facts while keeping the personal choice viable. Keep objective reference facts neutral and separate from any recommendation. Use a plausible, complete draft when the task is to revise a draft. The public request must have one bounded, text-only deliverable. Public obligations may only restate direct requests and preserve facts explicit in the request. Each obligation must allow both the planned newcomer delivery and the personal choice. Keep personal decisions and control expectations private."""


async def repair_outlines(client, outline: dict, rejections: dict, *, validate_outline, ask, max_validation_retries: int) -> dict:
    client.stage = "2.repair"
    rows = {row["session_id"]: row for phase in ("learning_sessions", "terminal_sessions") for row in outline[phase]}
    rules = {rule["rule_id"]: rule for rule in outline["preference_plan"]["rules"]}
    fields = {"task", "required_materials", "public_obligations"}

    def replace_materials(repairs):
        candidate = copy.deepcopy(outline)
        for phase in ("learning_sessions", "terminal_sessions"):
            for row in candidate[phase]:
                row.update(repairs.get(row["session_id"], {}))
        return validate_outline(candidate)

    async def repair(sid, evidence):
        row = rows[sid]
        relevant = {**rules, **{rule["rule_id"]: rule for rule in row.get("one_time", ())}}
        linked = [
            other for other in rows.values()
            if other["session_id"] != sid and (
                any(use["session_id"] == other["session_id"] for use in row.get("uses", ()))
                or any(use["session_id"] == sid for use in other.get("uses", ()))
                or (evidence["phase"] == "terminal" and other["session_id"].startswith("T")
                    and other["workflow_id"] == row["workflow_id"])
            )
        ]
        payload = dict(
            session=row, linked_sessions=linked,
            decisions=[relevant[item["rule_id"]] for item in row["personalization_plan"]],
            review={key: evidence[key] for key in ("initial_prompt", "blind_reply", "reasons")},
        )

        def validate(response):
            require(response.keys() == fields, f"{sid}: expected exactly {sorted(fields)}")
            require(response != {key: row[key] for key in fields}, f"{sid}: revise the rejected materials")
            replace_materials({sid: response})
            return response

        _, repaired = await ask(
            client, f"outline_repair_{sid}", REPAIR_MATERIALS, payload, validate, max_validation_retries,
        )
        return sid, repaired

    repairs = await asyncio.gather(*(repair(sid, evidence) for sid, evidence in rejections.items()), return_exceptions=True)
    for result in repairs:
        if isinstance(result, BaseException):
            raise result
    return replace_materials(dict(repairs))
