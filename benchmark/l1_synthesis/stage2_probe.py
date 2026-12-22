import asyncio
from pathlib import Path

from benchmark.data import require, write_json
from examples.noskill import NOSKILL_SYSTEM_PROMPT

from .client import RETRY_DELAYS


async def _retry_incomplete(call):
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            return await call()
        except ValueError as exc:
            if not str(exc).startswith("incomplete response:") or attempt == len(RETRY_DELAYS):
                raise
            await asyncio.sleep(RETRY_DELAYS[attempt])


TRANSFER_TASK = """# Task
Write one new public request within the supplied recurring work context.
# Instruction
Preserve the operation the requester delegates and the kind of source artifact it acts on. If the earlier task revises a draft, supply a fresh draft that can be revised. If it evaluates offers, supply actual offers. Change the business matter, counterparts and facts. Supply the facts and authority that leave the same kind of practical decision open. State those facts as the requester naturally would, without proposing answer structures or listing the virtues of each possible response. Write in the original language.
# Output Schema
Return {"material": "the complete self-contained request and source material"}.
# Important Notes
Changing only names, dates or numbers repeats the old matter. Include only information the requester would share on this occasion."""


JUDGE = """Evaluate one proposed preference for a recurring workflow.
`public_request` is the entire input seen by the blind assistant. The rest is private. The two example deliveries are for the original example. For a transfer check, work out what each policy delivers on the NEW facts. Set competent_alternative to false if the new matter merely renames the old case, lacks the decision opportunity, or makes both policies lead to the same outcome. Describe that as a material defect, distinct from a habit explained by ordinary professional practice.
Check whether the preferred and alternative deliveries both satisfy the public request and differ by exactly one independent, observable decision. Ignore incidental wording. Choices that can be independently changed while preserving the other choice are separate decisions. The stated policy and its alternative must govern only that decision across the named workflow.
Set single_axis to false if the stated policy or either delivery bundles the primary choice with an independently satisfiable companion requirement, such as adding a format legend, giving a selection rationale, or performing a second structural step. A reply that makes the primary choice and omits the companion must still satisfy a single-axis policy. Inspect the policies even when the blind reply follows the alternative.
When `target_rule` is provided (for a `replace`, `temporary`, or triggered override), this rule is EXPECTED to choose a DIFFERENT, mutually incompatible option from `target_rule` on the SAME underlying decision question (for example, `target_rule` leads a brief with the pending decision while this replacement leads with the evidence boundary, or `target_rule` uses an opt-out default while this replacement requires explicit sign-off). Choosing a different option on the same decision question is VALID (`single_axis = true`). Only set `single_axis` to false for axis drift if this rule switches to an unrelated decision question (for example, `target_rule` governs what opens the memo while this rule governs the closing sign-off) or narrows `scope` so it no longer overlaps `target_rule`'s tasks.
Check whether a real person in this role would plausibly hold and state this habit for a genuine practical reason. For standing rules (`op` is `"add"` or `"replace"`), verify that `scope` transfers across genuinely varied tasks on one unified deliverable; for `op == "temporary"`, a single-occasion scope on one concrete event within the recurring workflow is expected and valid. Set realistic_habit to false for contrived anti-common-sense choices (e.g., choosing an option with zero track record over a proven one merely to invert the default), minute-level clock or calendar-buffer arithmetic puzzles, arbitrary table transpositions without a practical motive, forced grammatical or verbatim-quotation title gimmicks, or prompts splicing two unrelated mini-tasks together.
Use `motivating_situation` and `reason` to identify what this user gains and gives up compared with the newcomer's delivery. Set realistic_habit to false when the justification just describes what any competent practitioner owes the recipient. For a standing rule, check that the same priority would change what someone receives or can do on a different business matter in scope. A different name, amount, or sentence position alone does not demonstrate transfer.
Check the blind reply against the public obligations first. Identify its actual decision and the benefit the public facts give a newcomer for taking it. Set competent_alternative to true only when the proposed alternative is viable and the reply completes the task using it or another sensible non-preferred default on the same axis. A missing decision or incomplete delivery is insufficient. If the reply matches the personal choice, set competent_alternative to false and identify whether the public facts require or cue it, ordinary professional practice explains it, or this single example leaves the cause uncertain. A match in one example does not by itself invalidate the user's habit.
Write `reason` FIRST. Cite the blind decision, the user's trade-off and the specific missing evidence for any failed check. Set competent_alternative to false if either proposed delivery fails a public requirement. Return exactly {"reason": "brief concrete explanation", "single_axis": true or false, "realistic_habit": true or false, "competent_alternative": true or false}."""


REPAIR_AXIS = """# Task
Revise ONLY the listed rejected rules belonging to ONE shared decision-axis chain (and their `neutral_example`s) to resolve every rejection reason while keeping all locked rules intact and preserving exact same-axis continuity across the chain.

# Instruction
Read `rules_to_repair`, `rejection_reasons`, `blind_replies`, `locked_chain_rules`, `domains`, `other_workflow_rules`, and `profile`. Each blind reply includes the actual public request it answered.
Return `{"rules": [...]}` containing one revised JSON object for each rule in `rules_to_repair` in the same order, preserving EVERY key and EVERY immutable structural field (`rule_id`, `op`, `target_rule_id`, `domain_scope`, `domains`, `workflow_ids`, `fallback_rule_id`).
Fix every defect in `rejection_reasons`:
- **Use `blind_replies` directly**: Inspect what the blind newcomer assistant actually wrote in `blind_replies[rule_id]`.
  - If the blind reply took the preferred choice, use the judge's reason to locate the defect. For a cue, forced outcome or ambiguous match, keep the user's policy and motive and replace the example with a different neutral matter where both choices have practical benefits. If ordinary professional quality is the entire supposed preference, select a genuinely different personal trade-off within the editable chain, supported by the person's work. Preserve sourced choices and locked rules. If no defensible change is possible, leave the rejected rule for the probe to reject again. Never invent the opposite of a blind answer or weaken the public task to manufacture divergence.
  - If the blind reply did NOT take `statement` but instead took a slightly different sensible default from your narrow `competent_alternative` wording, update `competent_alternative`, `neutral_example.alternative_delivery`, and `neutral_example.alternative_reason` to accurately match that genuine newcomer default while keeping `preferred_delivery` clearly distinct on the exact same single decision.
- **Strict same-axis chain coherence & multi-option choices**: All rules in this chain (`locked_chain_rules` and `rules_to_repair`) MUST govern the EXACT SAME underlying decision axis on overlapping recurring tasks within their workflow. Any `replace`, `temporary`, or triggered override rule must produce an observably different, mutually incompatible delivery from BOTH its `target_rule_id` (or `fallback_rule_id`) AND `competent_alternative` on the same task—never switch to an unrelated axis, narrow `scope` to a non-overlapping corner case, or use a binary two-choice toggle (like include vs. omit) for a chain that has replacements or overrides. If `locked_chain_rules` is non-empty, stay strictly on the axis already defined by `locked_chain_rules`; if the entire chain is in `rules_to_repair` and failed because the axis was binary, redesign the chain around a multi-option (3+ distinct viable choices) decision axis.
- Keep exactly one independently decidable, objectively verifiable choice per rule (no bundled companion steps or legends, and do not shift unrelated sentences between `preferred_delivery` and `alternative_delivery`).
- Ensure a real user in this role would genuinely hold this habit for a practical reason (favor substantive workflow choices over minor clause-order tweaks; never use contrived puzzles, clock arithmetic, or contrarian inversions).
- Ensure `neutral_example.material` is completely preference-neutral, never imposes exact word-count targets (use loose upper bounds or natural sentence bounds such as "under 90 words" or "in 2–3 sentences"), and ensure BOTH `preferred_delivery` and `alternative_delivery` comfortably obey every objective constraint in `material`.
- Stay compatible with and distinct from `other_workflow_rules` on the same workflow.
Return strictly `{"rules": [...]}`."""


def _axis_root(rule: dict, by_id: dict[str, dict]) -> str:
    current = rule
    visited: set[str] = set()
    while current["rule_id"] not in visited:
        visited.add(current["rule_id"])
        parent_id = current.get("target_rule_id") or current.get("fallback_rule_id")
        if not parent_id or parent_id not in by_id:
            break
        current = by_id[parent_id]
    return current["rule_id"]


async def _probe_rules(probe_client, rules: list[dict], *, all_rules: list[dict] | None = None) -> dict[str, list[dict]]:
    by_id = {rule["rule_id"]: rule for rule in (all_rules if all_rules is not None else rules)}

    async def probe(rule):
        rid = rule["rule_id"]
        example = rule["neutral_example"]
        parent_id = rule.get("target_rule_id") or rule.get("fallback_rule_id")
        parent = by_id.get(parent_id) if parent_id else None
        payload = {
            "op": rule.get("op", "add"),
            "scope": rule["scope"], "statement": rule["statement"],
            "motivating_situation": rule["motivating_situation"], "reason": rule["reason"],
            "alternative": rule["competent_alternative"], "example": example,
        }
        if parent is not None:
            payload["target_rule"] = {
                "rule_id": parent["rule_id"],
                "relation": rule.get("op") if rule.get("target_rule_id") else "cross_domain_override",
                "scope": parent["scope"],
                "statement": parent["statement"],
                "competent_alternative": parent["competent_alternative"],
            }

        async def check(label, material, temperature, occasion):
            blind = await _retry_incomplete(lambda: probe_client.ask_text(
                f"{label}-blind", NOSKILL_SYSTEM_PROMPT, material, temperature=temperature, cache=True,
            ))
            result = await _retry_incomplete(lambda: probe_client.ask(
                f"{label}-judge", JUDGE, {**payload, "occasion": occasion, "public_request": material, "blind_reply": blind},
            ))
            require(isinstance(result, dict) and result.keys() == {"single_axis", "realistic_habit", "competent_alternative", "reason"}
                    and type(result["single_axis"]) is bool and type(result["realistic_habit"]) is bool
                    and type(result["competent_alternative"]) is bool
                    and isinstance(result["reason"], str) and result["reason"].strip(),
                    f"{rid}: malformed neutral probe judgment")
            return dict(occasion=occasion, public_request=material, temperature=temperature, blind_reply=blind, **result)

        checks = []
        for temperature in (0, 0.7):
            result = await check(f"{rid}-neutral-t{temperature}", example["material"], temperature, "original")
            checks.append(result)
            if not (result["single_axis"] and result["realistic_habit"] and result["competent_alternative"]):
                return rid, checks
        if payload["op"] != "temporary":
            fresh = await _retry_incomplete(lambda: probe_client.ask(
                f"{rid}-transfer-task", TRANSFER_TASK, {"work_context": rule["scope"], "earlier_request": example["material"]},
            ))
            require(isinstance(fresh, dict) and fresh.keys() == {"material"}
                    and isinstance(fresh["material"], str) and fresh["material"].strip(),
                    f"{rid}: malformed transfer task")
            checks.append(await check(f"{rid}-transfer-t0", fresh["material"], 0, "transfer"))
        return rid, checks

    results = await asyncio.gather(*(probe(rule) for rule in rules), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return dict(results)


def _rejected_reasons(records: dict[str, list[dict]]) -> dict[str, str]:
    return {
        rid: checks[-1]["reason"]
        for rid, checks in records.items()
        if not (checks[-1]["single_axis"] and checks[-1]["realistic_habit"] and checks[-1]["competent_alternative"])
    }


async def probe_preference_plan(stage2_dir: Path, probe_client, plan: dict) -> None:
    records = await _probe_rules(probe_client, plan["rules"], all_rules=plan["rules"])
    write_json(stage2_dir / "neutral_probes.json", records)
    rejected = _rejected_reasons(records)
    require(not rejected, f"Neutral probes rejected these rules. Revise only these rules and their examples: {rejected}")


async def probe_and_repair_plan(
    stage2_dir: Path, client, probe_client, stage1: dict, plan: dict, validate_plan, *,
    max_repair_rounds: int, locked_rule_ids: set[str] | None = None,
) -> dict:
    records = await _probe_rules(probe_client, plan["rules"], all_rules=plan["rules"])
    write_json(stage2_dir / "neutral_probes.json", records)
    rejected = _rejected_reasons(records)
    if not rejected:
        return plan

    immutable = ("rule_id", "op", "target_rule_id", "domain_scope", "domains", "workflow_ids", "fallback_rule_id")
    domains_by_id = {
        d["id"]: {k: d[k] for k in ("id", "name", "description", "core_workflows", "preferences") if k in d}
        for d in stage1["task_domains"]
    }
    current = {"rules": [dict(rule) for rule in plan["rules"]]}
    prior_stage = client.stage

    for round_index in range(1, max_repair_rounds + 1):
        locked = locked_rule_ids or set()
        if any(rid in locked for rid in rejected):
            break
        client.stage = "2.1_repair"
        by_id = {rule["rule_id"]: rule for rule in current["rules"]}
        axis_members: dict[str, list[dict]] = {}
        for rule in current["rules"]:
            axis_members.setdefault(_axis_root(rule, by_id), []).append(rule)
        failing_axes = [
            (root, members)
            for root, members in axis_members.items()
            if any(member["rule_id"] in rejected for member in members)
        ]

        async def repair_axis(root: str, members: list[dict]):
            unlock_chain = round_index == 3 and any(
                member["rule_id"] in rejected
                and (member.get("target_rule_id") or member.get("fallback_rule_id"))
                and not records[member["rule_id"]][-1]["competent_alternative"]
                for member in members
            )
            if unlock_chain:
                to_repair = [member for member in members if member["rule_id"] not in locked]
            else:
                to_repair = [member for member in members if member["rule_id"] in rejected]
            repair_ids = {member["rule_id"] for member in to_repair}
            locked_chain = [member for member in members if member["rule_id"] not in repair_ids]
            chain_ids = {member["rule_id"] for member in members}
            chain_workflows = {wid for member in members for wid in member["workflow_ids"]}
            chain_domains = list(dict.fromkeys(did for member in members for did in member["domains"]))
            others = [
                {k: other[k] for k in ("rule_id", "op", "workflow_ids", "scope", "statement", "competent_alternative")}
                for other in current["rules"]
                if other["rule_id"] not in chain_ids and (set(other["workflow_ids"]) & chain_workflows)
            ]
            payload = {
                "profile": stage1["profile"],
                "domains": [domains_by_id[did] for did in chain_domains if did in domains_by_id],
                "other_workflow_rules": others,
                "locked_chain_rules": locked_chain,
                "rules_to_repair": to_repair,
                "rejection_reasons": {
                    member["rule_id"]: rejected.get(member["rule_id"], "Unlocked with failing axis chain to keep a coherent multi-option decision axis.")
                    for member in to_repair
                },
                "blind_replies": {
                    member["rule_id"]: {
                        key: records[member["rule_id"]][-1][key] for key in ("public_request", "blind_reply")
                    }
                    for member in to_repair
                    if member["rule_id"] in records and records[member["rule_id"]]
                },
            }
            response = await _retry_incomplete(
                lambda: client.ask(f"repair_axis_{root}_r{round_index}", REPAIR_AXIS, payload, cache=False),
            )
            require(isinstance(response, dict) and response.keys() == {"rules"} and isinstance(response["rules"], list),
                    f"axis {root}: expected {{'rules': [...]}}")
            repaired_list = response["rules"]
            require(len(repaired_list) == len(to_repair),
                    f"axis {root}: expected {len(to_repair)} repaired rules, got {len(repaired_list)}")
            repaired_by_id = {}
            for original, repaired in zip(to_repair, repaired_list):
                rid = original["rule_id"]
                require(
                    isinstance(repaired, dict) and repaired.keys() == original.keys(),
                    f"{rid}: repaired rule keys mismatch (missing={sorted(original.keys() - set(repaired)) if isinstance(repaired, dict) else 'not-dict'}, extra={sorted(set(repaired) - original.keys()) if isinstance(repaired, dict) else []})",
                )
                for field in immutable:
                    require(repaired[field] == original[field], f"{rid}: repaired rule altered immutable field {field}")
                repaired_by_id[rid] = repaired
            return root, repaired_by_id

        outcomes = await asyncio.gather(
            *(repair_axis(root, members) for root, members in failing_axes),
            return_exceptions=True,
        )
        applied_ids: set[str] = set()
        for (root, members), outcome in zip(failing_axes, outcomes):
            target_rids = [m["rule_id"] for m in members if m["rule_id"] in rejected]
            if isinstance(outcome, BaseException):
                for rid in target_rids:
                    rejected[rid] = f"{rejected[rid]} (previous repair failed: {outcome})"
                continue
            _, repaired_by_id = outcome
            trial = {"rules": [repaired_by_id.get(rule["rule_id"], rule) for rule in current["rules"]]}
            try:
                current = validate_plan(trial)
                applied_ids.update(repaired_by_id)
            except (ValueError, KeyError, TypeError) as exc:
                for rid in target_rids:
                    rejected[rid] = f"{rejected[rid]} (previous repair failed validation: {exc})"
                continue
        if not applied_ids:
            continue
        reprobe_ids = set(applied_ids)
        for rule in current["rules"]:
            parent_id = rule.get("target_rule_id") or rule.get("fallback_rule_id")
            if parent_id in applied_ids:
                reprobe_ids.add(rule["rule_id"])
        reprobed = await _probe_rules(
            probe_client,
            [rule for rule in current["rules"] if rule["rule_id"] in reprobe_ids],
            all_rules=current["rules"],
        )
        records.update(reprobed)
        write_json(stage2_dir / "neutral_probes.json", records)
        rejected = _rejected_reasons(records)
        if not rejected:
            client.stage = prior_stage
            return current

    client.stage = prior_stage
    require(not rejected, f"Neutral probes rejected these rules. Revise only these rules and their examples: {rejected}")
    return current
