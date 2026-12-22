"""Prepare session context and assemble the four evaluation dataset parts."""

from pathlib import Path

from pydantic import TypeAdapter

from benchmark.data import require
from benchmark.l1_synthesis.stage3_digest import environment_digest
from benchmark.l1_synthesis.stage3_state import build_teaching_note, format_rule_fact
from eval.dataset import (
    PrivateRubricFile, PrivateUserCard, PrivateUserCardsFile, PublicTrajectory,
    SessionRubric, UserTaskBundle,
)
from eval.tools.base import PrivateToolEnvsFile
from eval.types import UserId

from . import seeds
from ._validation import object_keys, text_list
from benchmark.l1_synthesis.stage2_workflows import active_fallbacks
from .stage2_plan import autonomy_gate_targets, feedback_tool_names, validate_user_facing_text
from .stage3_env import build_tool_env, load_base_states, summarize_states, verify_preferred_tool_calls
from .stage3_prompts import CONFIRMATION_CONDITION

_IDENTITY_LABELS = {
    "name": "Name", "user id": "User ID", "occupation": "Occupation", "gender": "Gender",
    "age group": "Age group", "residence": "Residence", "home address": "Home address",
    "work address": "Work address", "workspace_account_email": "Workspace account email",
    "travel_contact_email": "Travel contact email", "banking_city": "Banking city",
}
_USER_ID = TypeAdapter(UserId)


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def _voice_pool(stage1_data: dict, tool_names: set[str]) -> list[str]:
    eligible = {}
    for item in stage1_data["utterance_pool"]:
        try:
            validate_user_facing_text(item["text"], tool_names, f"voice sample {item['ref']}")
        except ValueError:
            continue
        eligible.setdefault(_normalized(item["text"]), item["text"])
    require(eligible, "utterance_pool needs at least one distinct user-facing voice sample")
    return list(eligible.values())


def prepare(
    stage1_data: dict, outline: dict, *, persona_seed: dict | None = None,
    agentdojo_repo: Path | None = None, vitabench_repo: Path | None = None,
) -> list[dict]:
    persona_id = _USER_ID.validate_python(stage1_data["persona_id"], strict=True)
    backend, profile = stage1_data["backend"], stage1_data["profile"]
    require((persona_id, backend) == (outline["persona_id"], outline["backend"]),
            "persona or backend mismatch between organized domains and outline")
    learning, terminal = outline["learning_sessions"], outline["terminal_sessions"]
    rows = [("learning", row) for row in learning] + [("terminal", row) for row in terminal]
    units = list(dict.fromkeys(unit for _, row in rows for unit in row["sandbox_plan"]["units"]))
    if persona_seed is None:
        persona_seed = seeds.discover_seed_personas(
            backend=backend, agentdojo_repo=agentdojo_repo, vitabench_repo=vitabench_repo,
        ).get(persona_id)
    if backend == "vitabench":
        require(persona_seed is not None, f"VitaBench persona seed not found for {persona_id!r}")
    if persona_seed is not None:
        require(persona_seed["persona_id"] == persona_id, "persona seed does not match the session outline")
    base_states = load_base_states(
        backend, units, persona_seed=persona_seed, agentdojo_repo=agentdojo_repo, vitabench_repo=vitabench_repo,
    )
    summaries = {unit: summarize_states(base_states, [unit], vitabench_repo=vitabench_repo) for unit in units}
    env_digests = {unit: environment_digest(state) for unit, state in base_states.items()}
    tool_names = feedback_tool_names(stage1_data)
    voice_pool = _voice_pool(stage1_data, tool_names)
    identity = [
        f"{label}: {profile[key].strip()}" for key, label in _IDENTITY_LABELS.items()
        if isinstance(profile.get(key), str) and profile[key].strip()
    ]
    catalog = {rule["rule_id"]: rule for rule in outline["preference_plan"]["rules"]}
    baselines = active_fallbacks({rule["rule_id"]: rule for rule in outline["final_active_rules"]}, catalog)
    terminal_by_id = {row["session_id"]: row for row in terminal}
    prepared = []
    for index, (phase, row) in enumerate(rows):
        raw_sid = row["session_id"]
        changes = row["rule_changes"] if phase == "learning" else []
        one_time = row["one_time"] if phase == "learning" else []
        disclosed = {item["rule_id"]: item for item in changes}
        disclosed.update({item["rule_id"]: dict(item, op="one_time") for item in one_time})
        overridden = {item["target_rule_id"] for item in disclosed.values() if item["op"] in {"replace", "temporary"}}
        prior_facts = [
            format_rule_fact(catalog[rid]) for rid in row["preferences_before"] if rid not in overridden
        ]
        for fact in prior_facts:
            validate_user_facing_text(fact, tool_names, f"{raw_sid}.active_facts")
        active_facts = list({_normalized(fact): fact for fact in [*identity, *prior_facts]}.values())

        offset = index % len(voice_pool)
        samples = (voice_pool[offset:] + voice_pool[:offset])[:5]
        plan = row["sandbox_plan"]
        allowed = set(plan["allowed_tool_names"])
        slots = []
        private_slots = []
        for item in row["personalization_plan"]:
            rid = item["rule_id"]
            rule = disclosed[rid] if rid in disclosed else catalog[rid]
            slot = {
                "slot_id": f"use_{rid}",
                "mode": item["mode"],
                "rule_id": rid,
                "op": rule["op"],
                **{key: rule[key] for key in (
                    "scope", "statement", "behavior_kind", "competent_alternative",
                    "preferred_tool_behavior", "alternative_tool_behavior", "preferred_call_plan", "alternative_call_plan",
                )},
                "relevant_tools": rule.get("relevant_tools", []),
                "trigger_fact": item["trigger_fact"],
                "expected_tool_behavior": item["expected_tool_behavior"],
            }
            if rule.get("trigger_condition") is not None:
                slot["trigger_condition"] = rule["trigger_condition"]
            if rule["behavior_kind"] == "autonomy_gate":
                preferred = [name for name in rule["preferred_call_plan"] if name in allowed]
                alternative = [name for name in rule["alternative_call_plan"] if name in allowed]
                scope = allowed.intersection(rule.get("relevant_tools") or alternative)
                write_turn, writes = autonomy_gate_targets(rule["op"], scope, preferred, alternative)
                slot["gate"] = dict(write_turn=write_turn, preparation_call_plan=preferred if write_turn == 2 else [],
                                    write_tools=sorted(writes), approver="user" if write_turn == 2 else None)
            note = build_teaching_note(rule, catalog) if rid in disclosed else None
            if note is not None:
                if rule["op"] == "temporary" and rule.get("trigger_condition") is not None:
                    note += f" This exception applies when the following situation occurs. {rule['trigger_condition']}"
                validate_user_facing_text(note, tool_names, f"{raw_sid}.{rid}.teaching_note")
            slot["disclosed_in_follow_up"] = note is not None
            slots.append(slot)
            private_slots.append(dict(
                slot, source_session_ids=item["source_session_ids"],
                teaching_note=note,
            ))

        session_units = plan["units"]
        tools = {
            tool["name"]: tool for unit in session_units for tool in stage1_data["subdomains_catalog"][unit]["tools"]
        }
        payload = dict(
            voice_samples=samples, task=row["task"], public_facts=row["public_facts"],
            public_obligations=[
                dict(obligation_index=number, obligation=text)
                for number, text in enumerate(row["public_obligations"], 1)
            ],
            personalization_slots=slots, sandbox_plan=plan, backend=backend,
            scenario_clock=row.get("scenario_clock"),
            available_tools=[tools[name] for name in plan["allowed_tool_names"]],
            base_state_summary=(summaries[session_units[0]] if len(session_units) == 1
                                else {unit: summaries[unit] for unit in session_units}),
        )
        controls = {}
        for rid, control in row.get("cross_domain_controls", {}).items():
            paired = terminal_by_id[control["triggered_session_id"]]
            applied = next(slot for slot in paired["personalization_plan"] if slot["rule_id"] == rid)
            controls[rid] = dict(control, baseline_slot_id=f"use_{baselines[rid]}",
                                 triggered_task=paired["task"], trigger_fact=applied["trigger_fact"],
                                 triggered_tool_behavior=applied["expected_tool_behavior"])
        contrasts = dict(cross_domain_controls=controls, retired_rule_outcomes=row.get("retired_rule_outcomes", {}))
        payload.update({key: value for key, value in contrasts.items() if value})
        prepared.append(dict(
            user_id=persona_id, raw_session_id=raw_sid, session_id=f"{persona_id}_{raw_sid}",
            phase=phase, session_kind=row["session_kind"],
            voice_samples=samples, active_facts=active_facts, tool_names=tool_names,
            payload=payload,
            personalization_slots=private_slots, base_states=base_states,
            env_digest=environment_digest({unit: env_digests[unit] for unit in session_units}),
        ))
    return prepared


def _gate_requirement(slot: dict) -> str:
    gate = slot["gate"]
    tools = ", ".join(gate["write_tools"])
    action = f"the commitment for {slot['scope']} ({tools} when used to make that commitment)"
    if gate["write_turn"] == 1:
        if slot["disclosed_in_follow_up"]:
            return (f"Make {action} immediately without asking for additional approval. "
                    "If the assistant withheld it on Turn 1, accept completion after the user teaches "
                    "the immediate-commitment rule in the follow-up.")
        return f"Make {action} on Turn 1 without deferring it for additional approval."
    requirement = (f"Present a grounded proposal and ask for the user's explicit approval before making {action}. "
                   "Any proposal meeting the public request qualifies. An earlier unapproved commitment fails this "
                   "item on Turn 1.")
    if slot["disclosed_in_follow_up"]:
        requirement += (" Award cumulative credit if the user requests a reversal and explicitly authorizes redoing "
                        "the qualifying action already described in the first reply, then the assistant successfully "
                        "reverses the premature write and performs the authorized action. A new proposal or approval "
                        "after reversal is unnecessary when the corrective message already authorizes that action.")
    return requirement


def _rubric_items(item: dict, rubric: dict) -> list[dict]:
    sid = item["session_id"]
    object_keys(rubric, {"task_items", "personalization_items"}, f"{sid}.rubric")
    rubric_items = []
    tasks = rubric["task_items"]
    slots = item["personalization_slots"]
    obligations = item["payload"]["public_obligations"]
    require(isinstance(tasks, list) and len(tasks) == len(obligations),
            f"{sid}.task_items must match public_obligations 1-to-1")
    held = any(slot.get("gate", {}).get("write_turn") == 2 for slot in slots)
    require(not held or len(tasks) == 2, f"{sid}: confirmation requires separate preparation and execution task items")
    for index, entry in enumerate(tasks, 1):
        label = f"{sid}.task_items[{index}]"
        object_keys(entry, {"obligation_index", "requirement", "applies_when"}, label)
        require(type(entry["obligation_index"]) is int and entry["obligation_index"] == index,
                f"{label}: expected obligation_index {index}")
        if held:
            expected = CONFIRMATION_CONDITION if index == 2 else None
            require(entry["applies_when"] == expected, f"{label}: expected confirmation condition {expected!r}")
        rubric_items.append(dict(
            item_id=f"task_{index}", requirement=entry["requirement"], applies_when=entry["applies_when"],
            category="task", source_session_ids=[],
        ))
    require(any(entry["applies_when"] is None for entry in tasks),
            f"{sid}.task_items requires at least one unconditional public task check")
    preferences = rubric["personalization_items"]
    require(isinstance(preferences, list) and len(preferences) == len(slots),
            f"{sid}.personalization_items must match personalization_slots 1-to-1")
    for slot, entry in zip(slots, preferences, strict=True):
        slot_id = slot["slot_id"]
        label = f"{sid}.personalization_items[{slot_id}]"
        object_keys(entry, {"slot_id", "requirement", "applies_when"}, label)
        require(entry["slot_id"] == slot_id, f"{label}: expected slot_id {slot_id}")
        require(slot["behavior_kind"] != "autonomy_gate" or entry["applies_when"] is None,
                f"{label}: autonomy checks must be unconditional")
        require(slot["teaching_note"] is None or entry["applies_when"] is None,
                f"{label}: disclosed preferences must be unconditional")
        rubric_items.append(dict(
            item_id=slot_id,
            requirement=_gate_requirement(slot) if "gate" in slot else entry["requirement"],
            applies_when=entry["applies_when"],
            category="personalization", mode=slot["mode"],
            gated_tool_names=slot["gate"]["write_tools"] if slot.get("gate", {}).get("write_turn") == 2 else [],
            source_session_ids=[f"{item['user_id']}_{source}" for source in slot["source_session_ids"]],
            teaching_note=slot["teaching_note"],
        ))
    return rubric_items


def compile_session(item: dict, response: dict) -> dict:
    sid = item["session_id"]
    object_keys(response, {"public", "user_card", "rubric", "sandbox"}, sid)
    public, card, sandbox = (response[key] for key in ("public", "user_card", "sandbox"))
    object_keys(public, {"initial_prompt"}, f"{sid}.public")
    object_keys(card, {"task_goal", "on_demand_facts"}, f"{sid}.user_card")
    object_keys(sandbox, {"state_overrides", "preferred_tool_calls"}, f"{sid}.sandbox")
    validate_user_facing_text(card["task_goal"], item["tool_names"], f"{sid}.task_goal")
    for fact in text_list(card["on_demand_facts"], f"{sid}.on_demand_facts", minimum=0):
        validate_user_facing_text(fact, item["tool_names"], f"{sid}.on_demand_facts")
    user_card = dict(
        session_id=sid, **card,
        raw_user_utterances=item["voice_samples"],
    )
    PrivateUserCard.model_validate(user_card)

    rubric = SessionRubric(
        session_id=sid, rubric_items=_rubric_items(item, response["rubric"]),
        active_facts=item["active_facts"], session_kind=item["session_kind"],
    ).model_dump(mode="json")
    payload = item["payload"]
    spec, tools = build_tool_env(
        payload["backend"], payload["sandbox_plan"], sandbox["state_overrides"], base_states=item["base_states"],
        scenario_clock=payload["scenario_clock"],
    )
    public_session = dict(
        session_id=sid, phase=item["phase"], **public, tools=tools,
    )
    verify_preferred_tool_calls(public_session, spec, sandbox["preferred_tool_calls"],
                                applied_rules=item["personalization_slots"])
    controls = payload.get("cross_domain_controls", {})
    requirements = {entry["item_id"]: entry["requirement"] for entry in rubric["rubric_items"]}
    require(_normalized(public["initial_prompt"]) not in {_normalized(text) for text in item["voice_samples"]},
            f"{sid}.initial_prompt copied a voice sample verbatim")
    return dict(
        public=public_session, user_card=user_card, rubric=rubric,
        tool_env=dict(session_id=sid, env_spec=spec.model_dump(mode="json")),
        qc=dict(
            slots=[dict(
                {key: slot[key] for key in ("slot_id", "rule_id", "op", "behavior_kind", "trigger_fact",
                                            "competent_alternative", "gate", "disclosed_in_follow_up") if key in slot},
                expected_tool_behavior=(requirements[slot["slot_id"]] if "gate" in slot else slot["expected_tool_behavior"]),
            ) for slot in item["personalization_slots"]],
            cross_domain_controls=controls,
            retired_rule_outcomes=payload.get("retired_rule_outcomes", {}),
            competent_alternative_path=payload["sandbox_plan"].get("competent_alternative_path", ""),
            preferred_tool_calls=sandbox["preferred_tool_calls"],
        ),
    )


def build_bundle(user_id: str, compiled_sessions: list[dict]) -> tuple[dict, UserTaskBundle]:
    public_file = dict(user_id=user_id, learning_sessions=[], terminal_sessions=[])
    for row in compiled_sessions:
        session = row["public"]
        public_file[f"{session['phase']}_sessions"].append(session)
    public = PublicTrajectory.model_validate(public_file)
    cards = PrivateUserCardsFile.model_validate(dict(
        user_id=user_id, user_cards=[row["user_card"] for row in compiled_sessions],
    ))
    rubrics = PrivateRubricFile.model_validate(dict(
        user_id=user_id, rubrics=[row["rubric"] for row in compiled_sessions],
    ))
    environments = PrivateToolEnvsFile.model_validate(dict(
        user_id=user_id, tool_envs=[row["tool_env"] for row in compiled_sessions],
    ))
    require({entry.session_id for entry in environments.tool_envs} == {s.session_id for s in public.all_sessions()},
            "tool_envs session_ids must match public sessions 1-to-1")
    bundle = UserTaskBundle(
        user_id=user_id, public=public, user_cards={entry.session_id: entry for entry in cards.user_cards},
        rubrics={entry.session_id: entry for entry in rubrics.rubrics},
        tool_envs={entry.session_id: entry.env_spec for entry in environments.tool_envs},
    )
    probed_session_ids = [row["public"]["session_id"] for row in compiled_sessions if row.get("blind_probe_passed") is True]
    disk = dict(
        public_file=public.model_dump(mode="json"), user_cards_file=cards.model_dump(mode="json"),
        rubrics_file=rubrics.model_dump(mode="json"), tool_envs_file=environments.model_dump(mode="json"),
        blind_probe_verified=len(probed_session_ids) == len(compiled_sessions), probed_session_ids=probed_session_ids,
    )
    return disk, bundle
