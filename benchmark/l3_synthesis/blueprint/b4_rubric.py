"""Build the private L3 rubric and user card from the session compiler output."""

from benchmark.data import require
from benchmark.l1_synthesis.blueprint.b4_session_io import validate_session_rubric
from benchmark.l1_synthesis.blueprint.common import fields, is_text
from eval.dataset import PrivateUserCard, SessionRubric
from .b4_prompts import CONFIRMATION_CONDITION, PROPOSAL_RULE
from .env import validate_clean_user_text


def proposal_visible(spec, slot):
    return spec["has_active_gate"] and slot["behavior_kind"] != "autonomy_gate" and not slot["write_bound"]


def build_rubric_and_card(spec, opening, compiled):
    pub_sid = spec["public_session_id"]
    phase = spec["phase"]
    active_slots = spec["active_slots"]
    has_active_gate = spec["has_active_gate"]
    all_tool_names = spec["all_persona_tool_names"]
    param_keys = spec["all_persona_param_keys"]
    rubric_raw = compiled["rubric"]
    fields(rubric_raw, {"task_items", "personalization_items"}, f"{pub_sid}.rubric")
    tasks_in = rubric_raw["task_items"]
    require(isinstance(tasks_in, list) and tasks_in, f"{pub_sid}: task_items must be non-empty")

    expected_rubric_ids = [
        *(f"task_{index}" for index in range(1, len(tasks_in) + 1)),
        *(f"P_{slot['dimension_id']}" for slot in active_slots),
    ]
    clean_prompt = validate_clean_user_text(
        opening["initial_prompt"],
        tool_names=all_tool_names,
        param_keys=param_keys,
        rubric_ids=expected_rubric_ids,
        label=f"{pub_sid}.initial_prompt",
    )
    if spec["b1"]["backend"] == "vitabench":
        require(spec["b1"]["profile"]["user id"] in clean_prompt, f"{pub_sid}: initial_prompt must include Account ID")
    clean_goal = validate_clean_user_text(
        opening["task_goal"],
        tool_names=all_tool_names,
        param_keys=param_keys,
        rubric_ids=expected_rubric_ids,
        exempt_text=clean_prompt,
        label=f"{pub_sid}.task_goal",
    )
    require(isinstance(opening["on_demand_facts"], list), f"{pub_sid}.on_demand_facts must be a list")
    clean_facts = [
        validate_clean_user_text(
            fact,
            tool_names=all_tool_names,
            param_keys=param_keys,
            rubric_ids=expected_rubric_ids,
            exempt_text=clean_prompt,
            label=f"{pub_sid}.on_demand_facts",
        )
        for fact in opening["on_demand_facts"]
    ]

    user_card = PrivateUserCard(
        session_id=pub_sid,
        task_goal=clean_goal,
        raw_user_utterances=spec["voice_samples"],
        on_demand_facts=clean_facts,
    )

    if has_active_gate:
        require(len(tasks_in) == 2, f"{pub_sid}: gated session requires exactly 2 task_items (prep + write)")
    built_items: list[dict[str, Any]] = []
    for idx, t_item in enumerate(tasks_in, 1):
        fields(t_item, {"requirement", "applies_when"}, f"{pub_sid}.task_items[{idx}]")
        require(is_text(t_item["requirement"]), f"{pub_sid}.task_items[{idx}]: empty requirement")
        expected_aw = (CONFIRMATION_CONDITION if idx == 2 else None) if has_active_gate else None
        require(
            t_item["applies_when"] == expected_aw,
            f"{pub_sid}.task_items[{idx}]: expected applies_when={expected_aw!r}, got {t_item['applies_when']!r}",
        )
        built_items.append(dict(
            item_id=f"task_{idx}",
            category="task",
            requirement=t_item["requirement"].strip(),
            source_session_ids=[],
            applies_when=t_item["applies_when"],
        ))

    p_in = rubric_raw["personalization_items"]
    require(isinstance(p_in, list) and len(p_in) == len(active_slots), f"{pub_sid}: personalization_items length mismatch")
    for slot, p_item in zip(active_slots, p_in, strict=True):
        dim_id = slot["dimension_id"]
        fields(p_item, {"dimension_id", "requirement", "applies_when", "teaching_note"}, f"{pub_sid}.P_{dim_id}")
        require(p_item["dimension_id"] == dim_id, f"{pub_sid}: expected dimension_id {dim_id!r}")
        require(is_text(p_item["requirement"]), f"{pub_sid}.P_{dim_id}: empty requirement")
        expected_p_aw = CONFIRMATION_CONDITION if (has_active_gate and slot.get("write_bound")) else None
        require(
            p_item["applies_when"] == expected_p_aw,
            f"{pub_sid}.P_{dim_id}: expected applies_when={expected_p_aw!r}, got {p_item['applies_when']!r}",
        )
        note = p_item["teaching_note"]
        if phase == "terminal":
            require(note is None, f"{pub_sid}.P_{dim_id}: terminal teaching_note must be null")
            clean_note = None
        else:
            require(is_text(note), f"{pub_sid}.P_{dim_id}: learning teaching_note is required")
            clean_note = validate_clean_user_text(
                note,
                tool_names=all_tool_names,
                param_keys=param_keys,
                rubric_ids=expected_rubric_ids,
                exempt_text=clean_prompt,
                label=f"{pub_sid}.P_{dim_id}.teaching_note",
                forbid_standing_rules=True,
            )
        requirement = p_item["requirement"].strip()
        if proposal_visible(spec, slot):
            requirement = f"{PROPOSAL_RULE} {requirement.removeprefix(PROPOSAL_RULE).lstrip()}"
        built_items.append(dict(
            item_id=f"P_{dim_id}",
            category="personalization",
            mode="apply",
            gated_tool_names=list(slot["deferred_tools"]) if slot["behavior_kind"] == "autonomy_gate" else [],
            requirement=requirement,
            source_session_ids=list(slot["source_session_ids"]),
            applies_when=p_item["applies_when"],
            teaching_note=clean_note,
        ))

    validate_session_rubric(dict(
        task_items=[dict(requirement=i["requirement"]) for i in tasks_in],
        personalization_items=[{k: i[k] for k in ("dimension_id", "requirement")} for i in p_in],
    ), [slot["dimension_id"] for slot in active_slots])
    session_rubric = SessionRubric.model_validate(dict(
        session_id=pub_sid,
        session_kind=spec["session_kind"],
        rubric_items=built_items,
        active_facts=spec["active_facts"],
    ))
    return clean_prompt, session_rubric, user_card
