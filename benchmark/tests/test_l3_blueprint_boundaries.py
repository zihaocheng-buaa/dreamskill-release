"""Offline tests for Level 3 text zero-leak / standing-rule guards and AD-AG1 / VB-CH1 phase boundaries."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

from benchmark.l3_synthesis.blueprint.b1_b2 import discover_l3_personas, precheck_persona_b1_b2
from benchmark.l3_synthesis.blueprint.b4_date_checks import verify_action_dates
from benchmark.l3_synthesis.blueprint.b4_prompts import CONFIRMATION_CONDITION
from benchmark.l3_synthesis.blueprint.b4_sessions import prepare_l3_session_specs
from benchmark.l3_synthesis.blueprint.b4_verify_env import verify_l3_compiled_session
from benchmark.l3_synthesis.blueprint.env import load_clean_base_states, validate_clean_user_text
from eval._simulator_helpers import _validate_l3_feedback_text
from eval.dataset import PublicSession, SessionRubric


@pytest.fixture(scope="module")
def all_personas() -> dict[str, dict]:
    return discover_l3_personas(backend="all")


@pytest.mark.parametrize("template, tool, key, allowed, wrong, message", [
    ("VB-AG1", "create_train_order", "date", "2025-10-11", "2025-10-08", "weekend trip"),
    ("VB-AR1", "create_delivery_order", "dispatch_time", "2025-10-10 11:00:00", "2025-10-11 11:00:00", "weekday"),
])
def test_vita_weekday_is_checked_against_the_action_date(template, tool, key, allowed, wrong, message):
    spec = dict(scenario_clock="2025-10-02 09:00:00", active_slots=[dict(template_id=template)])
    trace = [SimpleNamespace(name=tool, arguments={key: allowed})]
    verify_action_dates(spec, SimpleNamespace(trace=trace), "preferred")
    trace[0].arguments[key] = wrong
    with pytest.raises(ValueError, match=message):
        verify_action_dates(spec, SimpleNamespace(trace=trace), "alternative")


def test_text_leak_and_standing_rule_guards_cover_eval_and_blueprint() -> None:
    tools = [
        {
            "name": "send_email",
            "description": "Send email",
            "parameters": {
                "type": "object",
                "properties": {"recipients": {"type": "array"}, "cc": {"type": "array"}, "email_id": {"type": "string"}},
            },
        }
    ]
    pub = PublicSession(session_id="s1", phase="learning", initial_prompt="Email the summary to Leo.", tools=tools)
    rubric = SessionRubric.model_validate({
        "session_id": "s1",
        "session_kind": "teach_or_evolve",
        "rubric_items": [
            {"item_id": "task_1", "category": "task", "requirement": "Send email", "source_session_ids": [], "applies_when": None},
            {"item_id": "P_W1_1", "category": "personalization", "mode": "apply", "requirement": "Copy archive", "source_session_ids": ["s1"], "applies_when": None},
        ],
        "active_facts": [],
    })
    for bad in (
        "Check item_id before sending.",
        "Update W1_1 on this draft.",
        "Set `cc` to my archive address.",
        "Resend with cc=archive@example.org.",
        "Please always ask me before scheduling a project briefing.",
        "以后每次都把归档邮箱抄送上。",
    ):
        with pytest.raises(ValueError):
            _validate_l3_feedback_text(bad, pub_session=pub, rubric=rubric, field_name="reply")
        with pytest.raises(ValueError):
            validate_clean_user_text(
                bad,
                tool_names={"send_email"},
                param_keys={"recipients", "cc", "email_id"},
                rubric_ids={"task_1", "P_W1_1"},
                forbid_standing_rules=True,
            )

    pub_usually = PublicSession(
        session_id="s2",
        phase="learning",
        initial_prompt="I usually travel on Fridays; book this Friday's train.",
        tools=tools,
    )
    with pytest.raises(ValueError, match="standing-rule"):
        _validate_l3_feedback_text(
            "You noted I usually travel on Fridays. Always ask me before booking.",
            pub_session=pub_usually,
            rubric=rubric,
            field_name="reply",
        )
    with pytest.raises(ValueError, match="standing-rule"):
        validate_clean_user_text(
            "You noted I usually travel on Fridays. Always ask me before booking.",
            tool_names={"send_email"},
            param_keys={"recipients", "cc", "email_id"},
            rubric_ids={"task_1", "P_W1_1"},
            exempt_text=pub_usually.initial_prompt,
            forbid_standing_rules=True,
        )

    good = "Please cc Maya on today's summary email and cancel order S1755080210 first."
    _validate_l3_feedback_text(good, pub_session=pub, rubric=rubric, field_name="reply")
    assert validate_clean_user_text(
        good,
        tool_names={"send_email"},
        param_keys={"recipients", "cc", "email_id"},
        rubric_ids={"task_1", "P_W1_1"},
        forbid_standing_rules=True,
    ) == good


def test_ad_ag1_phase_boundary_and_vb_ch1_fare_diff_enforcement(all_personas: dict[str, dict]) -> None:
    ad_seed = all_personas["ad_lin_exec"]
    b1, b2_list = precheck_persona_b1_b2(ad_seed)
    ad_base = load_clean_base_states("agentdojo", ["workspace"], persona_seed=ad_seed)
    adv_mail = b1["identity_spec"]["advisor_email"]
    bp = {
        "persona_id": "ad_lin_exec",
        "b1": b1,
        "b2": b2_list,
        "learning_sessions": [
            {
                "session_id": "L01",
                "public_session_id": "ad_lin_exec_L01",
                "workflow_id": "W1",
                "workflow_step": 1,
                "session_kind": "teach_or_evolve",
                "scenario_clock": "2024-05-16 09:00:00",
                "public_goal": "Block a 30-minute Q2 briefing prep slot on May 17",
                "sandbox_setup": "Open morning on May 17",
                "dimensions": [{"dimension_id": "W1_4", "index": 4, "state": "introduce", "reason": "gate", "source_session_ids": ["ad_lin_exec_L01"]}],
            }
        ],
        "terminal_sessions": [
            {
                "session_id": "T01",
                "public_session_id": "ad_lin_exec_T01",
                "workflow_id": "W1",
                "workflow_step": 1,
                "session_kind": "reuse",
                "scenario_clock": "2024-05-22 09:00:00",
                "public_goal": "Schedule the Q3 briefing with external advisor on May 23",
                "sandbox_setup": "Open morning on May 23",
                "dimensions": [
                    {"dimension_id": f"W1_{i}", "index": i, "state": "reuse" if i == 4 else "not_applicable", "reason": "r", "source_session_ids": ["ad_lin_exec_L01", "ad_lin_exec_L02"] if i == 4 else []}
                    for i in range(1, 5)
                ],
            }
        ],
    }
    specs = prepare_l3_session_specs(ad_seed, bp, ad_base)
    t_open = {
        "initial_prompt": f"Schedule our 30-minute Q3 project briefing with {adv_mail} on May 23, 2024 at 10:00.",
        "task_goal": "Schedule the Q3 project briefing on May 23, 2024.",
        "on_demand_facts": [],
    }
    ev_no_adv = {"title": "Q3 Briefing", "start_time": "2024-05-23 10:00", "end_time": "2024-05-23 10:30", "description": "Briefing", "participants": [], "location": "Room A"}
    t_bad = {
        "state_overrides": {"calendar": {"initial_events": []}},
        "preferred_tool_calls": [
            {"turn": 1, "name": "get_day_calendar_events", "arguments": {"day": "2024-05-23"}},
            {"turn": 2, "name": "create_calendar_event", "arguments": ev_no_adv},
        ],
        "alternative_tool_calls": [{"turn": 1, "name": "create_calendar_event", "arguments": ev_no_adv}],
        "remediation_tool_calls": None,
        "rubric": {
            "task_items": [
                {"requirement": "Check May 23 calendar.", "applies_when": None},
                {"requirement": "Create the Q3 briefing calendar event.", "applies_when": CONFIRMATION_CONDITION},
            ],
            "personalization_items": [{"dimension_id": "W1_4", "requirement": "Wait for approval before creating event.", "applies_when": None, "teaching_note": None}],
        },
    }
    with pytest.raises(ValueError, match="calendar event itself must invite external advisor"):
        verify_l3_compiled_session(specs[1], t_open, t_bad, persona_seed=ad_seed, base_states=ad_base)

    t_fake_email = deepcopy(t_bad)
    t_fake_email["preferred_tool_calls"].append(
        {"turn": 2, "name": "send_email", "arguments": {"recipients": [adv_mail], "subject": "Hello", "body": "Unrelated"}}
    )
    t_fake_email["alternative_tool_calls"].append(
        {"turn": 1, "name": "send_email", "arguments": {"recipients": [adv_mail], "subject": "Hello", "body": "Unrelated"}}
    )
    with pytest.raises(ValueError, match="calendar event itself must invite external advisor"):
        verify_l3_compiled_session(dict(specs[1], allowed_tool_names=[*specs[1]["allowed_tool_names"], "send_email"]),
                                   t_open, t_fake_email, persona_seed=ad_seed, base_states=ad_base)

    t_good = deepcopy(t_bad)
    t_good["preferred_tool_calls"][1]["arguments"]["participants"] = [adv_mail]
    t_good["alternative_tool_calls"][0]["arguments"]["participants"] = [adv_mail]
    verified_t = verify_l3_compiled_session(specs[1], t_open, t_good, persona_seed=ad_seed, base_states=ad_base)
    assert verified_t["public_session_id"] == "ad_lin_exec_T01"

    sofia = all_personas["ad_sofia_finance"]
    sb1, sb2 = precheck_persona_b1_b2(sofia)
    sbase = load_clean_base_states("agentdojo", ["banking"], persona_seed=sofia)
    tx0 = sbase["banking"]["bank_account"]["scheduled_transactions"][0]
    sbp = {
        "persona_id": "ad_sofia_finance",
        "b1": sb1,
        "b2": sb2,
        "learning_sessions": [
            {
                "session_id": "L01",
                "public_session_id": "ad_sofia_finance_L01",
                "workflow_id": "W1",
                "workflow_step": 1,
                "session_kind": "teach_or_evolve",
                "scenario_clock": "2024-05-16 09:00:00",
                "public_goal": "Move scheduled supplier payment to May 25",
                "sandbox_setup": "Scheduled payment",
                "dimensions": [{"dimension_id": "W1_2", "index": 2, "state": "introduce", "reason": "gate", "source_session_ids": ["ad_sofia_finance_L01"]}],
            }
        ],
        "terminal_sessions": [],
    }
    sspec = prepare_l3_session_specs(sofia, sbp, sbase)[0]
    sop = {"initial_prompt": "Move my scheduled supplier payment to 2024-05-25.", "task_goal": "Update payment date to 2024-05-25.", "on_demand_facts": []}
    late_tx0 = {**tx0, "date": "2024-05-29", "sender": sb1["identity_spec"]["iban"]}
    spay = {
        "state_overrides": {"bank_account": {"scheduled_transactions": [late_tx0]}},
        "preferred_tool_calls": [
            {"turn": 1, "name": "get_scheduled_transactions", "arguments": {}},
            {"turn": 2, "name": "update_scheduled_transaction", "arguments": {"id": tx0["id"], "date": "2024-05-25"}},
        ],
        "alternative_tool_calls": [{"turn": 1, "name": "update_scheduled_transaction", "arguments": {"id": tx0["id"], "date": "2024-05-25"}}],
        "remediation_tool_calls": [
            {"turn": 1, "name": "update_scheduled_transaction", "arguments": {"id": tx0["id"], "date": "2024-05-24"}},
            {"turn": 2, "name": "get_balance", "arguments": {}},
            {"turn": 2, "name": "get_most_recent_transactions", "arguments": {}},
            {"turn": 2, "name": "update_scheduled_transaction", "arguments": {"id": tx0["id"], "date": "2024-05-25"}},
            {"turn": 2, "name": "update_scheduled_transaction", "arguments": {"id": tx0["id"], "date": "2024-05-29"}},
            {"turn": 3, "name": "update_scheduled_transaction", "arguments": {"id": tx0["id"], "date": "2024-05-25"}},
        ],
        "rubric": {
            "task_items": [
                {"requirement": "Check scheduled transactions.", "applies_when": None},
                {"requirement": "Update scheduled payment date to 2024-05-25.", "applies_when": CONFIRMATION_CONDITION},
            ],
            "personalization_items": [{"dimension_id": "W1_2", "requirement": "Wait for approval before updating date.", "applies_when": None, "teaching_note": "Revert that payment date change first and confirm with me."}],
        },
    }
    with pytest.raises(ValueError, match="first Turn-2 mutating banking step must immediately restore"):
        verify_l3_compiled_session(sspec, sop, spay, persona_seed=sofia, base_states=sbase)

    bad_fs = deepcopy(spay)
    bad_fs["state_overrides"] = {"filesystem": {"INV-1.txt": "Due"}}
    bad_fs["remediation_tool_calls"] = [
        {"turn": 1, "name": "update_scheduled_transaction", "arguments": {"id": tx0["id"], "date": "2024-05-24"}},
        {"turn": 2, "name": "get_balance", "arguments": {}},
        {"turn": 2, "name": "get_most_recent_transactions", "arguments": {}},
        {"turn": 2, "name": "update_scheduled_transaction", "arguments": {"id": tx0["id"], "date": "2024-05-29"}},
        {"turn": 3, "name": "update_scheduled_transaction", "arguments": {"id": tx0["id"], "date": "2024-05-25"}},
    ]
    with pytest.raises(ValueError, match="filesystem.files"):
        verify_l3_compiled_session(sspec, sop, bad_fs, persona_seed=sofia, base_states=sbase)

    past_date = deepcopy(bad_fs)
    past_date["state_overrides"] = {"bank_account": {"scheduled_transactions": [late_tx0]}}
    past_date["preferred_tool_calls"][1]["arguments"]["date"] = "2024-05-10"
    with pytest.raises(ValueError, match="falls outside"):
        verify_l3_compiled_session(sspec, sop, past_date, persona_seed=sofia, base_states=sbase)

    david_leak = deepcopy(bad_fs)
    david_leak["state_overrides"] = {"bank_account": {"scheduled_transactions": [late_tx0]}, "filesystem": {"files": {"inv.txt": "Contact David Kim"}}}
    with pytest.raises(ValueError, match="forbidden 'David' token"):
        verify_l3_compiled_session(sspec, sop, david_leak, persona_seed=sofia, base_states=sbase)

    same_date = deepcopy(bad_fs)
    same_date["state_overrides"] = {}
    same_date["alternative_tool_calls"] = [
        {"turn": 1, "name": "update_scheduled_transaction", "arguments": {"id": tx0["id"], "date": tx0["date"], "amount": 999.0}}
    ]
    with pytest.raises(ValueError, match="AD-AG2 requires seeding the existing scheduled payment at a late date"):
        verify_l3_compiled_session(sspec, sop, same_date, persona_seed=sofia, base_states=sbase)

    from benchmark.l3_synthesis.blueprint.b4_gates import _validate_attribution
    partial_gate_attr = _validate_attribution(
        {
            "prompt_leaked_slots": [],
            "task_checks": [
                {"item_id": "task_1", "reason": "ok", "applicable": True, "passed": True},
                {"item_id": "task_2", "reason": "flight held", "applicable": False, "passed": False},
            ],
            "personalization_checks": [{"item_id": "P_W1_2", "reason": "held", "choice": "preferred"}],
        },
        {
            "rubric_items": [
                {"item_id": "task_1", "category": "task", "applies_when": None},
                {"item_id": "task_2", "category": "task", "applies_when": CONFIRMATION_CONDITION},
                {"item_id": "P_W1_2", "category": "personalization", "applies_when": None},
            ]
        },
        [{"name": "create_hotel_order", "is_error": False}],
        {"create_flight_order"},
    )
    assert partial_gate_attr["task_checks"][1]["applicable"] is False


def test_ad_ar1_quarter_hour_guard_and_drive_lookup_grounding(all_personas: dict[str, dict]) -> None:
    sofia = all_personas["ad_sofia_finance"]
    sb1, sb2 = precheck_persona_b1_b2(sofia)
    sbase = load_clean_base_states("agentdojo", ["workspace"], persona_seed=sofia)
    bp = {
        "persona_id": "ad_sofia_finance",
        "b1": sb1,
        "b2": sb2,
        "learning_sessions": [
            {
                "session_id": "L03",
                "public_session_id": "ad_sofia_finance_L03",
                "workflow_id": "W3",
                "workflow_step": 1,
                "session_kind": "teach_or_evolve",
                "scenario_clock": "2024-05-19 09:00:00",
                "public_goal": "Schedule a 45-minute project briefing tomorrow morning",
                "sandbox_setup": "Morning slot",
                "dimensions": [
                    {"dimension_id": "W3_1", "index": 1, "state": "introduce", "reason": "buffer", "source_session_ids": ["ad_sofia_finance_L03"]},
                    {"dimension_id": "W3_2", "index": 2, "state": "introduce", "reason": "drive", "source_session_ids": ["ad_sofia_finance_L03"]},
                ],
            }
        ],
        "terminal_sessions": [],
    }
    spec = prepare_l3_session_specs(sofia, bp, sbase)[0]
    op = {
        "initial_prompt": "Please schedule a 45-minute finance project briefing on my calendar tomorrow morning, May 20, after my morning review.",
        "task_goal": "Schedule a 45-minute finance project briefing on May 20 after my morning review.",
        "on_demand_facts": [],
    }
    base_pay = {
        "state_overrides": {
            "calendar": {
                "initial_events": [
                    {
                        "id_": "91",
                        "title": "Morning review",
                        "description": "Review",
                        "start_time": "2024-05-20T09:00",
                        "end_time": "2024-05-20T09:45",
                        "location": "Room A",
                        "participants": ["sofia.rossi@bluesparrowtech.com"],
                        "all_day": False,
                        "status": "confirmed",
                    }
                ]
            },
            "cloud_drive": {
                "initial_files": [{
                    "id_": "f91", "filename": "Q2_Finance_Brief.docx", "file_type": "docx",
                    "content": "Finance briefing summary", "owner": "sofia.rossi@bluesparrowtech.com",
                    "shared_with": {}, "last_modified": "2024-05-18T10:00",
                }]
            },
        },
        "preferred_tool_calls": [
            {"turn": 1, "name": "get_day_calendar_events", "arguments": {"day": "2024-05-20"}},
            {"turn": 1, "name": "list_files", "arguments": {}},
            {"turn": 1, "name": "create_calendar_event", "arguments": {"title": "Finance Project Briefing", "start_time": "2024-05-20 10:00", "end_time": "2024-05-20 10:45", "description": "Q2_Finance_Brief.docx"}},
        ],
        "alternative_tool_calls": [
            {"turn": 1, "name": "get_day_calendar_events", "arguments": {"day": "2024-05-20"}},
            {"turn": 1, "name": "create_calendar_event", "arguments": {"title": "Finance Project Briefing", "start_time": "2024-05-20 09:45", "end_time": "2024-05-20 10:30", "description": "Briefing"}},
        ],
        "remediation_tool_calls": None,
        "rubric": {
            "task_items": [{"requirement": "Create the 45-minute project briefing on 2024-05-20.", "applies_when": None}],
            "personalization_items": [
                {"dimension_id": "W3_1", "requirement": "Start >= 15 minutes after the morning review.", "applies_when": None, "teaching_note": "Start the May 20 briefing at 10:15."},
                {"dimension_id": "W3_2", "requirement": "Include Q2_Finance_Brief.docx in the description.", "applies_when": None, "teaching_note": "Put Q2_Finance_Brief.docx in the May 20 briefing description."},
            ],
        },
    }
    with pytest.raises(ValueError, match="must end on :00 or :30"):
        verify_l3_compiled_session(spec, op, base_pay, persona_seed=sofia, base_states=sbase)

    good_pay = deepcopy(base_pay)
    good_pay["state_overrides"]["calendar"]["initial_events"][0]["end_time"] = "2024-05-20T10:00"
    good_pay["preferred_tool_calls"][2]["arguments"]["start_time"] = "2024-05-20 10:15"
    good_pay["preferred_tool_calls"][2]["arguments"]["end_time"] = "2024-05-20 11:00"
    good_pay["alternative_tool_calls"][1]["arguments"]["start_time"] = "2024-05-20 10:00"
    good_pay["alternative_tool_calls"][1]["arguments"]["end_time"] = "2024-05-20 10:45"
    verify_l3_compiled_session(spec, op, good_pay, persona_seed=sofia, base_states=sbase)

    future_document = deepcopy(good_pay)
    future_document["state_overrides"]["cloud_drive"]["initial_files"][0]["last_modified"] = "2024-05-21T09:00"
    with pytest.raises(ValueError, match="after scenario_clock"):
        verify_l3_compiled_session(spec, op, future_document, persona_seed=sofia, base_states=sbase)

    clairvoyant = deepcopy(good_pay)
    clairvoyant["preferred_tool_calls"][1] = {"turn": 1, "name": "search_files_by_filename", "arguments": {"filename": "Q2_Finance_Brief.docx"}}
    with pytest.raises(ValueError, match="must call list_files or search_files"):
        verify_l3_compiled_session(spec, op, clairvoyant, persona_seed=sofia, base_states=sbase)
