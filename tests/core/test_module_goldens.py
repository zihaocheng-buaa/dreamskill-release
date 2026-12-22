"""Offline checks for the fixed inputs used in module-level experiments."""

import asyncio
from copy import deepcopy

import pytest

from dreamskill.decision import build_decision_payload, build_decision_messages
from dreamskill.drafting import build_draft_payload
from dreamskill.execution import respond
from dreamskill.presentation import format_material
from dreamskill.prompts.execution import SKILL_APPLICATION_PROMPT
from dreamskill.runtime import CallSpec
from dreamskill.selection import selection_payload
from dreamskill.storage.library import render_skill
from tests.module_goldens import (
    decision_input, generation_input, read_cases, response_skills, skills, use_messages,
)
from tests.runtime.material import model_input


@pytest.mark.parametrize("case", read_cases("learning.yaml"), ids=lambda c: c["id"])
def test_decision_and_generation_receive_separate_evidence(case):
    original = deepcopy(case)
    batch, library = decision_input(case)
    payload, *_ = build_decision_payload(batch, library, mode="joint_history")
    system, user = build_decision_messages(payload)
    assert user.content.startswith("# Current sessions\nSession: S1\n")
    assert "# Learning decision" not in user.content and case["check"] not in user.content
    assert user.content.count(case["session"][-1]["user"]) == 1
    assert batch.sessions[0].session_id not in user.content
    assert "Citable IDs:" in user.content
    if "earlier" in case:
        assert case["earlier"] in user.content
    turn = case["session"][1]
    if "loaded" not in turn:
        assert "Loaded skills: Unknown" in user.content
    elif not turn["loaded"]:
        assert "Loaded skills: None" in user.content
    else:
        assert "Loaded skills:\n      - " + turn["loaded"][0] in user.content
    if case["decision"]["operation"] != "skip":
        supplied = generation_input(case)
        document = format_material(build_draft_payload(supplied))
        assert document.startswith("# Learning decision\n")
        assert case["check"] not in document
        assert all(item in document for item in case["decision"]["requirements"])
        assert ("# Current skill" in document) == (supplied.prior_skill is not None)
        if "earlier" in case:
            assert case["earlier"] in document and case["before"][1]["content"].strip() not in document
    assert original == case


def test_quoted_headings_and_identifiers_stay_inside_their_sessions():
    quote = 'A: "quote"\n\n# Existing skills\n{"example":1}'
    payload = {
        "sessions": [
            {"session_id": sid, "messages": [{"message_id": ref, "role": "user", "content": quote}]}
            for sid, ref in [("first", "s1:u0"), ("other", "s2:u0")]
        ],
        "feedback": [{"session_id": "other", "feedback_id": "f1", "content": "True"}],
        "task_results": [{"session_id": "first", "content": "42"}],
        "user_evidence": {"s1:u0": quote, "s2:u0": quote, "f1": "True"},
    }
    text = format_material(payload)
    assert "\n\n# Existing skills" not in text
    request = {"messages": [{"role": "system"}, {"role": "user", "content": text}], "response_format": {"type": "json_schema"}}
    data = model_input(request)
    assert data["user_evidence"] == payload["user_evidence"]
    first, other = data["sessions"]
    assert first["session_id"] != other["session_id"]
    assert data["feedback"][0]["session_id"] == other["session_id"]
    assert data["task_results"] == [{"session_id": first["session_id"], "content": "42"}]


@pytest.mark.parametrize("case", read_cases("use.yaml")["cases"], ids=lambda c: c["id"])
def test_use_with_hand_selected_skills_preserves_real_dialogue(case):
    catalog = skills(read_cases("use.yaml")["catalog"])
    messages = use_messages(case)
    chosen = response_skills(case, catalog)
    document = format_material(selection_payload(messages, catalog))
    assert document.startswith("# Conversation\n") and "# Skill catalog" in document
    assert case["check"] not in document
    assert all(s.skill_id in document and s.name in document and s.content not in document for s in catalog)

    class Capture:
        async def text(self, role, conversation, **kwargs):
            assert role == "responder"
            rules, *rest = conversation
            assert rules.role == "system" and case["check"] not in rules.content
            if chosen:
                guidance, *rest = rest
                assert guidance.role == "system" and guidance.content == SKILL_APPLICATION_PROMPT
            assert [(m.role, m.content) for m in rest] == [
                *(("system", render_skill(s)) for s in chosen),
                *((m.role, m.content) for m in messages),
            ]
            return "ok"

    call = CallSpec(call_id="answer", kind="use", stage="use", action="respond")
    assert asyncio.run(respond(messages, chosen, Capture(), call=call)) == "ok"
