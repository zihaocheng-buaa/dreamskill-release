import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest

from benchmark.l1_synthesis import stage1_prompts
from benchmark.l1_synthesis.stage2_probe import JUDGE, NOSKILL_SYSTEM_PROMPT, TRANSFER_TASK
from benchmark.l1_synthesis.stage2_repair import REPAIR_MATERIALS
from benchmark.l2_synthesis import stage2_prompts, stage3_prompts


JSON_SUFFIX = "\nReturn exactly one JSON object."
STEPS = {
    stage1_prompts.CLUSTER + JSON_SUFFIX: "cluster",
    stage1_prompts.DOMAIN + JSON_SUFFIX: "domain",
    stage2_prompts.PREFERENCE_PLAN + JSON_SUFFIX: "plan",
    stage2_prompts.LEARNING_SCHEDULE + JSON_SUFFIX: "schedule",
    stage2_prompts.LEARNING_DETAIL + JSON_SUFFIX: "detail",
    stage2_prompts.TERMINAL_OUTLINE + JSON_SUFFIX: "terminal",
    REPAIR_MATERIALS + JSON_SUFFIX: "repair",
    stage3_prompts.LEARNING_COMPILE: "learning",
    stage3_prompts.TERMINAL_COMPILE: "terminal_compile",
    stage3_prompts.BLIND_ASSISTANT_SYSTEM: "blind",
    stage3_prompts.BLIND_PROBE_JUDGE: "judge",
    JUDGE + JSON_SUFFIX: "neutral_judge",
    TRANSFER_TASK + JSON_SUFFIX: "transfer_task",
}


def cli(*args, module="benchmark.l2_synthesis"):
    return subprocess.run(
        [sys.executable, "-m", module, *map(str, args)], capture_output=True, text=True,
        env={**os.environ, "OPENAI_API_KEY": "local"}, timeout=30,
    )


@pytest.fixture
def gateway(reply):
    state = SimpleNamespace(calls=[], corrections=[], reply=reply)
    errors = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert self.path == "/v1/chat/completions"
                assert request["stream"] and request["stream_options"] == {"include_usage": True}
                system, user = request["messages"][:2]
                if "temperature" in request:
                    assert system["content"] == NOSKILL_SYSTEM_PROMPT and request["temperature"] in {0, 0.7}
                    step = "neutral_blind"
                else:
                    step = STEPS[system["content"]]
                if step in {"blind", "neutral_blind"}:
                    assert "response_format" not in request and len(request["messages"]) == 2
                    payload = user["content"]
                else:
                    assert request["response_format"] == {"type": "json_object"}
                    payload = json.loads(user["content"])
                    if step == "judge":
                        for item in payload["task_items"]:
                            assert set(item) == {"item_id", "requirement", "applies_when"}
                        for item in payload["personalization_items"]:
                            assert set(item) == {"slot_id", "requirement", "applies_when", "teaching_note"}
                state.calls.append((step, payload, system["content"]))
                if len(request["messages"]) > 2:
                    state.corrections.append(request["messages"][-1]["content"])
                response = state.reply(step, payload)
                content = response if step in {"blind", "neutral_blind"} else json.dumps(response)
                chunk = dict(id="c", object="chat.completion.chunk", created=0, model=request["model"])
                answer = dict(chunk, choices=[dict(index=0, delta=dict(role="assistant", content=content),
                                                   finish_reason="stop")])
                usage = dict(chunk, choices=[], usage=dict(prompt_tokens=10, completion_tokens=5, total_tokens=15))
                body = f"data: {json.dumps(answer)}\n\ndata: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (KeyError, ValueError, AssertionError) as exc:
                errors.append(exc)
                self.send_error(400, str(exc))

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        state.endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield state
        finally:
            server.shutdown()
            thread.join()
            assert not errors, errors


@pytest.fixture
def project(tmp_path, gateway):
    raw, run, output = (tmp_path / name for name in ("raw", "run", "dataset"))
    raw.mkdir()
    entries = [dict(conversations=[dict(role="user", content=text)]) for text in (
        "Lead with the attendance total for my recap.", "Can you draft a quick invitation?",
        "Please look over today's project note.", "Confidential voice sample.",
    )]
    entries[3]["sensitive_info"] = "confidential"
    persona = dict(name="Morgan", occupation="Organizer", conversations=dict(work=entries))
    (raw / "raw_data_x_persona1.json").write_text(json.dumps({"1": persona}))
    args = ["--raw-personas-dir", raw, "--personas", 1, "--run-dir", run, "--output", output,
            "--base-url", gateway.endpoint, "--batch-size", 2, "--max-validation-retries", 0]
    return args, run, output


NOTES = {
    "L01": "Move the attendance total to the first sentence.",
    "L02": "Open the reading recap with the attendance total.",
    "L03": "Open the anniversary recap with the guest's greeting.",
    "L04": "Put the total of 22 in the opening sentence.",
}
HOST_NOTE = "Close the recap with a question for the host."


def model_reply(step, payload):
    if step == "cluster":
        return dict(task_domains=[dict(id="D1", name="Work", description="Draft project recaps",
                                       typical_deliverables=["recap"], session_refs=list(payload["sessions"]),
                                       core_workflows=[dict(workflow_id="D1_W1", name="Project recaps", deliverable="Recap")])],
                    other_sessions=[])
    if step == "domain":
        return dict(preferences=[dict(statement="Lead project recaps with the attendance total.",
                                      evidence=[dict(ref="work/0", turn=1, quote="Lead with the attendance total")])])
    if step == "plan":
        rule = dict(rule_id="R01", op="add", target_rule_id=None, domain_scope="single_domain", domains=["D1"],
                    trigger_condition=None, scope="Project recaps", statement="Give attendance first.",
                    competent_alternative="Open with the milestone and include attendance later.",
                    motivating_situation="Readers compare attendance across projects.",
                    reason="The attendance figure should be easy to find.", seed_refs=["D1_P1"],
                    workflow_ids=["D1_W1"], fallback_rule_id=None, neutral_example=dict(
                        material="Recap the opening and 31 attendees.",
                        preferred_delivery="31 people attended the opening.",
                        alternative_delivery="The room opened to 31 attendees.",
                        alternative_reason="The room opening is the project milestone.",
                    ))
        return dict(rules=[
            rule,
            dict(rule, rule_id="R02", op="temporary", target_rule_id="R01",
                 statement="Open the anniversary recap with a participant quote.",
                 competent_alternative="Open with the attendance figure."),
            dict(rule, rule_id="R03", statement=HOST_NOTE, competent_alternative="Close with a factual summary."),
        ])
    if step == "schedule":
        row = dict(session_id="L01", domains=["D1"], session_kind="teach_or_evolve", premise="The spring recap is due.",
                   uses=[], rule_change_ids=["R01"], one_time_idea=None, workflow_id="D1_W1", required_reuse_ids=[])
        return dict(learning_sessions=[
            row, dict(row, session_id="L02", premise="Write a reading recap.", rule_change_ids=["R03"],
                      required_reuse_ids=["R01"]),
            dict(row, session_id="L03", premise="Write an anniversary recap.", rule_change_ids=["R02"],
                 required_reuse_ids=["R03"]),
            dict(row, session_id="L04", premise="Write a summer recap.", session_kind="reuse",
                 rule_change_ids=[], required_reuse_ids=["R01", "R03"]),
        ])
    if step in {"detail", "terminal"}:
        closer = dict(mode="apply", rule_id="R03", trigger_fact="The host will read the recap.",
                      expected_choice=HOST_NOTE)

        def recap(sid, season, material, rid, choice):
            return dict(session_id=sid, task=f"Draft the {season} recap.", required_materials=[material],
                        public_obligations=[f"Summarize the {season} event."], not_triggered_notes={},
                        personalization_plan=[dict(mode="apply", rule_id=rid, trigger_fact=material, expected_choice=choice)])

        if step == "terminal":
            row = recap("T01", "fall", "The portal opened for 35 visitors.", "R01", "Open with the total of 35.")
            row["personalization_plan"].append(closer)
            return dict(terminal_sessions=[dict(row, domains=["D1"], session_kind="reuse", cross_domain_controls={},
                                                workflow_id="D1_W1", scenario="Portal opening")])
        rows = [
            recap("L01", "spring", "31 attended the opening.", "R01", "Open with attendance."),
            recap("L02", "reading", "28 attended the poetry reading.", "R01", "Open with the total of 28."),
            recap("L03", "anniversary", "A guest said 'welcome'.", "R02", "Lead with the guest's quote."),
            recap("L04", "summer", "22 attended the reading.", "R01", "Open with the total of 22."),
        ]
        for row in rows[1:]:
            row["personalization_plan"].append(closer)
        by_sid = {row["session_id"]: dict(row, one_time=[]) for row in rows}
        for target in payload["batch_sessions"]:
            for item in by_sid[target["session_id"]]["personalization_plan"]:
                if item["rule_id"] in target["restoration_sources"]:
                    item["choice_if_exception_continued"] = "Open with a reader quote."
        return dict(sessions=[by_sid[item["session_id"]] for item in payload["batch_sessions"]])
    if step in {"learning", "terminal_compile"}:
        row = payload["target_session"]
        public = dict(initial_prompt=f"{row['task']} {' '.join(row['required_materials'])}")
        criteria = [dict(slot_id=s["slot_id"], requirement=s["expected_choice"], applies_when=None)
                    for s in row["personalization_slots"]]
        if step == "learning":
            for criterion in criteria:
                criterion["teaching_note"] = HOST_NOTE if criterion["slot_id"] == "use_R03" else NOTES[row["session_id"]]
        return dict(public=public, user_card=dict(task_goal=row["task"], on_demand_facts=[]),
                    rubric=dict(task_items=[dict(obligation_index=o["obligation_index"],
                                                        requirement=o["obligation"], applies_when=None)
                                                   for o in row["public_obligations"]],
                                    personalization_items=criteria))
    if step == "transfer_task":
        return {"material": "Draft a recap for the friends of the library after the book exchange."}
    if step == "neutral_blind":
        return "The room opened to 31 attendees."
    if step == "neutral_judge":
        return dict(single_axis=True, realistic_habit=True, competent_alternative=True, reason="The milestone leads.")
    if step == "blind":
        return payload.split("recap. ")[1]
    assert step == "judge"
    assert payload.keys() == {"initial_prompt", "blind_assistant_reply", "task_items", "personalization_items", "decision_context"}
    return dict(task_checks=[dict(item_id=o["item_id"], applicable=True, satisfied_by_blind_reply=True,
                                  reason="The event is covered.", classification="task_pass",
                                  reply_quote=payload["blind_assistant_reply"]) for o in payload["task_items"]],
                checks=[dict(slot_id=s["slot_id"], applicable=True, satisfied_by_blind_reply=False,
                             note_is_local=True, classification="competent_alternative",
                             reply_quote=payload["blind_assistant_reply"],
                             reason="The opening misses the user's choice.") for s in payload["personalization_items"]])


@pytest.fixture
def reply():
    return model_reply
