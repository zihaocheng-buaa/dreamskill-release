import asyncio
from collections import deque
import json

import pytest

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint import run_b4_persona, run_blueprint
from benchmark.l1_synthesis.blueprint.b3_audit_prompts import AUDIT_B3_SESSION, AUDIT_B3_WORKFLOW
from benchmark.l1_synthesis.blueprint.b3_prompts import WORKFLOW_TERMINAL, WORKFLOW_TIMELINE
from benchmark.l1_synthesis.blueprint.b4_audit_prompts import AUDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_prompts import SESSION_PROMPT, SESSION_RUBRIC
from benchmark.l1_synthesis.blueprint.prompts import AUDIT_B2_WORKFLOW, CLUSTER_WORKFLOWS, EXTRACT_SEEDS, WORKFLOW_FINAL
from benchmark.l1_synthesis.source import load
from eval.prompts import RUBRIC_CHECK_PROMPT


A, B = "W1_1", "W1_2"
SPOILER = "Add an editor-only handoff."
PRIVATE = "Attach an operational readiness table"
INLINE = "Draft excerpt\n\n| Metric | April |\r\n|:--|--:|\r\n| Recall | 93% |  \r\n"
FACTS = ["I can confirm the approval happened Monday."]


class OfflineRepairClient:
    model = "offline-model"
    effort = "high"
    max_tokens = None
    use_response_format = True

    def __init__(self, output, responses=None, text=None):
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.responses = {prompt: rows if callable(rows) else deque(rows)
                          for prompt, rows in (responses or {}).items()}
        if AUDIT_B3_WORKFLOW in self.responses:
            self.responses.setdefault(AUDIT_B3_SESSION, lambda *_: dict(decision="pass", findings=[]))
        self.text = text
        self.calls = []
        self.text_calls = []

    def log(self, label):
        with (self.output / "api_metrics.jsonl").open("a", encoding="utf-8") as file:
            print(json.dumps(dict(label=label, input_tokens=100, output_tokens=50)), file=file)

    async def ask_messages(self, label, messages, *, json_mode=True, cache):
        assert not cache and [row["role"] for row in messages[:2]] == ["system", "user"]
        system, text = [row["content"] for row in messages[:2]]
        if len(messages) > 2:
            assert system.startswith(RUBRIC_CHECK_PROMPT)
            assert [row["role"] for row in messages[2:]] == ["assistant", "user"]
            assert messages[-1]["content"].startswith("Validation error:")
        prompt = RUBRIC_CHECK_PROMPT if system.startswith(RUBRIC_CHECK_PROMPT) else system.removesuffix(
            "\nReturn exactly one JSON object."
        )
        self.calls.append((label, prompt, text))
        self.log(label)
        responses = self.responses[prompt]
        payload = json.loads(text) if prompt == RUBRIC_CHECK_PROMPT else text
        return json.dumps(responses(label, payload) if callable(responses) else responses.popleft())

    async def ask_text(self, label, system_prompt, user_text, *, cache):
        assert not cache
        self.text_calls.append((label, system_prompt, user_text))
        self.log(label)
        return self.text(label, system_prompt, user_text)


def _final(carrier, *, revised=False):
    recipient = "operators" if revised else "a partner"
    return dict(preferences=[
        dict(scope=f"When drafting a {carrier} update", earlier_prefer=None,
             prefer=PRIVATE if revised else f"Lead with {carrier} metrics"),
        dict(scope=f"When sharing a {carrier} handoff", earlier_prefer=None,
             prefer=f"Append a draft {carrier} handoff for the editor"),
    ], queries=[
        dict(query=query, triggered_preferences=[dict(index=i, reason="Supports a concrete choice.") for i in (1, 2)])
        for query in (
            f"Draft a {carrier} update for {recipient}.",
            f"Prepare a {carrier} restart update after the maintenance handoff for the incoming shift.",
        )
    ])


def _audit(*, revise=False):
    return dict(
        decision="revise" if revise else "pass",
        dimension_findings=[
            dict(index=1, status="revise" if revise else "pass", earlier_status="not_applicable", hit_queries=[],
                 reason="Check divergence from the default."),
            dict(index=2, status="pass", earlier_status="not_applicable", hit_queries=[], reason="Separate deliverable."),
        ],
        coherence_ok=True, coherence_finding="The deliverables fit together.", query_findings=[],
        revision_instructions="Use a readiness table." if revise else None,
    )


def _timeline(carrier, n):
    return dict(sessions=[
        dict(query=f"Draft the {carrier} learning update {step}.", materials=None, dimensions=[
            dict(index=index, state="introduce" if step == index else "reuse")
            for index in range(1, min(2, step) + 1)
        ]) for step in range(1, n + 1)
    ])


def _terminal(carrier, *, extra=False):
    return dict(sessions=[
        dict(query=f"Draft the {carrier} terminal update {step}.", materials=None, dimensions=[
            dict(index=index, state="not_applicable" if step == 2 and index == 1 else "reuse")
            for index in (1, 2)
        ]) for step in range(1, 3 if extra else 2)
    ])


def _card(query, *, spoiler=False, spoiler_field=None):
    text = f"{query} Audience is external. April covers only weekdays."
    if spoiler_field == "initial_prompt" or (spoiler and spoiler_field is None):
        text += " " + SPOILER
    has_goal_spoiler = spoiler_field == "task_goal" or (spoiler and spoiler_field is None)
    return dict(initial_prompt=f"{text}\n\n{INLINE}End of draft.",
                task_goal=f"I want a complete update. {SPOILER}" if has_goal_spoiler else "I want a complete update.",
                on_demand_facts=[*FACTS, SPOILER] if spoiler_field == "on_demand_facts" else FACTS)


def _rubric(dim_ids):
    return dict(task_items=[dict(requirement="Covers April metrics."), dict(requirement="Returns the complete note.")],
                personalization_items=[dict(dimension_id=did, requirement=f"Private criterion for {did}.")
                                       for did in dim_ids])


def _locations(bp):
    return {(r["workflow_id"], phase, r["workflow_step"]): r
            for phase in ("learning", "terminal") for r in bp[f"{phase}_sessions"]}


def _slots(row):
    return [entry["dimension_id"] for entry in row["dimensions"] if entry["state"] != "not_applicable"]


def _check(iid, status):
    return dict(item_id=iid, status=status, reason=f"Test verdict for {iid}: {status}.")


@pytest.fixture
def workspace(tmp_path, request):
    raw = load(7, dict(occupation={"current_role": "Deployment lead"}, conversations={
        "work": [dict(conversations=[dict(role="user", content=text)]) for text in
                 ("My current status draft needs an editor's handoff.",
                  "Can you polish my plant rollout status note?",
                  "Can you help refine my warehouse update?",
                  "Please help me draft the supplier notice.",
                  "How should we archive last quarter's memos?")],
    }))
    workflows = [
        dict(name="Plant updates", deliverable="Status email", typical_matters=["Pilot updates"],
             sessions=["S01", "S02"]),
        dict(name="Warehouse updates", deliverable="Status email", typical_matters=["Pilot updates"],
             sessions=["S03", "S04"]),
    ]
    source = tmp_path / "source"
    gen = OfflineRepairClient(source / "personas" / "7", {
        CLUSTER_WORKFLOWS: [dict(workflows=workflows)],
        EXTRACT_SEEDS: [dict(preferences=[]), dict(preferences=[])],
        WORKFLOW_FINAL: [_final("plant"), _final("warehouse")], AUDIT_B2_WORKFLOW: [_audit(), _audit()],
        WORKFLOW_TIMELINE: [_timeline("plant", 3), _timeline("warehouse", 3)],
        WORKFLOW_TERMINAL: [_terminal("plant"), _terminal("warehouse")],
        AUDIT_B3_WORKFLOW: [dict(decision="pass", findings=[])] * 2,
    })
    bp = asyncio.run(run_blueprint(gen, raw, session_concurrency=1))
    rows = [*bp["learning_sessions"], *bp["terminal_sessions"]]
    spoiler_field = getattr(request, "param", None)
    gen.responses[SESSION_PROMPT] = deque(
        _card(r["query"], spoiler=True, spoiler_field=spoiler_field) if r["session_id"] == "T01" else _card(r["query"])
        for r in rows
    )
    gen.responses[SESSION_RUBRIC] = deque(_rubric(_slots(r)) for r in rows)
    gen.responses[AUDIT_B4_SESSION] = deque(dict(decision="pass", findings=[]) for _ in rows)
    asyncio.run(run_b4_persona(gen, raw, bp, dataset_dir=source / "dataset", session_concurrency=1))
    return raw, bp, source


def _noskill(tmp_path, bp, source, hits, *, system_name="noskill", failed=None):
    directory = tmp_path / system_name
    write_json(directory / "run.json", dict(system_name=system_name, level=1))
    rubrics = read_json(source / "dataset" / "private" / "rubrics" / "p7.json")["rubrics"]
    for idx, (row, rubric) in enumerate(zip([*bp["learning_sessions"], *bp["terminal_sessions"]], rubrics)):
        sid, pub_sid = row["session_id"], row["public_session_id"]
        context = dict(user_id="p7", session_id=pub_sid, phase="learning" if sid[0] == "L" else "terminal",
                       session_kind=row["session_kind"])
        saved = read_json(source / "personas" / "7" / "sessions" / f"{sid}.json")
        checks = [_check(iid, "fail" if (sid, iid) == failed else "pass") for iid in ("T1", "T2")]
        checks.extend(_check(f"P_{did}", "pass" if (sid, did) in hits else "fail") for did in _slots(row))
        write_json(directory / "trajectories" / "p7" / "sessions" / f"{pub_sid}.json", dict(
            **context, messages=[dict(content=saved["prompt"]["initial_prompt"])],
            assistant_replies=[dict(content=f"Original zero-history reply for {sid}.")],
            simulator_turns=[dict(rubric_check=dict(item_checks=checks))],
        ))
        write_json(directory / "report" / "scores" / f"{idx:04d}_{pub_sid}.json", dict(
            **context, rubric_items=rubric["rubric_items"], active_facts=rubric["active_facts"],
            turn1_score_status="scored", turn1_grades=checks,
        ))
    return directory


def _diagnosis(did, *, pref="none", spoiler=False):
    return dict(task_diagnoses=[], personalization_diagnoses=[dict(
        item_id=f"P_{did}", dimension_id=did, observed_default_behavior="Opened with metrics in prose.",
        preference_defect=pref, prompt_defect="explicit_spoiler" if spoiler else "none",
        spoiler_quote=SPOILER if spoiler else None, neutral_prompt_edit="Remove the extra directive." if spoiler else None,
        rubric_defect="none", rubric_note=None, judge_misread=False,
    )])


def _judge(label, payload):
    positive = "focused" in label or "calibration" in label
    return dict(item_checks=[_check(item["item_id"], "pass" if item["category"] == "task" or positive else "fail")
                             for item in payload["rubric"]])


def _repair_judge(output, grade=_judge, *, b3=None, b4=None):
    return OfflineRepairClient(output, {
        RUBRIC_CHECK_PROMPT: grade,
        AUDIT_B3_WORKFLOW: b3 or (lambda *_: dict(decision="pass", findings=[])),
        AUDIT_B4_SESSION: b4 or (lambda *_: dict(decision="pass", findings=[])),
    })
