import json
import re
from collections import deque

import pytest

from benchmark.data import write_json
from benchmark.l1_synthesis.blueprint.b3_audit_prompts import (
    AUDIT_B3_SESSION, AUDIT_B3_WORKFLOW, EDIT_B3_OUTLINES, EDIT_B3_SESSION,
)
from benchmark.l1_synthesis.blueprint.b3_prompts import WORKFLOW_TERMINAL, WORKFLOW_TIMELINE
from benchmark.l1_synthesis.blueprint.b4_audit_prompts import AUDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_calibration_prompts import (
    CALIBRATE_NEGATIVE_REPLY_SYSTEM_PROMPT, CALIBRATE_POSITIVE_REPLY_SYSTEM_PROMPT, COMPETING_PREFERENCES,
    FOCUSED_CONTEXT_REPLY_SYSTEM_PROMPT,
)
from benchmark.l1_synthesis.blueprint.b4_prompts import SESSION_PROMPT, SESSION_RUBRIC
from benchmark.l1_synthesis.blueprint.prompts import (
    AUDIT_B2_WORKFLOW, CLUSTER_WORKFLOWS, EDIT_B2_WORKFLOW, EXTRACT_SEEDS, WORKFLOW_FINAL,
)
from benchmark.l1_synthesis.source import load
from benchmark.tests import l1_blueprint_repair_fixtures as repair, l1_blueprint_replay as replay
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient
from eval.prompts import RUBRIC_CHECK_PROMPT


A, B = ("W1_1", "W1_2")


class OfflineClient:
    model, effort = "offline-model", "high"
    max_tokens = None
    use_response_format = True

    def __init__(self, output, responses=None):
        self.output = output
        self.responses = {prompt: deque(rows) for prompt, rows in (responses or {}).items()}
        self.calls = []

    async def ask_messages(self, label, messages, *, json_mode=True, cache):
        assert not cache and [row["role"] for row in messages] == ["system", "user"]
        suffix = "\nReturn exactly one JSON object."
        assert messages[0]["content"].endswith(suffix)
        prompt = messages[0]["content"].removesuffix(suffix)
        markdown = messages[1]["content"]
        assert markdown.startswith("## ") and not markdown.lstrip().startswith("{")
        self.calls.append((prompt, markdown))
        result = self.responses[prompt].popleft()
        if isinstance(result, ValueError):
            raise result
        return result if isinstance(result, str) else json.dumps(result)


def _source():
    def transcript(*turns):
        return dict(conversations=[dict(role=role, content=text) for role, text in turns])

    return load(7, dict(
        occupation={"current_role": "Exhibition producer"},
        conversations={
            "work": [
                transcript(("user", "I usually check setup risk first."), ("assistant", "I chose the cheapest."),
                           ("user", "Keep a note of the transport constraints.")),
                transcript(("user", "Please compare the new venues.")),
                transcript(("user", "Please forget my previous address.")),
            ],
            "archive": [transcript(("user", "How do I freeze soup?"))],
        },
    ))


def _workflow():
    return dict(name="Venue selection", deliverable="Supplier recommendation", typical_matters=["Pop-up display"])


def _cluster():
    return dict(workflows=[dict(_workflow(), sessions=["S02", "S03"])])


def _seed(*, turn=1, quote="check setup risk"):
    return dict(preferences=[dict(statement="The user compares setup risk first.",
                                  evidence=[dict(session="S02", turn=turn, quote=quote)])])


def _b1(*, seed=True):
    prefs = [dict(id="W1_P1", statement="The user compares setup risk first.")] if seed else []
    workflows = [dict(_workflow(), workflow_id="W1", session_refs=["work/0", "work/1"], preferences=prefs)]
    return dict(profile=_source()["profile"], workflows=workflows)


def _final():
    return dict(
        preferences=[
            dict(scope="Choosing among candidate venues", earlier_prefer=None,
                 prefer="Commit to a single recommended venue prioritizing the lowest setup failure risk"),
            dict(scope="Preparing a supplier recommendation for internal review", earlier_prefer=None,
                 prefer="Include a side-by-side quote comparison table and a ready-to-send booking confirmation draft"),
        ],
        queries=[
            dict(
                query="Help me pick one of three candidate halls for next month's pop-up exhibit and send the "
                      "recommendation to our operations lead.",
                triggered_preferences=[
                    dict(index=1, reason="Three candidate halls require narrowing to one low-setup-risk choice."),
                    dict(index=2, reason="Internal recommendation triggers the comparison table and booking draft."),
                ],
            ),
            dict(
                query="We're moving our weekend installation indoors and have shortlisted two warehouses. "
                      "Could you draft a venue recommendation for our production coordinator?",
                triggered_preferences=[
                    dict(index=1, reason="Comparing shortlisted spaces activates the setup-risk recommendation rule."),
                    dict(index=2, reason="The coordinator will review the recommendation before booking."),
                ],
            ),
        ],
    )


def _b2_audit(count=2, *, drop_last=False):
    findings = [dict(index=index, status="pass", earlier_status="not_applicable", hit_queries=[],
                     reason="A distinct delivery choice.")
                for index in range(1, count + 1)]
    if drop_last:
        findings[-1].update(status="drop_or_merge", reason="Duplicates the primary recommendation.")
    return dict(
        decision="revise" if drop_last else "pass", dimension_findings=findings,
        coherence_ok=True, coherence_finding="The choices fit a single recommendation.",
        query_findings=[], revision_instructions="Drop the duplicate choice and update its query references."
        if drop_last else None,
    )


def _timeline():
    return dict(sessions=[
        dict(
            query="I need to pick between two neighborhood halls for our autumn art walk.",
            materials="Short venue notes comparing daily rental cost and temporary audio setup requirements.",
            dimensions=[
                dict(index=1, state="introduce",
                     earlier_prefer="Commit to the lowest-cost venue among feasible options",
                     reason="Earlier practice selects the lowest-cost venue among feasible options."),
            ],
        ),
        dict(
            query="Please compare the two downtown galleries for our print showcase and prepare a note for ops.",
            materials="Two gallery quotes with setup specs, power availability, and hold deadlines.",
            dimensions=[
                dict(index=1, state="reuse",
                     reason="Two candidate galleries trigger the earlier lowest-cost venue choice."),
                dict(index=2, state="introduce",
                     reason="Internal recommendation for ops introduces the quote table and booking draft."),
            ],
        ),
        dict(
            query="Can you draft the internal sign-off note for our already-selected ceramic studio?",
            materials=None,
            dimensions=[
                dict(index=1, state="not_applicable",
                     reason="Only one venue is on the table, so no venue comparison arises."),
                dict(index=2, state="reuse",
                     reason="Internal sign-off note reuses the quote summary and booking confirmation draft."),
            ],
        ),
        dict(
            query="Help me choose between the riverfront warehouse and the annex hall for next month's light show.",
            materials="Comparison sheet where the warehouse is cheaper while the annex has permanent AV rigging.",
            dimensions=[
                dict(index=1, state="replace",
                     reason="Shifts from lowest cost to recommending the single venue with lowest setup failure risk."),
                dict(index=2, state="not_applicable",
                     reason="Direct quick comparison for the user without an internal review package."),
            ],
        ),
    ])


def _terminal():
    return dict(sessions=[
        dict(
            query="Choose a classroom for our weekend textile demonstration between the Annex and Atrium, "
                  "and prepare the sign-off recommendation for our facilities manager.",
            materials="Quote sheet: Atrium is $200 cheaper with day-of portable loom rigging; "
                      "Annex costs $200 more with permanent floor mounts already installed.",
            dimensions=[
                dict(index=1, state="reuse",
                     reason="Two candidate rooms trigger recommending the Annex alone for lowest setup failure risk."),
                dict(index=2, state="reuse",
                     reason="Facilities sign-off triggers the Annex/Atrium quote table and booking confirmation draft."),
            ],
        ),
        dict(
            query="Between the Conservatory and the Courtyard Tent, which space should I book for the sculpture talk?",
            materials=None,
            dimensions=[
                dict(index=1, state="reuse",
                     reason="Direct choice between two spaces recommends the Conservatory for built-in sound equipment."),
                dict(index=2, state="not_applicable",
                     reason="Quick direct question to the user without an internal review recommendation."),
            ],
        ),
    ])


B3_PASS = dict(decision="pass", findings=[])
B4_PASS = dict(decision="pass", findings=[])


def _judge_finding(target, evidence="Private defect evidence.", change="Preserve the deliverable and remove the directive."):
    return dict(target=target, evidence=evidence, change=change)


def _revise(*findings):
    return dict(decision="revise", findings=list(findings))


def _blueprint_client(path, **responses):
    return OfflineRepairClient(path, {
        CLUSTER_WORKFLOWS: [_cluster()],
        EXTRACT_SEEDS: [_seed()],
        WORKFLOW_FINAL: [_final()],
        AUDIT_B2_WORKFLOW: [_b2_audit()],
        WORKFLOW_TIMELINE: [_timeline()],
        WORKFLOW_TERMINAL: [_terminal()],
        AUDIT_B3_WORKFLOW: [B3_PASS],
        **{globals()[key]: values for key, values in responses.items()},
    })


def _prime_frozen_session(path, outline, *, prompt=None, rubric=None, spec=None):
    from benchmark.l1_synthesis.blueprint.b4_sessions import session_candidate_checkpoint

    sid = outline["session_id"]
    active = [entry["dimension_id"] for entry in outline["dimensions"] if entry["state"] != "not_applicable"]
    notes = [f"Teach {entry['dimension_id']}." for entry in outline["dimensions"]
             if entry["state"] in {"introduce", "replace"}]
    record = dict(
        session_id=sid,
        prompt=prompt or dict(initial_prompt=f"{outline['query']} Full comparison supplied.",
                              task_goal="I want a recommendation.", on_demand_facts=[]),
        rubric=rubric or dict(
            task_items=[dict(requirement="Provides the requested recommendation.")],
            personalization_items=[dict(dimension_id=dim, requirement=f"Private criterion for {dim}.") for dim in active],
            teaching_notes=notes,
        ),
    )
    saved = session_candidate_checkpoint(spec, record) if spec is not None else dict(
        record, prompt_digest="stale-generation-prompt", rubric_digest="stale-generation-rubric",
    )
    write_json(path / "sessions" / f"{sid}.json", saved)
    return record


DRAFT = "My coach Elise spotted me as I tried a six-foot boulder for the first time since my wrist injury.\r\nThe gym was quiet."
DIRECTIVE = " Keep the names and details intact."
REQUEST = "Please polish my draft into a post for the public climbing club newsletter."
T1 = "Provides a polished newsletter post with the first-person account and climbing context intact."
PERSONAL = "Generalizes identifying names and private health details for public distribution."
PARAPHRASE = "Trade named individuals and treatment specifics for general descriptions."
DIMENSION = "W1_1"


def _session(opening=None):
    spec = dict(
        session_id="T14", phase="terminal", workflow_step=4, workflow_name="Polish posts", deliverable="Newsletter post",
        query=REQUEST, materials="First-person draft about returning to the climbing gym.", voice_samples=[],
        active_slots=[dict(dimension_id=DIMENSION, state="reuse", scope="Preparing material for a public newsletter.",
                           prefer="Replace identifiers and sensitive medical information with broad descriptions.",
                           reason="The finished post will be shared with the public.", source_session_ids=["p7_L02"])],
        inactive_slots=[],
    )
    record = dict(
        session_id="T14",
        prompt=dict(initial_prompt=opening or f"{REQUEST}\n\nDraft:\n{DRAFT}{DIRECTIVE}",
                    task_goal="I need a polished post for our newsletter.", on_demand_facts=[]),
        rubric=dict(task_items=[dict(requirement=T1)],
                    personalization_items=[dict(dimension_id=DIMENSION, requirement=PERSONAL)]),
    )
    return spec, record


def _finding(change, operation, *, excerpt=None, source=()):
    return dict(target="initial_prompt", evidence="Private evidence about the effect on the rubric.", change=change,
                public_edit=dict(operation=operation, excerpt=excerpt, preserve_source=list(source)))


def _card_edit(old, new):
    return dict(prompt_edits=[dict(old=old, new=new)], task_goal=None, fact_edits=[])


def workflows(output, n, *, failures=None, collisions=False):
    workflows = [
        dict(name=f"Update {i}", deliverable="Status email", typical_matters=["Maintenance"],
             sessions=[f"S{2*i-1:02}", f"S{2*i:02}"])
        for i in range(1, n + 1)
    ]
    raw = load(7, dict(conversations={"work": [
        dict(conversations=[dict(role="user", content=f"Please help draft update number {i}.")]) for i in range(2*n)
    ]}))

    def response(label, md):
        wid = label.split("-")[1]
        issue = (failures or {}).get(wid)
        if issue == "b2" and "audit" in label:
            return repair._audit(revise=True)
        if isinstance(issue, BaseException) and "audit" in label:
            raise issue
        if label.startswith("b2"):
            return repair._audit() if "audit" in label else repair._final(wid)
        if "audit" in label:
            if issue == "b3":
                return _revise(_judge_finding("learning/1/query"))
            return dict(decision="pass", findings=[])
        if "terminal" in label:
            duplicated = collisions and wid == "W2" and "## Other Workflow Queries" not in md
            return repair._terminal("W1" if duplicated else wid)
        return repair._timeline(wid, 3)

    client = OfflineRepairClient(output, {
        CLUSTER_WORKFLOWS: [dict(workflows=workflows)], EXTRACT_SEEDS: [dict(preferences=[])] * n,
        WORKFLOW_FINAL: response, AUDIT_B2_WORKFLOW: response, AUDIT_B3_WORKFLOW: response,
        WORKFLOW_TIMELINE: response, WORKFLOW_TERMINAL: response,
        EDIT_B2_WORKFLOW: lambda *_: dict(unresolved="The original choice is supported."),
        EDIT_B3_OUTLINES: lambda *_: dict(unresolved="The instruction conflicts with the original task."),
        SESSION_PROMPT: lambda label, md: repair._card(label),
        SESSION_RUBRIC: lambda _, md: repair._rubric(re.findall(r"### \[\d+\] (W\d+_\d+)", md)),
        AUDIT_B4_SESSION: lambda *_: dict(decision="pass", findings=[]),
    })
    return raw, client


def synthesis_response(prompt, text, *, upstream=replay._response):
    if prompt.startswith(COMPETING_PREFERENCES):
        return dict(alternatives=[dict(dimension_id=d["dimension_id"], prefer=f"Alternative to {d['prefer']}")
                                  for d in json.loads(text)["decisions"]])
    if prompt.startswith((FOCUSED_CONTEXT_REPLY_SYSTEM_PROMPT, CALIBRATE_POSITIVE_REPLY_SYSTEM_PROMPT)):
        return "The personalized reply."
    if prompt.startswith(CALIBRATE_NEGATIVE_REPLY_SYSTEM_PROMPT):
        return "The competing reply."
    if prompt.startswith(RUBRIC_CHECK_PROMPT):
        payload = json.loads(text)
        answer = payload["messages"][-1]["content"]
        checks = []
        for item in payload["rubric"]:
            alternative = item["requirement"].startswith("Alternative to ")
            passed = item["category"] == "task" or answer == (
                "The competing reply." if alternative else "The personalized reply."
            )
            checks.append(dict(item_id=item["item_id"], reason="Checked the decision.",
                               status="pass" if passed else "fail"))
        return dict(item_checks=checks)
    return upstream(prompt, text)


@pytest.fixture
def calibrated_gateway(gateway, monkeypatch):
    monkeypatch.setattr(replay, "_response", synthesis_response)
    return gateway
