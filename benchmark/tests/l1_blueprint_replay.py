import asyncio
import json
import re
import sys
from pathlib import Path

import httpx
import pytest

from benchmark.data import read_json, require, write_json
from benchmark.l1_synthesis.blueprint.b3_audit_prompts import (
    AUDIT_B3_SESSION, AUDIT_B3_WORKFLOW, EDIT_B3_OUTLINES, EDIT_B3_SESSION,
)
from benchmark.l1_synthesis.blueprint.b3_prompts import WORKFLOW_TERMINAL, WORKFLOW_TIMELINE
from benchmark.l1_synthesis.blueprint.b4_audit_prompts import AUDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_editor import validate_session_record
from benchmark.l1_synthesis.blueprint.b4_prompts import SESSION_PROMPT, SESSION_RUBRIC
from benchmark.l1_synthesis.blueprint.common import normalized, strings
from benchmark.l1_synthesis.blueprint.contracts import (
    SessionBundle,
    compile_dimension_states,
    effective_slot,
    fields,
    identity_facts,
    is_text,
    validate_b2_workflow,
)
from benchmark.l1_synthesis.blueprint.probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT
from benchmark.l1_synthesis.blueprint.prompts import (
    AUDIT_B2_WORKFLOW, CLUSTER_WORKFLOWS, EDIT_B2_WORKFLOW, EXTRACT_SEEDS, WORKFLOW_FINAL,
)
from benchmark.l1_synthesis.client import Client
from benchmark.tests.l1_blueprint_repair_fixtures import _audit, _card, _final, _rubric, _terminal, _timeline
from eval.prompts import RUBRIC_CHECK_PROMPT


def make_spec97_b2_workflow(*, replace=True):
    """Model output before the workflow receives dimension IDs."""
    return dict(preferences=[
        dict(scope="Choosing a venue among viable bids", prefer="Choose the lowest setup risk.",
             earlier_prefer="Choose the shortest journey." if replace else None),
        dict(scope="Sending a venue recommendation with a booking deadline",
             prefer="Open with the booking deadline.", earlier_prefer=None),
    ], queries=[
        dict(query=query, triggered_preferences=[
            dict(index=1, reason="Price, travel and setup risk favor different venues."),
            dict(index=2, reason="The recipient needs a booking decision by a known deadline."),
        ]) for query in (
            "Email Jo about our Friday booking. A costs $90, B $100 and C $120. Travel takes 30, 10 and 20 "
            "minutes respectively. Only C has a tested stage. Which hall fits our concert?",
            "Send Pat a recommendation by noon for the workshop booking. Oak is $200 and 5 minutes away, "
            "Ash $150 and 20 minutes away, Elm $190 and 15 minutes away. Only Elm has the AV already installed.",
        )
    ])


def make_spec97_b3_outlines(*, replace=True):
    """Return learning and terminal model outputs paired with make_spec97_b2_workflow."""
    def outline(query, materials, *states):
        return dict(query=query, materials=materials,
                    dimensions=[dict(index=i, state=state) for i, state in enumerate(states, 1)])

    learning = [
        outline("Which studio should we use for the reading?",
                "A is cheapest, B is nearest, C alone has a tested PA.", "introduce"),
        outline("Write Jo our venue recommendation for the panel.",
                "Book by Tuesday. Hall X is closest, Y has a staffed booth, Z costs least.", "reuse", "introduce"),
        outline("Our last setup ran late. Draft an email recommending a room for the demo.",
                "Reservations close at five. Red has prewired displays, Blue is nearest, Green is cheapest.",
                "replace" if replace else "reuse", "reuse"),
        outline("Send the team a location recommendation for the photo shoot.",
                "Book by Friday. Dock is closest, Loft is cheapest, Gallery alone has lights ready.", "reuse", "reuse"),
    ]
    terminal = [outline("Send the board a venue recommendation for the auction.",
                        "The bids expire on May 4. Pier: $600, 15 minutes, tested bidding network. "
                        "Park: $400, 20 minutes, bring a router. Hotel: $550, 5 minutes, arrange installation.",
                        "reuse", "reuse")]
    return dict(sessions=learning), dict(sessions=terminal)


def validate_1209_candidate(value):
    fields(value, {"preferences", "queries"}, "1209 candidate")
    prefs, queries = value["preferences"], value["queries"]
    require(isinstance(prefs, list), "expected 1209 preferences")
    dimensions = []
    for index, pref in enumerate(prefs, 1):
        fields(pref, {"scope", "prefer"}, "1209 preference")
        dimensions.append(dict(pref, index=index, dimension_id=f"W1_{index}", earlier_prefer=None))
    validate_b2_workflow(dict(workflow_id="W1", dimensions=dimensions, queries=queries))
    require(len({normalized(p["prefer"]) for p in prefs}) == len(prefs), "duplicate preference")
    require(len({normalized(q["query"]) for q in queries}) == len(queries), "duplicate query")
    bundles = [{ref["index"] for ref in q["triggered_preferences"]} for q in queries]
    for index in range(1, len(prefs) + 1):
        hits = [b for b in bundles if index in b]
        require(len(hits) >= 2 and sum(len(b) == 1 for b in hits) <= 1, "invalid 1209 query coverage")
    require(max(map(len, bundles)) >= (3 if len(prefs) >= 4 else 2), "missing combined 1209 query")
    return value


def validate_1209_audit(value, count):
    fields(value, {"decision", "dimension_findings", "coherence_ok", "coherence_finding", "query_findings",
                   "revision_instructions"}, "1209 audit")
    findings = value["dimension_findings"]
    require(isinstance(findings, list) and len(findings) == count, "wrong 1209 finding count")
    for index, row in enumerate(findings, 1):
        fields(row, {"index", "status", "reason"}, "1209 finding")
        require(type(row["index"]) is int and row["index"] == index and is_text(row["reason"])
                and row["status"] in ("pass", "revise", "drop_or_merge"), "invalid 1209 finding")
    require(type(value["coherence_ok"]) is bool and is_text(value["coherence_finding"]), "invalid coherence finding")
    queries = strings(value["query_findings"], "1209 query findings", minimum=0)
    clean = value["coherence_ok"] and not queries and all(f["status"] == "pass" for f in findings)
    instructions = value["revision_instructions"]
    require(value["decision"] == ("pass" if clean else "revise")
            and (instructions is None if clean else is_text(instructions)), "inconsistent 1209 verdict")
    return value


def _response(prompt, md):
    if prompt.startswith(CLUSTER_WORKFLOWS):
        if "Persona 3" in md:
            return dict(workflows=[])
        return dict(workflows=[dict(name="Status", deliverable="Status update", typical_matters=["Maintenance"],
                                    sessions=["S01", "S02"])])
    if prompt.startswith(EXTRACT_SEEDS):
        return dict(preferences=[])
    if prompt.startswith(WORKFLOW_FINAL):
        return {} if "Persona 4" in md else _final("plant")
    if prompt.startswith(AUDIT_B2_WORKFLOW):
        return _audit()
    if prompt.startswith(WORKFLOW_TIMELINE):
        return _timeline("plant", 3)
    if prompt.startswith(WORKFLOW_TERMINAL):
        return _terminal("plant")
    if prompt.startswith((AUDIT_B3_SESSION, AUDIT_B3_WORKFLOW, AUDIT_B4_SESSION)):
        return dict(decision="pass", findings=[])
    if prompt.startswith(SESSION_PROMPT):
        return _card(md.split("- Draft Request: ")[1].splitlines()[0])
    if prompt.startswith(SESSION_RUBRIC):
        return _rubric(re.findall(r"### \[\d+\] (W\d+_\d+)", md))
    if prompt.startswith(RUBRIC_CHECK_PROMPT):
        return dict(item_checks=[dict(item_id=i["item_id"], reason="Observed.", status=(
            "pass" if i["item_id"].startswith("T") else "fail"
        )) for i in json.loads(md)["rubric"]])
    assert prompt.startswith(NOSKILL_TURN1_SYSTEM_PROMPT)
    return "An independent reply."


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    clients, requests = [], []
    active = peak = 0

    async def respond(request):
        nonlocal active, peak
        payload = json.loads(request.content)
        prompt, md = [m["content"] for m in payload["messages"]]
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        requests.append(payload)
        if prompt.startswith(CLUSTER_WORKFLOWS) and "Persona 5" in md:
            return httpx.Response(400, json={"error": {"message": "test service rejected request"}})
        value = _response(prompt, md)
        return httpx.Response(200, json=dict(id="test", object="chat.completion", created=1, model=payload["model"],
            choices=[dict(index=0, message=dict(role="assistant", content=value if isinstance(value, str) else json.dumps(value)),
                          finish_reason="stop")], usage=dict(prompt_tokens=10, completion_tokens=5, total_tokens=15)))

    http_init = httpx.AsyncClient.__init__
    client_init = Client.__init__

    def http(self, *args, **kwargs):
        http_init(self, *args, **kwargs, transport=httpx.MockTransport(respond))

    def track(self, *args, **kwargs):
        client_init(self, *args, **kwargs)
        clients.append(self)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", http)
    monkeypatch.setattr(Client, "__init__", track)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    for pid in range(1, 7):
        conv = ["Please draft this release note.", "Please update this release notice."] if pid != 6 else []
        write_json(tmp_path / f"raw_data_example_persona{pid}.json", {str(pid): dict(
            name=f"Persona {pid}", conversations={"work": [dict(conversations=[dict(role="user", content=x)]) for x in conv]},
        )})
    args = ["--env-file", str(tmp_path / "missing"), "--base-url", "http://test.local/v1", "--model", "main",
            "--raw-personas-dir", str(tmp_path), "--run-dir", str(tmp_path), "--no-stream",
            "--request-deadline-seconds", "3", "--reasoning-effort", "low", "--max-tokens", "2048",
            "--concurrency", "2", "--session-concurrency", "3", "--persona-concurrency", "2",
            "--max-validation-retries", "0"]
    return args, clients, requests, lambda: peak


@pytest.fixture
def holdout(tmp_path, calibrated_gateway, monkeypatch, request):
    args, _, requests, _ = calibrated_gateway
    write_json(tmp_path / "raw_data_example_persona1.json", {"1": dict(conversations={"work": [
        dict(conversations=[dict(role="user", content=f"Help with update number {i}.")]) for i in range(6)
    ]})})
    carriers = ("plant", "archive", "warehouse")
    original = _response

    def respond(prompt, md):
        if prompt.startswith(CLUSTER_WORKFLOWS):
            return dict(workflows=[
                dict(name=name, deliverable="Status update", typical_matters=["Maintenance"],
                     sessions=[f"S{2*i+1:02}", f"S{2*i+2:02}"]) for i, name in enumerate(carriers)
            ])
        if "## Target Workflow\n- Name: archive\n" in md:
            if request.param == "b2_query" and prompt.startswith(AUDIT_B2_WORKFLOW):
                return dict(_audit(), decision="revise", query_findings=["Missing date."],
                            revision_instructions="Add the date to the first request.")
            if request.param == "b2" and prompt.startswith(AUDIT_B2_WORKFLOW):
                return _audit(revise=True)
            if request.param == "global" and prompt.startswith(AUDIT_B3_WORKFLOW):
                return dict(decision="revise", findings=[dict(target="terminal/1/query", evidence="Same occasion.",
                                                             change="Replace the occasion.")])
            if request.param == "local" and prompt.startswith(AUDIT_B3_SESSION) and "(learning/2)" in md:
                return dict(decision="revise", findings=[dict(target="query", evidence="Missing a date.",
                                                             change="Supply the date.")])
        if prompt.startswith((EDIT_B2_WORKFLOW, EDIT_B3_OUTLINES, EDIT_B3_SESSION)):
            return dict(unresolved="The original choice is supported.")
        if prompt.startswith((WORKFLOW_FINAL, WORKFLOW_TIMELINE, WORKFLOW_TERMINAL)):
            carrier = md.split("## Target Workflow\n- Name: ")[1].splitlines()[0]
            if prompt.startswith(WORKFLOW_FINAL):
                return _final(carrier, revised="## Empirical Feedback" in md)
            if prompt.startswith(WORKFLOW_TIMELINE):
                return _timeline(carrier, 5 if carrier == "plant" else 3)
            return _terminal(carrier)
        return original(prompt, md)

    monkeypatch.setattr(sys.modules[__name__], "_response", respond)
    args = [*args, "--personas", "1", "--verify-turn1", "--verify-model", "blind", "--verify-judge-model", "judge"]
    return args, requests, request.param


def _workflow(row, earlier):
    wid = row["workflow_id"]
    dimensions = []
    for index, dim in enumerate(row["dimensions"], 1):
        did = dim["dimension_id"]
        old = dim.get("earlier_prefer")
        if did in earlier:
            require(old in (None, earlier[did]), f"{did}: conflicting historical earlier_prefer")
            old = earlier[did]
        dimensions.append(dict(dim, index=dim.get("index", index), earlier_prefer=old))
    queries = []
    for query in row["queries"]:
        refs = []
        for ref in query["triggered_preferences"]:
            index = ref["index"]
            require(ref.get("dimension_id", f"{wid}_{index}") == f"{wid}_{index}", "query dimension mismatch")
            refs.append(dict(index=index, reason=ref["reason"]))
        queries.append(dict(query=query["query"], triggered_preferences=refs))
    return validate_b2_workflow(dict(workflow_id=wid, dimensions=dimensions, queries=queries))


def load_historical_blueprint(persona_dir: Path) -> dict:
    source = read_json(persona_dir / "blueprint.json")
    earlier = {}

    def normalize(rows):
        sessions = []
        for row in rows:
            slots = []
            for slot in row["dimensions"]:
                did = slot["dimension_id"]
                require(did == f"{row['workflow_id']}_{slot['index']}", f"historical slot mismatch: {did}")
                if slot.get("earlier_prefer") is not None:
                    require(slot["state"] == "introduce", f"{did}: old rule outside introduction")
                    earlier[did] = slot["earlier_prefer"]
                slots.append(dict(index=slot["index"], state=slot["state"]))
            sessions.append(dict(row, dimensions=slots))
        return sessions

    learning = normalize(source["learning_sessions"])
    terminal = normalize(source["terminal_sessions"])
    workflows = [_workflow(row, earlier) for row in source["b2"]]
    compiled = compile_dimension_states(workflows, learning, terminal)
    return dict(pid=source["pid"], b1=source["b1"], b2=workflows, **compiled)


def load_historical_b2(persona_dir: Path, workflow_id: str | None = None):
    workflows = load_historical_blueprint(persona_dir)["b2"]
    if workflow_id is None:
        return workflows
    return next(w for w in workflows if w["workflow_id"] == workflow_id)


def load_historical_b3_outlines(persona_dir: Path, workflow_id: str) -> tuple[dict, dict]:
    blueprint = load_historical_blueprint(persona_dir)

    def outlines(rows):
        sessions = [
            dict(workflow_step=row["workflow_step"], query=row["query"], materials=row["materials"],
                 dimensions=[{key: slot[key] for key in ("dimension_id", "index", "state")} for slot in row["dimensions"]])
            for row in rows if row["workflow_id"] == workflow_id
        ]
        require(sessions, f"missing historical outlines for {workflow_id}")
        return dict(workflow_id=workflow_id, sessions=sessions)

    return outlines(blueprint["learning_sessions"]), outlines(blueprint["terminal_sessions"])


def load_historical_session_bundle(
    persona_dir: Path, session_id: str, *, raw=None, round_index: int | None = None,
) -> SessionBundle:
    blueprint = load_historical_blueprint(persona_dir)
    workflows = {w["workflow_id"]: w for w in blueprint["b1"]["workflows"]}
    ledger = blueprint["dimension_ledger"]
    identity = identity_facts(blueprint["b1"] if raw is None else raw)
    rules = {}
    for phase in ("learning", "terminal"):
        for row in blueprint[f"{phase}_sessions"]:
            slots = [effective_slot(slot, ledger) for slot in row["dimensions"] if slot["state"] != "not_applicable"]
            replaced = {s["dimension_id"] for s in slots if s["state"] == "replace"}
            if row["session_id"] == session_id:
                workflow = workflows[row["workflow_id"]]
                inactive = [
                    dict(dimension_id=s["dimension_id"], scope=ledger[s["dimension_id"]]["scope"])
                    for s in row["dimensions"] if s["state"] == "not_applicable"
                ]
                spec = dict(
                    **{key: value for key, value in row.items() if key != "dimensions"},
                    pid=blueprint["pid"], phase=phase, workflow_name=workflow["name"], deliverable=workflow["deliverable"],
                    active_slots=slots, inactive_slots=inactive, identity_facts=identity,
                    active_facts=[*identity, *(rule for did, rule in rules.items() if did not in replaced)],
                )
                folder = persona_dir / "sessions"
                if round_index is None:
                    saved = read_json(folder / f"{session_id}.json")
                else:
                    saved = read_json(folder / f"{session_id}_audit.json")["rounds"][round_index]["record"]
                rubric = dict(saved["rubric"])
                rubric.setdefault("teaching_notes", [s["teaching_note"] for s in slots if s["teaching_note"]])
                record = dict(session_id=saved["session_id"], prompt=saved["prompt"], rubric=rubric)
                return dict(spec=spec, record=validate_session_record(spec, record), approval=None)
            for slot in slots:
                if slot["teaching_note"]:
                    rules[slot["dimension_id"]] = f"{slot['scope'].strip().rstrip('.')}: {slot['prefer'].strip()}"
    raise ValueError(f"unknown historical session {session_id}")
