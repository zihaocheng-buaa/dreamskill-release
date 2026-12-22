import asyncio
from collections import Counter

import pytest

from benchmark.data import read_json
from benchmark.l1_synthesis.blueprint import (
    build_terminal_markdown_input, build_timeline_markdown_input, compile_learning_timeline,
    compile_terminal_blueprints, validate_workflow_terminal, validate_workflow_timeline,
)
from benchmark.l1_synthesis.blueprint.b3_audit_history import edits_used
from benchmark.l1_synthesis.blueprint.b3_audit_prompts import (
    AUDIT_B3_SESSION, AUDIT_B3_WORKFLOW, EDIT_B3_SESSION,
)
from benchmark.l1_synthesis.blueprint.b3_inputs import enrich_outlines
from benchmark.l1_synthesis.blueprint.b3_prompts import WORKFLOW_TERMINAL, WORKFLOW_TIMELINE
from benchmark.l1_synthesis.blueprint.contracts import (
    QualityFailure, UnverifiedAudit, compile_dimension_states, effective_slot,
)
from benchmark.tests.l1_blueprint_b3_fixtures import audit_client, frozen_b2, plan_edit, review, session_edit
from benchmark.tests.l1_blueprint_fixtures import _b1, B3_PASS, _judge_finding, _revise
from benchmark.tests.l1_blueprint_repair_fixtures import OfflineRepairClient
from benchmark.tests.l1_blueprint_replay import make_spec97_b3_outlines


def timeline(*states):
    names = {"I": "introduce", "R": "reuse", "X": "replace", "-": "not_applicable"}
    return dict(sessions=[dict(query=f"Request {step}", materials=None, dimensions=[
        dict(index=i, state=names[code]) for i, code in enumerate(codes, 1) if code != "."
    ]) for step, codes in enumerate(states, 1)])


@pytest.mark.parametrize("states", [
    ("II", "RR", "R-I", "-RR"),
    ("I", "R", "R", "RI", "RRI", "--R"),
    (".I", "IR", "-RI", "R-R"),
])
def test_natural_progressions_allow_early_and_repeated_reuse(states):
    value = timeline(*states)
    assert validate_workflow_timeline(value, 3) == value


@pytest.mark.parametrize("states, earlier, error", [
    (("II", "RR"), [None, None], "at least two"),
    (("III", "RRRI", "RRRR"), [None] * 4, "at most two"),
    (("I", "-I", "R-", "-R"), [None, None], "combine multiple"),
    (("I", "RI"), [None, None], "missing learning reuse"),
    (("I", "RI", "XR"), [None, None], "cannot replace stable"),
    (("I", "RI", "RR"), ["old", None], "missing required replace"),
    (("I", "XI", "RR"), ["old", None], "reused before replace"),
    (("I", "RI", "XR", "-R"), ["old", None], "missing learning reuse"),
    (("I", "RI", "XR", "RR", "X-"), ["old", None], "already replaced"),
    (("I", "II", "RR"), [None, None], "already introduced"),
    (("I", "RI", "R"), [None, None], "missing already-introduced"),
])
def test_no_terminal_can_replace_required_learning_steps(states, earlier, error):
    with pytest.raises(ValueError, match=error):
        validate_workflow_timeline(timeline(*states), len(earlier), earlier_prefers=earlier)


@pytest.mark.parametrize("field", ["reason", "earlier_prefer", "dimension_id"])
def test_model_slots_are_minimal_even_for_null_values(field):
    learning, terminal = make_spec97_b3_outlines()
    for raw in (learning, terminal):
        raw["sessions"][0]["dimensions"][0][field] = None
    with pytest.raises(ValueError, match="expected fields index, state"):
        validate_workflow_timeline(learning, 2, ["old", None])
    with pytest.raises(ValueError, match="expected fields index, state"):
        validate_workflow_terminal(terminal, 2, set())


def test_compile_uses_shared_sources_and_effective_rules():
    b1, b2 = _b1(), frozen_b2()
    learning, terminal = [enrich_outlines(raw, "W1") for raw in make_spec97_b3_outlines()]
    compiled = compile_learning_timeline(7, b1, [b2], [learning])
    tests = compile_terminal_blueprints(7, b1, [b2], compiled, [terminal])
    ledger = compiled["dimension_ledger"]
    rows = [*compiled["learning_sessions"], *tests]
    slots = [row["dimensions"][0] for row in rows]
    dim = b2["dimensions"][0]
    assert [effective_slot(s, ledger)["prefer"] for s in slots] == [dim["earlier_prefer"]] * 2 + [dim["prefer"]] * 3
    assert [s["source_session_ids"] for s in slots] == [["p7_L01"]] * 2 + [["p7_L01", "p7_L03"]] * 3
    assert all(slot.keys() == {"index", "state", "dimension_id", "source_session_ids"}
               for row in rows for slot in row["dimensions"])
    source = [dict(row, dimensions=[dict(index=d["index"], state=d["state"]) for d in row["dimensions"]])
              for row in rows]
    assert compile_dimension_states([b2], source[:-1], source[-1:]) == dict(compiled, terminal_sessions=tests)


def test_pure_reuse_materials_visible_to_author_and_global_review_only_outside_own_session(tmp_path):
    b1, b2 = _b1(), frozen_b2()
    wf = b1["workflows"][0]
    learning, terminal = make_spec97_b3_outlines()
    learning["sessions"][0]["materials"] = None
    long = "Room quotes: " + 'Hall "A" €123,\n' * 45 + "unique source tail."
    learning["sessions"][-1]["materials"] = long
    prior = enrich_outlines(learning, "W1")
    author = build_terminal_markdown_input(b1, wf, b2, prior)
    assert author.startswith("## Prior Learning Sessions\n")
    assert long in author and "- Materials: None" not in author
    for md in (author, build_timeline_markdown_input(b1, wf, b2)):
        assert f"- Earlier Prefer: {b2['dimensions'][0]['earlier_prefer']}" in md
    client = audit_client(tmp_path, outlines=(learning, terminal))
    review(client)
    terminal_judge, = [md for label, prompt, md in client.calls if prompt == AUDIT_B3_SESSION and "-terminal-" in label]
    global_input, = [md for _, prompt, md in client.calls if prompt == AUDIT_B3_WORKFLOW]
    assert "unique source tail." in global_input and "unique source tail." not in terminal_judge
    assert [label for label, prompt, md in client.calls if prompt == AUDIT_B3_SESSION and "unique source tail." in md] == [
        "b3-W1-learning-4-audit-1-1",
    ]


def test_no_extra_review_and_completed_resume_uses_no_requests(tmp_path):
    client = audit_client(tmp_path)
    b2, learning, terminal = review(client)
    prompts = [prompt for _, prompt, _ in client.calls]
    assert prompts == [WORKFLOW_TIMELINE, WORKFLOW_TERMINAL, AUDIT_B3_WORKFLOW, *[AUDIT_B3_SESSION] * 5]
    again = OfflineRepairClient(tmp_path)
    assert review(again) == (b2, learning, terminal)
    assert not again.calls
    approvals = read_json(tmp_path / "b3_W1_audit.json")["session_reviews"]
    assert len(approvals) == 5 and all(history[-1]["audit"] == B3_PASS for history in approvals.values())


@pytest.mark.parametrize("verdict", ["pass", "revise"])
def test_global_third_edit_rechecked_after_crash_before_any_sessions(tmp_path, verdict):
    finding = _revise(_judge_finding("learning/1/query"))
    objection = dict(unresolved="The directive would reveal the rule.")
    client = audit_client(tmp_path, plans=[finding] * 3 + [dict()], global_edits=[objection] * 3)
    with pytest.raises(UnverifiedAudit):
        review(client)
    assert all(p != AUDIT_B3_SESSION for _, p, _ in client.calls)
    path = tmp_path / "b3_W1_audit.json"
    rounds = read_json(path)["rounds"]
    assert edits_used(rounds) == 2 and "audit" not in rounds[-1] and rounds[-1]["unresolved"] == objection["unresolved"]
    resumed = audit_client(tmp_path, plans=[B3_PASS if verdict == "pass" else finding])
    if verdict == "pass":
        review(resumed)
    else:
        with pytest.raises(QualityFailure, match="after 3 edits"):
            review(resumed)
    assert edits_used(read_json(path)["rounds"]) == 3
    assert [p for _, p, _ in resumed.calls] == [AUDIT_B3_WORKFLOW] + [AUDIT_B3_SESSION] * (5 if verdict == "pass" else 0)
    assert objection["unresolved"] in resumed.calls[0][2]


def test_parallel_repairs_merge_once_after_every_session_passes(tmp_path):
    learning, terminal = make_spec97_b3_outlines()
    first, second, _, fourth = learning["sessions"]
    edits = {i: session_edit(row, query=f"Updated brief {i}") for i, row in [(1, first), (2, second), (4, fourth)]}

    def judge(label, md):
        if "-learning-" in label and int(label.split("-")[3]) in edits and "-audit-1-" in label:
            return _revise(_judge_finding("query"))
        return B3_PASS

    client = audit_client(tmp_path, plans=[B3_PASS, B3_PASS], sessions=judge,
                          local_edits=lambda label, _: edits[int(label.split("-")[3])])
    _, revised, _ = review(client)
    assert revised["sessions"][3]["query"] == "Updated brief 4"
    globals_ = [md for _, prompt, md in client.calls if prompt == AUDIT_B3_WORKFLOW]
    assert len(globals_) == 2 and "unified_diff" in globals_[-1]
    for step in edits:
        assert f"Updated brief {step}" in globals_[-1]
    calls = Counter(label.split("-audit")[0] for label, p, _ in client.calls if p == AUDIT_B3_SESSION)
    assert calls == Counter({"b3-W1-learning-1": 2, "b3-W1-learning-2": 2, "b3-W1-learning-3": 1,
                             "b3-W1-learning-4": 2, "b3-W1-terminal-1": 1})
    assert client.calls[-1][1] == AUDIT_B3_WORKFLOW


def test_session_cap_survives_merged_recheck_and_interrupted_third_verdict(tmp_path):
    learning, terminal = make_spec97_b3_outlines()
    first = learning["sessions"][0]
    fixed = session_edit(first, query="First correction")
    changed = plan_edit(learning, terminal, "learning", 1, query="Global correction")
    local = _revise(_judge_finding("query"))
    workflow = _revise(_judge_finding("learning/1/query"))
    attempts = iter([local, B3_PASS, local, local, {}])
    client = audit_client(
        tmp_path, plans=[B3_PASS, workflow, B3_PASS], global_edits=[changed],
        sessions=lambda label, _: next(attempts) if "-learning-1-" in label else B3_PASS,
        local_edits=[fixed, session_edit(first, query="Second correction"), session_edit(first, query="Third correction")],
    )
    with pytest.raises(UnverifiedAudit):
        review(client)
    path = tmp_path / "b3_W1_audit.json"
    history = read_json(path)["session_reviews"]["learning/1"]
    assert edits_used(history) == 2 and history[-1]["candidate"]["query"] == "Third correction"
    resumed = audit_client(tmp_path, plans=[], sessions=lambda *_: local)
    with pytest.raises(QualityFailure, match="after 3 edits"):
        review(resumed)
    assert [p for _, p, _ in resumed.calls] == [AUDIT_B3_SESSION]
    assert "Third correction" in resumed.calls[0][2] and "unified_diff" in resumed.calls[0][2]
    saved = read_json(path)
    assert edits_used(saved["rounds"]) == 1 and edits_used(saved["session_reviews"]["learning/1"]) == 3


def test_updated_draft_rechecks_global_plan_and_changed_session(tmp_path):
    _, learning, terminal = review(audit_client(tmp_path))
    learning["sessions"][3]["query"] = "Which venue for our open house?"
    retry = audit_client(tmp_path)
    review(retry, outlines=(learning, terminal))
    assert [label.split("-audit")[0] for label, _, _ in retry.calls] == [
        "b3-W1", "b3-W1-learning-4",
    ]
    assert "unified_diff" in retry.calls[0][2]


def test_cross_workflow_queries_are_unique_even_after_normalization():
    b1 = _b1()
    b1["workflows"].append(dict(b1["workflows"][0], workflow_id="W2"))
    b2 = [frozen_b2("W1"), frozen_b2("W2")]
    examples = make_spec97_b3_outlines()
    learning = [enrich_outlines(examples[0], wid) for wid in ("W1", "W2")]
    learning[1]["sessions"][0]["query"] = "  WHICH STUDIO should we use for the reading? "
    with pytest.raises(ValueError, match="duplicate learning query"):
        compile_learning_timeline(7, b1, b2, learning)
    for row in learning[1]["sessions"]:
        row["query"] += " Additional project."
    compiled = compile_learning_timeline(7, b1, b2, learning)
    tests = [enrich_outlines(examples[1], wid) for wid in ("W1", "W2")]
    with pytest.raises(QualityFailure, match="repeats a learning session or another terminal"):
        compile_terminal_blueprints(7, b1, b2, compiled, tests)


def test_session_audits_can_all_start_before_the_first_verdict(tmp_path):
    arrived = set()
    ready = asyncio.Event()

    class SynchronizedClient(OfflineRepairClient):
        async def ask_messages(self, label, messages, **options):
            if messages[0]["content"].startswith(AUDIT_B3_SESSION):
                arrived.add(label)
                if len(arrived) == 5:
                    ready.set()
                await asyncio.wait_for(ready.wait(), timeout=2)
            return await super().ask_messages(label, messages, **options)

    learning, terminal = make_spec97_b3_outlines()
    client = SynchronizedClient(tmp_path, {
        WORKFLOW_TIMELINE: [learning], WORKFLOW_TERMINAL: [terminal], AUDIT_B3_WORKFLOW: [B3_PASS],
    })
    review(client, session_concurrency=5)
    assert len(arrived) == 5


def test_explicit_draft_resume_does_not_undo_approved_repairs(tmp_path):
    learning, terminal = make_spec97_b3_outlines()
    original = tuple(enrich_outlines(phase, "W1") for phase in (learning, terminal))
    update = plan_edit(learning, terminal, "learning", 1, query="Suggest a location for the reading.")
    client = audit_client(tmp_path, plans=[_revise(_judge_finding("learning/1/query")), B3_PASS],
                          global_edits=[update])
    first = review(client, outlines=original)
    assert first[1]["sessions"][0]["query"] == update["learning"]["sessions"][0]["query"]
    assert review(OfflineRepairClient(tmp_path), outlines=original) == first


@pytest.mark.parametrize("variant", ["reorder", "rewrite", "reverse_dimensions"])
def test_terminal_reorder_cannot_buy_a_fourth_local_edit(tmp_path, variant):
    learning, terminal = make_spec97_b3_outlines()
    first = terminal["sessions"][0]
    second = dict(first, query="Choose the location for a donor reception.")
    terminal["sessions"].append(second)
    edits = [session_edit(first, query=f"Auction venue shortlist {i}") for i in range(1, 4)]
    swap = plan_edit(learning, terminal, "terminal", 1, query=edits[-1]["query"])
    swap["terminal"]["sessions"].reverse()
    if variant == "reverse_dimensions":
        for row in swap["terminal"]["sessions"]:
            row["dimensions"] = row["dimensions"][::-1]
    if variant == "rewrite":
        swap["origin_steps"] = {"terminal": [2, 1]}
        for row in swap["terminal"]["sessions"]:
            row["query"] += " Book by noon."
    finding = _revise(_judge_finding("query"))
    decisions = iter([finding, finding, finding, B3_PASS, finding])

    def judge(label, md):
        if "-terminal-" in label and second["query"] not in md:
            return next(decisions)
        return B3_PASS

    client = audit_client(
        tmp_path, outlines=(learning, terminal), sessions=judge, local_edits=edits,
        plans=[B3_PASS, _revise(_judge_finding("terminal/sessions")), B3_PASS], global_edits=[swap],
    )
    if variant == "rewrite":
        with pytest.raises(QualityFailure, match="terminal-2: still requires revision after 3 edits"):
            review(client)
    else:
        result = review(client)
        assert sum(prompt == AUDIT_B3_SESSION for _, prompt, _ in client.calls) == 9
    assert sum(prompt == EDIT_B3_SESSION for _, prompt, _ in client.calls) == 3
    saved = read_json(tmp_path / "b3_W1_audit.json")
    ids = saved["rounds"][-1]["session_ids"]
    moved = saved["rounds"][-1]["candidate"]["terminal"]["sessions"][1]
    assert moved["dimensions"] == first["dimensions"]
    assert ids["terminal/2"] == saved["rounds"][0]["session_ids"]["terminal/1"]
    assert edits_used(saved["session_reviews"][ids["terminal/2"]]) == 3
    assert edits_used(saved["session_reviews"][ids["terminal/1"]]) == 0
    resumed = OfflineRepairClient(tmp_path)
    if variant == "rewrite":
        with pytest.raises(QualityFailure, match="after 3 edits"):
            review(resumed)
    else:
        assert review(resumed) == result
    assert not resumed.calls


@pytest.mark.parametrize("reorder", [False, True])
def test_global_review_checks_continuity_without_exposing_prior_requests_to_sessions(tmp_path, reorder):
    learning, terminal = make_spec97_b3_outlines()
    fourth = learning["sessions"][3]
    fifth = dict(fourth, query="Send a reminder for our Friday photo shoot.")
    sixth = dict(fourth, query="Recommend a venue for the unrelated holiday party.")
    learning["sessions"].extend([fifth, sixth])
    change = session_edit(fourth, materials="Booking now closes on Thursday.")
    plans = [B3_PASS, B3_PASS]
    edits = []
    source = 5 if reorder else 4
    if reorder:
        plans.insert(1, _revise(_judge_finding("learning/sessions")))
        swap = plan_edit(learning, terminal, "learning", 4, materials=change["materials"])
        swap["learning"]["sessions"].insert(3, swap["learning"]["sessions"].pop())
        edits.append(swap)

    def judge(label, md):
        if "-learning-4-audit-1-" in label:
            return _revise(_judge_finding("materials"))
        if "-learning-5-audit-1-" in label:
            assert fourth["query"] not in md and "source_steps" not in md
        return B3_PASS

    client = audit_client(tmp_path, outlines=(learning, terminal), sessions=judge, plans=plans,
                          global_edits=edits, local_edits=[change])
    _, new_learning, _ = review(client)
    assert new_learning["sessions"][source - 1]["materials"] == change["materials"]
    last = [md for _, prompt, md in client.calls if prompt == AUDIT_B3_WORKFLOW][-1]
    assert fourth["query"] in last and fifth["query"] in last and change["materials"] in last
    assert sum(prompt == AUDIT_B3_SESSION for _, prompt, _ in client.calls) == 8
    assert not any("-learning-5-audit-2-" in label for label, _, _ in client.calls)


def test_field_edit_keeps_existing_order_for_equivalent_dimension_states(tmp_path):
    learning, terminal = make_spec97_b3_outlines()
    proposed = plan_edit(learning, terminal, "learning", 2, query="Where should we host our talk?")
    proposed["learning"]["sessions"][1]["dimensions"].reverse()
    client = audit_client(tmp_path, plans=[_revise(_judge_finding("learning/2/query")), B3_PASS],
                          global_edits=[proposed])
    review(client)
    last = read_json(tmp_path / "b3_W1_audit.json")["rounds"][-1]
    row = last["candidate"]["learning"]["sessions"][1]
    assert row["query"] == "Where should we host our talk?"
    assert row["dimensions"] == learning["sessions"][1]["dimensions"]


@pytest.mark.parametrize("move", [
    "swap", "shift", "cycle", "queries_only", "query_cycle", "dimension_cycle", "mixed_shift",
    "cross_phase", "cross_phase_authorized",
])
def test_field_permissions_cannot_move_exhausted_terminal(tmp_path, move):
    learning, terminal = make_spec97_b3_outlines()
    first = terminal["sessions"][0]
    first["materials"] = None
    distinct = move in {"queries_only", "query_cycle", "mixed_shift"}
    second = dict(first, query="Choose a reception venue.", materials="Room quotes" if distinct else None)
    terminal["sessions"].append(second)
    if move.endswith("cycle"):
        terminal["sessions"].append(dict(first, query="Pick a supper venue.", materials="Menu" if distinct else None))
    edits = [session_edit(first, query=f"Auction venue shortlist {i}") for i in range(1, 4)]
    changed = plan_edit(learning, terminal, "terminal", 1, query=edits[-1]["query"])
    rows = changed["terminal"]["sessions"]
    if move.startswith("cross_phase"):
        earlier = changed["learning"]["sessions"]
        earlier[3], rows[0] = rows[0], earlier[3]
        fields = ["learning/4/query", "learning/4/materials", "terminal/1/query", "terminal/1/materials"]
        if move == "cross_phase_authorized":
            fields.append("terminal/sessions")
            earlier[3]["query"] = earlier[3]["query"].upper()
        error = "across phases"
    else:
        queries = [row["query"] for row in rows]
        fields = []
        for i, row in enumerate(rows):
            row["query"] = queries[i - 1]
            fields.append(f"terminal/{i + 1}/query")
            if move == "dimension_cycle":
                row["dimensions"] = row["dimensions"][::-1]
                fields.append(f"terminal/{i + 1}/dimensions")
        if move.endswith("shift"):
            rows[0]["query"] = "Where should we hold the open day?"
        error = "terminal/sessions"
    targets = [_judge_finding(target) for target in fields]
    finding = _revise(_judge_finding("query"))
    answers = iter([finding, finding, finding, B3_PASS])
    client = audit_client(tmp_path, outlines=(learning, terminal), plans=[B3_PASS, _revise(*targets), B3_PASS],
                          sessions=lambda label, _: next(answers, B3_PASS) if "-terminal-1-" in label else B3_PASS,
                          local_edits=edits, global_edits=[changed])
    with pytest.raises(UnverifiedAudit, match=error):
        review(client)
    saved = read_json(tmp_path / "b3_W1_audit.json")
    assert edits_used(saved["session_reviews"]["terminal/1"]) == 3 and edits_used(saved["rounds"]) == 0
    assert sum(p == EDIT_B3_SESSION for _, p, _ in client.calls) == 3
