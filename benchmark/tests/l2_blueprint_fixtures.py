"""L2 examples and a local model endpoint for the public synthesis CLI."""

from contextlib import contextmanager
import subprocess
import sys

from benchmark.data import read_json, write_json
from benchmark.l1_synthesis.blueprint.b2_final import _enrich
from benchmark.l1_synthesis.blueprint.b3_inputs import enrich_outlines
from benchmark.l1_synthesis.blueprint.b4_sessions import prepare_session_specs
from benchmark.l1_synthesis.blueprint.pipeline import compile_blueprint
from benchmark.l1_synthesis.blueprint.probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT
from benchmark.l2_synthesis.blueprint import b2_prompts as b2, b4_prompts as b4, prompts as b3
from benchmark.tests.l1_blueprint_fixtures import _b1, _b2_audit, _source
from tests.eval.helpers import clean_subprocess_env
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server


def small_source(uid):
    opening = "Please check the meeting schedule."
    episodes = [dict(ref=f"ep_{i}", domain_hint="booking", is_noise=i > 2, materials=[f"Record {i}"],
                     messages=[dict(role="user", content=f"{opening} {i}")]) for i in range(1, 5)]
    return dict(schema_version="unified-source-v1", user_id=uid, primary_domain="booking", source_datasets=["samples"],
                profile={"role": "Coordinator"}, episodes=episodes, utterance_pool=[f"{opening} {i}" for i in (5, 6, 7)])


def quoted_seed(markdown):
    tag = markdown.split("### [", 1)[1].split("]", 1)[0]
    quote = markdown.split("- Turn 1 (USER): ", 1)[1].splitlines()[0]
    return dict(preferences=[dict(statement=quote, evidence=[dict(session=tag, turn=1, quote=quote)])])


def final(count=1):
    return dict(
        preferences=[dict(scope=f"Scope {i}", prefer=f"Private decision {i}", earlier_prefer=None)
                     for i in range(1, count + 1)],
        queries=[dict(query=q, triggered_preferences=[dict(index=i, reason="Fits the occasion")
                                                      for i in range(1, count + 1)])
                 for q in ("Recommend a venue.", "Select a supplier.")],
    )


def outline(query, states, uses=None):
    result = dict(query=query, materials=None, dimensions=[dict(index=i, state=state)
                                                           for i, state in enumerate(states, 1)])
    if uses is not None:
        result["uses"] = uses
    return result


def timeline(count=1):
    return dict(sessions=[
        outline("Hall selection", ["introduce"], []),
        outline("Gallery selection", ["reuse"] + ["introduce"] * (count - 1), []),
        outline("Studio selection", ["reuse"] * count, [2] if count == 1 else []),
    ])


def terminals(count=1):
    return dict(sessions=[outline(query, ["reuse"] * count) for query in ("Library selection", "Garden selection")])


def materialize(count=1):
    b1 = _b1(seed=False)
    work = [(_enrich(final(count), "W1"), enrich_outlines(timeline(count), "W1"), enrich_outlines(terminals(count), "W1"))]
    blueprint = compile_blueprint(7, b1, work, level=2)
    specs = prepare_session_specs(_source(), blueprint, level=2)
    records = []
    for spec in specs:
        requirements = ["Recommend the venue with a block booking.", "Quote the rental rate in the subject line."]
        items = [dict(dimension_id=s["dimension_id"], requirement=requirements[i])
                 for i, s in enumerate(spec["active_slots"])]
        notes = ["Put Maple Hall in the recommendation.", "Move the rental quote to the subject line."]
        records.append(dict(
            session_id=spec["session_id"],
            prompt=dict(initial_prompt=spec["query"], task_goal="Recommend a venue.", on_demand_facts=[]),
            rubric=dict(task_items=[dict(requirement="Deliver the note.")], personalization_items=items,
                        teaching_notes=notes[:len(items)] if spec["phase"] == "learning" else []),
        ))
    return blueprint, specs, records


class L2Gateway:
    def __init__(self, count=1):
        self.count = count
        self.requests = []

    def response(self, payload):
        wire = payload["messages"]
        system, text = wire[0]["content"], wire[-1]["content"]
        if system.startswith(b2.CLUSTER_WORKFLOWS):
            return dict(workflows=[dict(name="Venue sourcing", deliverable="Recommendation", typical_matters=["Bookings"],
                                        sessions=["S01", "S02"])])
        if system.startswith(b2.EXTRACT_SEEDS):
            return quoted_seed(text)
        if system.startswith(b2.WORKFLOW_FINAL):
            return final(self.count)
        if system == NOSKILL_TURN1_SYSTEM_PROMPT:
            return "I recommend the least expensive option."
        if system.startswith(b2.AUDIT_B2_WORKFLOW):
            return _b2_audit(self.count)
        if system.startswith(b3.WORKFLOW_TIMELINE):
            return timeline(self.count)
        if system.startswith(b3.WORKFLOW_TERMINAL):
            return terminals(self.count)
        if system.startswith((b3.AUDIT_B3_SESSION, b3.AUDIT_B3_WORKFLOW, b4.L2_AUDIT_B4_SESSION)):
            return dict(decision="pass", findings=[])
        if system.startswith(b4.L2_SESSION_PROMPT):
            query = text.split("- Draft Request: ")[1].splitlines()[0]
            return dict(initial_prompt=query, task_goal="Recommend a venue.", on_demand_facts=[])
        if system.startswith((b4.L2_SESSION_RUBRIC_LEARNING, b4.L2_SESSION_RUBRIC_TERMINAL)):
            items = []
            for i, note in enumerate(("Move the booking to East Gallery.", "Put the quote in the subject line."), 1):
                if f"W1_{i}" in text:
                    item = dict(dimension_id=f"W1_{i}", requirement=f"Private decision {i}")
                    if system.startswith(b4.L2_SESSION_RUBRIC_LEARNING):
                        item["teaching_note"] = note
                    items.append(item)
            return dict(task_items=[dict(requirement="Deliver the recommendation.")], personalization_items=items)
        raise AssertionError(system[:240])


@contextmanager
def serve(gateway):
    errors = []

    def respond(request):
        payload = request.body
        gateway.requests.append(payload)
        try:
            result = gateway.response(payload)
        except Exception as exc:
            errors.append(exc)
            return JsonResponse({"error": {"message": str(exc)}}, status=400)
        if result is None:
            return JsonResponse({"error": {"message": "Verification gateway fault"}}, status=400)
        return JsonResponse(chat_completion(result, model=payload["model"]))

    with local_openai_server(respond) as (url, _):
        try:
            yield url
        finally:
            assert not errors, errors


def command(args, url, *, expect_failure=False):
    proc = subprocess.run(
        [sys.executable, "-B", *args, "--base-url", url, "--api-key-env", "BLUEPRINT_TEST_KEY"],
        env=clean_subprocess_env({"BLUEPRINT_TEST_KEY": "offline"}), capture_output=True, text=True, timeout=90,
    )
    assert proc.returncode == int(expect_failure), (proc.stdout[-6000:], proc.stderr[-6000:])


def synthesis_args(source, run, uid, *, unified=True):
    option = "--unified-sources-dir" if unified else "--raw-personas-dir"
    return ["-m", "benchmark.l2_synthesis.blueprint", option, str(source), "--personas", uid,
            "--run-dir", str(run), "--no-stream", "--model", "offline", "--env-file", str(run / "absent"),
            "--concurrency", "128", "--session-concurrency", "4", "--max-validation-retries", "0"]


def run_cli(tmp_path, url, *, expect_failure=False, extra=()):
    raw = tmp_path / "raw"
    write_json(raw / "raw_data_example_persona7.json", {"7": dict(name="Curator", conversations={"work": [
        dict(conversations=[dict(role="user", content=q)]) for q in ("Please choose a studio for the residency.",
                                                                     "Please book a gallery for the meeting.")]})})
    command([*synthesis_args(raw, tmp_path, "7", unified=False), *extra], url, expect_failure=expect_failure)
    return read_json(tmp_path / "batch_summary.json")["personas"][0]
