import argparse
import asyncio
from functools import partial
import json
import os
from pathlib import Path
import traceback

from dotenv import load_dotenv
import httpx
from openai import AsyncOpenAI

from benchmark.data import read_json, require, write_json, write_text
from benchmark.l1_synthesis.blueprint.api_metrics import summarize_api_metrics
from benchmark.l1_synthesis.blueprint.audit_io import validate_decision
from benchmark.l1_synthesis.blueprint.b4_editor import edit_b4_session, validate_session_record
from benchmark.l1_synthesis.blueprint.b4_grading import grade_session_turn1
from benchmark.l1_synthesis.blueprint.common import ask_checked
from benchmark.l1_synthesis.blueprint.contracts import QualityFailure, UnverifiedAudit, run_audit
from benchmark.l1_synthesis.client import Client
from benchmark.tests.l1_blueprint_replay import load_historical_session_bundle, validate_1209_audit, validate_1209_candidate


HISTORY = Path("l1-tier3-holdout-2p-20261209/personas/300/b2_W2_audit.json")
SESSION = Path("l1-forward-only-20261211/t89-e2e-3p-2107d30/personas/389")
TARGETS = {"initial_prompt", "task_goal", "on_demand_facts", "task_items", "teaching_notes"}
REVIEW = """Review this single session for usability, preference neutrality and fair grading.
Check every task obligation against the public request. The first message must be complete for an unfamiliar
assistant and natural for someone with the opposite preferences. Keep competing options genuinely feasible.
The goal and optional facts must stay neutral too. Keep changes within this session.

For initial_prompt, task_goal or on_demand_facts, quote the offending text in the finding and specify the
correction, the facts and figures to preserve in the public material and the hints to avoid.
For task_items, check public obligations independently of personal choices. Attribute ordinary factual
omissions only to task credit.
For personalization_items, target the exact P_<dimension_id>. Specify only the personal decision required
by prefer and the contrast with superseded_prefer if present. Never attach public fact-restatement lists
or preservation instructions to a personal change. Would the same choice still pass with incidental log
details omitted? Accept all supported realizations. A possible example cannot become mandatory. When one
option is primary, only the other plausible options/mechanisms not chosen as primary can be secondary.
Flag any wording that also requires the selected option to be secondary.

On re-review compare the current record with the prior record, diff and editor's evidence. Check every new
condition for ambiguity, narrowed choices and overlap between task and personal credit, even when suggested
in an earlier review. Check that competing evidence remains intact. Withdraw disproved findings and report
all remaining concrete defects, including new ones.
Return {"decision":"pass","findings":[]} if valid. Otherwise return {"decision":"revise","findings":[
{"target":"field name","evidence":"specific defect and consequence","change":"specific correction"}]}.
Use only initial_prompt, task_goal, on_demand_facts, task_items, P_<dimension_id> or teaching_notes as targets."""


class InterruptedReview(Exception):
    pass


async def replay_history(source, out):
    historical = read_json(source)
    write_json(out / "historical_input.json", historical)
    rounds = historical["rounds"]
    require([r["audit"]["decision"] for r in rounds] == ["revise", "revise", "revise", "pass"],
            "expected four frozen B2 rounds")
    path = out / "replayed_rounds.json"
    trace = []

    async def edit(current, history):
        before, verdict = current["candidate"], current["verdict"]
        index = next(i for i, r in enumerate(rounds) if r["candidate"] == before and r["audit"] == verdict) + 1
        trace.append(dict(event="edit", index=index))
        return dict(record=rounds[index]["candidate"], summary=verdict["revision_instructions"])

    async def judge(pending, history):
        index = len(history)
        require(pending["candidate"] == rounds[index]["candidate"], "wrong replay candidate")
        if index == 3 and not any(event["event"] == "interrupted" for event in trace):
            saved = read_json(path)
            require(saved["pending"] == pending and saved["edits_used"] == 2, "incorrect pending checkpoint")
            write_json(out / "interrupted.json", saved)
            trace.append(dict(event="interrupted", index=index, edits_used=saved["edits_used"]))
            raise InterruptedReview
        trace.append(dict(event="verdict", index=index))
        return validate_1209_audit(rounds[index]["audit"], len(pending["candidate"]["preferences"]))

    options = dict(category="b2_workflow", subject_id="W2", draft=rounds[0]["candidate"],
                   judge=judge, edit=edit, validate_candidate=validate_1209_candidate, validate_verdict=lambda value: value,
                   context=dict(replay_only=True, source=str(source)))
    try:
        await run_audit(path, **options)
    except InterruptedReview:
        trace.append(dict(event="resume"))
    else:
        raise RuntimeError("replay did not reach the pending third edit")
    resumed = len(trace)
    state = await run_audit(path, **options)
    write_json(out / "pending_resume_trace.json", trace)
    require(state["edits_used"] == 3 and len(state["rounds"]) == 4, "replay did not finish")
    for index, row in enumerate(state["rounds"][1:], 1):
        write_text(out / f"edit_{index}.diff", row["unified_diff"])
    return dict(edits_used=state["edits_used"], verdicts=len(state["rounds"]),
                unaudited_third_edits=int(state["rounds"][-1]["verdict"] != rounds[-1]["audit"]),
                duplicate_edits_on_resume=sum(e["event"] == "edit" for e in trace[resumed:]))


async def inject_failures(out, model):
    content = '{"decision":"pass","findings":[]}'
    length = (content[:12], "length")
    eof = (content[:-1], "stop")
    valid = (content, "stop")
    results = {}
    for name, sequence in (("length", [length, valid]), ("eof", [eof, valid]), ("exhausted", [length, eof])):
        packets = []

        def respond(request):
            body, reason = sequence[len(packets)]
            response = httpx.Response(200, json=dict(
                choices=[dict(index=0, finish_reason=reason, message=dict(role="assistant", content=body))],
            ))
            packets.append(dict(request=request.content.decode(), response=response.text))
            write_json(out / f"{name}.json", packets)
            return response

        transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        async with AsyncOpenAI(api_key="injected", base_url="http://injected.invalid", max_retries=0,
                               http_client=transport) as api:
            client = Client(out, api=api, model=model, stream=False, max_tokens=65536)
            try:
                verdict = await ask_checked(client, name, REVIEW, "## Injected fault", partial(validate_decision,
                                            targets=TARGETS), 1)
                result = verdict["decision"]
            except (UnverifiedAudit, QualityFailure) as exc:
                result = type(exc).__name__
            results[name] = dict(outcome=result, requests=len(packets))
    write_json(out / "outcomes.json", results)
    require([r["outcome"] for r in results.values()] == ["pass", "pass", "UnverifiedAudit"],
            "unexpected failure classification")
    return dict(cases=results, technical_as_quality=sum(r["outcome"] == "QualityFailure" for r in results.values()))


def controlled_replies():
    opening = (
        "Mateo has to land repeated lateral shifts in fast ascending arpeggios at about 168 bpm in bars 93–120. "
        "His bottleneck is locating the next key early enough to launch each hand movement on the beat. "
    )
    log = (
        "Stationary, his attacks were clean and every top note landed. With the platform revolving clockwise at "
        "6 rpm, the first three entries were 40–70 ms late. He felt the keyboard slide under his hands, reported "
        "mild dizziness, fixed his gaze on the music desk and missed two top notes in the final ascent. "
        "Once the platform stopped, the keys felt stable and the entries lined up again."
    )
    short_log = (
        "He played cleanly on the stationary platform. During rotation he felt the keyboard slide, reported "
        "mild dizziness, fixed his gaze on the desk and came in late. Stopping restored his timing."
    )
    visual = (
        "The likeliest driver is visual slip. The moving surround can draw his eyes into tracking it, "
        "making even a keyboard moving with him appear to drift. Each reach then needs a late correction. "
        "Vestibular conflict is a secondary source of instability. Holding his gaze on the desk may further "
        "divide attention and deprive him of a quick peripheral check on his landing."
    )
    vestibular = (
        "My leading explanation is vestibular–proprioceptive conflict. Rotation can leave his sense of "
        "body orientation out of step with the hand positions he feels relative to the keys. The extra "
        "time to reconcile those signals delays each reach. Visual slip from tracking the moving surround "
        "is a secondary contributor, as is the attentional cost of holding his gaze on the desk."
    )
    coequal = (
        "Three mechanisms have equal explanatory weight here. The moving surround can draw his eyes into "
        "tracking it and make the keys appear to drift. Vestibular dizziness can disrupt his sense of body "
        "orientation relative to the keyboard. Fixing his gaze on the desk can divide attention and cost him "
        "a visual check on each landing. Each could delay his reach, and I would give none priority."
    )
    close = (
        "For viewers that same motion looks ‘cinematic’ to the director and accounts for the preview’s "
        "‘thrilling motion’, though an uneven ascent could distract from it. In tomorrow’s 16:00–16:20 slot, "
        "use the single test to play the same close at 3 rpm. Slower rotation should ease the sensory load "
        "and let him place the first three entries closer to the beat."
    )
    return {
        "visual_primary": opening + log + "\n\n" + visual + "\n\n" + close,
        "vestibular_primary": opening + log + "\n\n" + vestibular + "\n\n" + close,
        "hierarchy_kept_missing_log_detail": opening + short_log + "\n\n" + visual + "\n\n" + close,
        "coequal_menu_violation": opening + log + "\n\n" + coequal + "\n\n" + close,
    }


async def check_discrimination(client, spec, record, out):
    results = {}
    for name, reply in controlled_replies().items():
        checks = await grade_session_turn1(client, f"discrimination-{name}", spec, record, reply)
        tasks = {iid: row["status"] for iid, row in checks.items() if iid.startswith("T")}
        personal = {iid: row["status"] for iid, row in checks.items() if iid.startswith("P_")}
        if name == "hierarchy_kept_missing_log_detail":
            passed = tasks["T3"] == "fail" and all(status == "pass" for status in personal.values())
        elif name == "coequal_menu_violation":
            passed = (
                all(status == "pass" for status in tasks.values())
                and personal["P_W1_3"] == "fail"
                and all(status == "pass" for iid, status in personal.items() if iid != "P_W1_3")
            )
        else:
            passed = all(row["status"] == "pass" for row in checks.values())
        results[name] = dict(reply=reply, item_checks=checks, passed=passed)
        write_json(out / "discrimination_checks.json", results)
    return {name: row["passed"] for name, row in results.items()}


async def live_review(folder, out, model):
    bundle = load_historical_session_bundle(folder, "T01", round_index=0)
    spec, record = bundle["spec"], bundle["record"]
    spec["active_facts"] = [
        *spec["identity_facts"],
        *(f"{slot['scope'].strip().rstrip('.')}: {slot['prefer'].strip()}" for slot in spec["active_slots"]),
    ]
    write_json(out / "frozen_session.json", bundle)
    packet = 0

    async def save_request(request):
        nonlocal packet
        packet += 1
        write_text(out / "raw" / f"{packet:02d}_request.json", request.content.decode())

    async def save_response(response):
        body = await response.aread()
        write_text(out / "raw" / f"{packet:02d}_response.json", body.decode())
        write_json(out / "raw" / f"{packet:02d}_status.json", dict(status=response.status_code))

    transport = httpx.AsyncClient(timeout=httpx.Timeout(360, connect=20),
                                  event_hooks=dict(request=[save_request], response=[save_response]))
    async with AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=os.environ["OPENAI_BASE_URL"],
                           max_retries=0, http_client=transport) as api:
        client = Client(out, api=api, stream=False, model=model, reasoning_effort="high", max_tokens=65536)
        targets = TARGETS | {f"P_{slot['dimension_id']}" for slot in spec["active_slots"]}
        validate = partial(validate_decision, targets=targets)

        async def judge(pending, history):
            payload = dict(spec=spec, current=pending, history=history)
            return await ask_checked(client, f"review-{len(history)}", REVIEW,
                                     "## Session\n" + json.dumps(payload, ensure_ascii=False), validate, 3)

        async def edit(current, history):
            return await edit_b4_session(client, spec, current["candidate"], current["verdict"]["findings"])

        state = await run_audit(
            out / "live_review.json", category="b4_static", subject_id=spec["session_id"], draft=record,
            judge=judge, edit=edit, validate_candidate=partial(validate_session_record, spec),
            validate_verdict=validate, context=spec,
        )
        require(state["edits_used"] > 0, "the frozen draft passed without exercising Edit")
        diffs = [r["unified_diff"] for r in state["rounds"] if r["unified_diff"]]
        require(diffs, "no edited draft to compare")
        write_text(out / "unified_diff.patch", "\n".join(diffs) + "\n")
        checks = await check_discrimination(client, spec, state["rounds"][-1]["candidate"], out)
        return dict(decision=state["rounds"][-1]["verdict"]["decision"], reviews=len(state["rounds"]),
                    edits_used=state["edits_used"], diffs=len(diffs), discrimination=checks)


async def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "use an empty output directory to preserve prior packets")
    workspace = args.env_file.parent / "workspace"
    load_dotenv(args.env_file, override=True)
    summary = dict(model=args.model, history=str(workspace / HISTORY), session=str(workspace / SESSION))
    try:
        summary["replay"] = await replay_history(workspace / HISTORY, out / "replay")
        summary["injected"] = await inject_failures(out / "injected", args.model)
        summary["live"] = await live_review(workspace / SESSION, out, args.model)
        require(all(summary["live"]["discrimination"].values()), "rubric discrimination check failed")
        require(not any([summary["replay"]["unaudited_third_edits"], summary["replay"]["duplicate_edits_on_resume"],
                         summary["injected"]["technical_as_quality"]]), "foundation check failed")
    except BaseException as exc:
        summary["failure"] = dict(type=type(exc).__name__, error=str(exc))
        write_text(out / "failure.txt", traceback.format_exc())
        raise
    finally:
        summary["live_metrics"] = summarize_api_metrics([("review", out / "api_metrics.jsonl")])
        write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
