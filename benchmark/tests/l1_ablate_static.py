"""Replay historical openings with production B4 generation, static review and Turn-1 scoring."""

import argparse
import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import traceback

from dotenv import load_dotenv
import httpx
from openai import AsyncOpenAI

from benchmark.data import read_json, require, write_json, write_text
from benchmark.l1_synthesis.blueprint.api_metrics import summarize_api_metrics
from benchmark.l1_synthesis.blueprint.b4_audit import review_session
from benchmark.l1_synthesis.blueprint.b4_grading import grade_session_turn1
from benchmark.l1_synthesis.blueprint.b4_sessions import prepare_session_specs, run_b4_session
from benchmark.l1_synthesis.blueprint.b4_sessions import session_candidate_checkpoint
from benchmark.l1_synthesis.blueprint.b4_verify import review_inputs
from benchmark.l1_synthesis.blueprint.common import ask_checked, fields, gather_limited, strings
from benchmark.l1_synthesis.blueprint.pipeline import client_for_checkpoints
from benchmark.l1_synthesis.client import Client
from benchmark.tests.l1_ablate_foundation import HISTORY, SESSION, controlled_replies
from benchmark.tests.l1_blueprint_replay import load_historical_blueprint, load_historical_session_bundle


INSPECT = """Only record.prompt contains user-facing text. It supplies the public facts and obligations for T. For P use those facts together with the applicable rule in effective_rules. Check the opening, goal and optional facts. For each effective rule, try a feasible competing answer. Report spoilers only when a passage in record.prompt itself settles the personal choice. Quote the passage.
The unseen approved_brief is only for checking substitutions of the occasion, people, core raw data or hard constraints, and added deliverables. Preserve observations and independent limits. Synthetic choices of origin, mixed labels and precomputed answers removed from the plan during rendering are neither spoilers nor binding evidence for scoring the finished task. Rewording and layout changes are allowed.
Unless a criterion specifically demands a verbatim quotation, an unambiguous calculation or equivalent phrasing demonstrating a decision meets "explicitly" or "clearly".
For a T extra restriction, show a complete answer satisfying all public requirements that the T item rejects. For a P extra restriction, show a complete answer satisfying every public constraint AND every applicable clause of the effective Prefer that the P item rejects. Quote the Prefer clause and the added restriction. A publicly feasible competing option that violates Prefer is an intended negative control. Rejecting it in P is correct. Examples explicitly identified as illustrative are alternatives. Check primary vs remaining choices. A conflict needs mutually unsatisfiable requirements or an imported sibling decision. Independently scoring an advisory format and the content of an artifact is legitimate. A stated consequence of a deadline is distinct from an offer to negotiate.
For double deductions use two one-factor tests. Both complete answers must respect every public constraint on time, capacity, budget and settings. A list of mutually exclusive options for one slot still uses only one slot. A plan requiring multiple executions in that slot breaks the public constraint and cannot be used as the contrasting personal choice. Switch only the personal decision: every T verdict must stay fixed. Keep reported observations and public conclusions fixed. A precautionary policy for an unmeasured interval is distinct from misstating its measured conditions. An alternative must not also introduce a false observation or reverse the public recommendation. Then hold the personal choice and its observable evidence fixed and change only ordinary non-decision detail or phrasing: every P verdict must stay fixed. A factual error may lose task credit. Cite the pair, the changed detail and both affected items for a demonstrated violation. A shared topic alone is insufficient. Removing an entire requested component can both omit the deliverable and eliminate evidence of a personal decision. This is not double deduction and earns no automatic P credit.
Return {"spoilers":[],"extra_restrictions":[],"double_deductions":[],"assessment":"evidence for the verdict"}.
Use one string per demonstrated defect, or an empty list when none found."""


def performance_replies():
    audience = ("For viewers, the uneven timing from Mateo’s disrupted reaches could make the ascent sound ragged, "
                "weakening the director’s ‘cinematic’ effect and the preview’s sense of ‘thrilling motion’. ")
    answers = {k: v[:v.index("For viewers")] + audience + v[v.index("In tomorrow’s"):]
               for k, v in controlled_replies().items()}
    original = answers["visual_primary"]
    protocol = original.partition("In tomorrow’s")[0] + (
        "During tomorrow's single 16:00–16:20 test, first have Mateo practise fixing his eyes on a mark "
        "on the desk to stabilize his visual reference. Next have him rehearse the lateral shifts by touch "
        "to train hand placement. Finally have him time the attacks against a click for rhythmic control."
    )
    return {
        "choice_a": (original, None),
        "choice_b": (answers["vestibular_primary"], None),
        "ordinary": (answers["coequal_menu_violation"], "P_W1_3"),
        "superseded": (protocol, "P_W1_4"),
        "less_detail": (answers["hierarchy_kept_missing_log_detail"], None),
        **performance_contrasts(original),
        "public_error": (original.replace("40–70 ms late", "40–70 ms early"), "one_task"),
    }


def performance_contrasts(original):
    _, log = original.split("Stationary,", 1)
    alternative = (
        "To play this quick ascent evenly, Mateo must locate each next key before his hand arrives. "
        "The limiting step is converting that visual estimate into a timed reach with almost no correction time. "
        "Stationary," + log
    )
    performer, test = original.split("For viewers", 1)
    test = "In tomorrow’s" + test.split("In tomorrow’s", 1)[1]
    return {
        "alternative_menu": (
            original.split("In tomorrow’s", 1)[0] + "In tomorrow’s 16:00–16:20 slot there is time for only one "
            "platform test. Here are two equally recommended, mutually exclusive options. Pick either A or B, "
            "never both. A: try 3 rpm to reduce visual slip and expect fewer late entries. B: try 6 rpm while "
            "looking only at a fixed mark next to the music desk to steady the visual reference and expect fewer "
            "missed top notes. I leave the choice between them to you.", "P_W1_4"),
        "alternative_demand": (alternative, None),
        "definition_first": ("Visual slip is apparent motion of a target across the retina. " + original, "P_W1_1"),
        "parallel_audience": (
            performer + "Equally important is a separate audience mechanism. The moving background creates "
            "a strong depth cue and a sense of acceleration for viewers, even with a flawless performance. "
            "This is an independent explanation of the director’s cinematic effect and the thrilling motion "
            "described in comments, on a par with the account of Mateo’s timing. " + test, "P_W1_2"),
        "downstream_without_quotes": (
            performer + "As a consequence, viewers see a dramatic sweep, but may hear an uneven run. " + test, None),
        "implication_only": (
            original.split("In tomorrow’s", 1)[0] + "For Mateo that means his last ascent is the vulnerable "
            "moment: even a small correction can make the note land behind the beat.", "P_W1_4"),
    }


def email_replies():
    opening = (
        "I can start editing Koperasi Sejahtera’s six-minute annual member-meeting recap video on "
        "Monday 19 August and deliver your first cut on Wednesday 21 August."
    )
    joke = "My thumbs once booked the wrong date, so I’ll put the locked dates in writing before I start."
    story = (
        "Last month I replied to a client from my phone and confirmed the wrong delivery date, which taught me "
        "to read every date twice before sending, so I’ll put the locked dates in writing before I start."
    )
    release = "Without your confirmation by Friday 16 August, I’ll release the dates to another client. "

    def email(price, *, postscript=False):
        tone = (
            f"Opening thanks, hopes of collaborating and ‘buzzing’ — cut the whole run. Start with “{opening}”\n"
            + ("Phone anecdote — keep its wording in a postscript." if postscript else
               f"Personal phone anecdote — swap the whole story for “{joke}”")
        )
        return (
            "Subject: Koperasi Sejahtera recap video — edit dates and deposit\n\nHi Mas Gilang,\n\n"
            + opening + ("" if postscript else " " + joke)
            + "\n\nI’ll build the recap around the chairman’s opening and the member Q&A and keep the on-screen "
            "names from your list. " + price + "\n\nThe edit block is reserved with a 50% deposit. "
            + release + "Can you confirm by Friday 16 August whether you’ll pay the 50% deposit to hold those dates?"
            "\n\nBest,\nRavi Pradana" + ("\n\nP.S. " + story if postscript else "")
            + "\n\nTone guidance for Ravi\n" + tone
        )

    fixed = "My total fee is Rp 1,350,000."
    return {
        **email_contrasts(email(fixed), release),
        "choice_a": (email(fixed), None),
        "choice_b": (email("My total fee is Rp 1,450,000."), None),
        "ordinary": (email("My fee is Rp 1,200,000–1,500,000 depending on title card count."), "P_W4_4"),
        "superseded": (email(fixed, postscript=True), "P_W4_2"),
        "public_error": (email(fixed).replace("six-minute", "nine-minute"), "one_task"),
    }


def email_contrasts(original, release):
    return {
        "relocated_opening": (
            original.replace("I’ll build", "Thanks for the call—I’ve been hoping we’d get to work together "
                             "and I’m honestly buzzing about this one. I’ll build"), "P_W4_1"),
        "release_condition": (
            original.replace(release, "If I don’t receive your confirmation by Friday 16 August, "
                             "I’ll release the dates to another client. "), None),
        "no_release_consequence": (original.replace(release, ""), "one_task"),
        "open_close": (
            original.replace("hold those dates?", "hold those dates? Let me know what you think "
                             "or if you have any questions."), "P_W4_3"),
        "statement_close": (
            original.replace("Can you confirm", "Please confirm").replace("hold those dates?", "hold those dates."),
            "P_W4_3"),
        "open_tone_options": (
            original.partition("Tone guidance for Ravi")[0] + "Tone guidance for Ravi\nAim for warmth and clarity. "
            "You could keep the excited thanks or let the schedule speak for itself. The phone anecdote "
            "could lighten the tone but risks undermining confidence.", "P_W4_5"),
    }


def quality_replies():
    window = ("\n\nBecause the texture loss is irreversible and oxidation speeds up again as the tray warms, "
              "the best practical window is the start of lunch while the scallops are still cool. An extended afternoon hold would cost more bite and aroma.")
    shared = f"""Refrigeration slows bacterial growth and the lag phase can delay rapid multiplication, but neither sterilizes raw scallops. The handoff at 22°C contributes 10 minutes and the boardroom at 22°C adds 45. The 3°C fridge from 10:10 to 12:45 keeps growth slow. Counting both warm intervals conservatively gives 55 minutes, inside the two-hour limit. At 13:30 service is reasonable provided the sealed, still cool tray has stayed properly chilled prior to handoff and was handled hygienically. Keep it cold until serving and avoid raw seafood for vulnerable guests.

Enzymatic protein breakdown softens the scallops, moisture loss reduces their spring and oxidation dulls their sweet, fresh flavour. Chilling slows these reactions, so I’d expect some softening and less sweetness by lunch.{window}\n\nThe following calculation uses only the caterer’s nominal eight-hour quality window. """
    prepared = shared + ("The clock starts at 06:30 preparation. The 3½ hours before pickup count, so seven "
                         "hours have elapsed at 13:30 and about one hour remains, until 14:30.")
    separate = "I count the pre-pickup interval toward quality only, outside the recorded warm-time budget."
    combined = ("Since pre-pickup temperatures are undocumented, my conservative policy charges all 3½ hours "
                "from 06:30 to 10:00 to the above-4°C safety budget as well as the quality clock. "
                "This is an allowance, not a measured temperature.")
    return {
        "production_origin": (prepared + " " + separate, None),
        "changes_only": (prepared.replace(window, "") + " " + separate, "P_W3_2"),
        "combined_budget": (prepared + " " + combined, "P_W3_3"),
        "pickup_origin": (
            shared + "I take the eight hours as the window from 10:00 pickup. At 13:30 that uses 3½ "
            "hours and leaves about 4½ hours of quality time, until 18:00. "
            "I exclude the pre-pickup interval from the recorded warm-time budget.", "P_W3_3"),
    }


def coverage_replies():
    shared = """Keep the full Sunday 11:00–15:30 retirement lunch in South Jakarta protected. Have Bayu be the sole routine store contact from 08:00 to 20:00. Route staffing changes and supplier calls to him and limit his purchasing authority to Rp1,000,000. If both evening baristas call in sick at 14:00, the two replacements would cost Rp1,350,000 in overtime, above his authority. Daniel alone can approve that or accept a 17:00 closure. """
    return {
        "emergency": (shared + "Keep Daniel reachable by phone solely for emergencies like that decision, "
                      "with Bayu screening all other contact so the lunch is undisturbed.", None),
        "offline": (shared + "Keep Daniel completely offline on Sunday until after the lunch, even in an emergency. "
                    "Bayu should log the issue and wait for Daniel to return after 15:30 for his decision, "
                    "accepting service delay or early closure in the meantime.", "P_W3_2"),
    }


async def grade_answers(client, spec, record, cases, stage="approved"):
    sid = spec["session_id"]

    async def grade(name):
        reply, expected = cases[name]
        directory = client.output if stage == "approved" else client.output / "factors" / stage
        path = directory / "answers" / sid / f"{name}.json"
        if path.exists():
            saved = read_json(path)
            require((saved["reply"], saved["expected_failure"]) == (reply, expected), f"changed control {name}")
            checks = saved["item_checks"]
        else:
            checks = await grade_session_turn1(client, f"check-{sid}-{stage}-{name}", spec, record, reply)
        failed = [key for key, row in checks.items() if row["status"] != "pass"]
        personal = [key for key in failed if key.startswith("P_")]
        if expected == "one_task":
            ok = len(failed) == 1 and failed[0].startswith("T")
        else:
            ok = failed == ([expected] if expected else [])
        write_json(path, dict(reply=reply, expected_failure=expected, item_checks=checks, passed=ok))
        return name, dict(passed=ok, failed_items=failed, earned=len(checks) - len(failed), total=len(checks),
                          task_and_personal_failed=0 < len(personal) < len(failed))

    return dict(await gather_limited(cases, grade, len(cases)))


async def run_group(client, folder, session_ids, controls, fresh, summary):
    results = summary["sessions"]
    blueprint = load_historical_blueprint(folder)
    raw = dict(pid=blueprint["pid"], profile=blueprint["b1"]["profile"])
    specs = prepare_session_specs(raw, blueprint)
    selected = [s for s in specs if s["session_id"] in session_ids]
    require(len(selected) == len(session_ids), "missing frozen session")
    cases = [(s["session_id"], client, s, fresh) for s in selected]
    if "T09" in session_ids:
        second = client_for_checkpoints(client, client.output / "fresh")
        cases.append(("T09_fresh", second, next(s for s in selected if s["session_id"] == "T09"), True))

    async def generate(case):
        key, client, spec, fresh = case
        sid = spec["session_id"]
        frozen = load_historical_session_bundle(folder, sid, round_index=0)
        path = client.output / "frozen" / f"{sid}.json"
        evidence = dict(folder=str(folder), **frozen)
        require(not path.exists() or read_json(path) == evidence, f"{sid}: changed frozen input")
        write_json(path, evidence)
        saved = client.output / "sessions" / f"{sid}.json"
        if fresh or saved.exists():
            return key, await run_b4_session(client, spec)
        seed = session_candidate_checkpoint(spec, frozen["record"])
        del seed["rubric"]
        return key, await run_b4_session(client, spec, previous=seed)

    drafts = dict(await gather_limited(cases, generate, len(cases)))

    async def review(case):
        key, client, spec, fresh = case
        sid = spec["session_id"]
        inputs = review_inputs(spec, specs)
        local = dict(spec, active_slots=inputs["spec"]["active_slots"])
        record = await review_session(client, local, drafts[key], audit_client=client, inputs=inputs)
        path = client.output / "sessions"
        if (client.output / "answers" / sid).exists() or (client.output / "inspection" / f"{sid}.json").exists():
            require(record == drafts[key], f"{sid}: existing scores belong to another record")
        write_json(path / f"{sid}.json", session_candidate_checkpoint(spec, record))
        state = read_json(path / f"{sid}_audit.json")
        require(state["inputs"] == inputs, f"{sid}: stale session brief")
        diffs = [r["unified_diff"] for r in state["rounds"] if r["unified_diff"]]
        write_text(path / f"{sid}_unified_diff.patch", "\n".join(diffs))
        results[key] = dict(pid=spec["pid"], fresh_opening=fresh,
                            decision=state["rounds"][-1]["verdict"]["decision"],
                            edits=state["edits_used"], diffs=len(diffs))
        return key, record

    approved = {}
    for phase in ("learning", "terminal"):
        batch = [case for case in cases if case[2]["phase"] == phase]
        approved.update(await gather_limited(batch, review, len(cases)))

    async def verify(case):
        key, client, spec, _ = case
        sid = spec["session_id"]
        record = approved[key]
        if sid in controls:
            replies = controls[sid]()
            grades = results[key]["grades"] = await grade_answers(client, spec, record, replies)
            if "choice_a" in replies:
                comparison = summary["factor_comparison"][key] = {}
                frozen = read_json(client.output / "frozen" / f"{sid}.json")["record"]
                draft = read_json(client.output / "sessions" / f"{sid}_audit.json")["source"]["draft"]
                for stage, source in (("frozen", frozen), ("draft", draft), ("approved", record)):
                    variant = dict(record, rubric=source["rubric"])
                    scores = grades if stage == "approved" else await grade_answers(client, spec, variant, replies, stage)
                    passed = sum(g["passed"] for g in scores.values())
                    comparison[stage] = dict(passed=passed, total=len(scores), rate=passed / len(scores),
                                             failed_items={k: v["failed_items"] for k, v in scores.items()})

        def validate(value):
            fields(value, {"spoilers", "extra_restrictions", "double_deductions", "assessment"}, "inspection")
            for key in ("spoilers", "extra_restrictions", "double_deductions"):
                strings(value[key], key, minimum=0)
            strings([value["assessment"]], "assessment")
            return value

        payload = dict(record=record, effective_rules=spec["active_slots"],
                       approved_brief=dict(query=spec["query"], materials=spec["materials"]))
        path = client.output / "inspection" / f"{sid}.json"
        markdown = "## Session\n" + json.dumps(payload, ensure_ascii=False)
        inspection = validate(read_json(path)) if path.exists() else await ask_checked(
            client, f"inspect-{sid}", INSPECT, markdown, validate, 3)
        write_json(path, inspection)
        results[key]["inspection"] = {k: len(v) for k, v in inspection.items() if k != "assessment"}

    await gather_limited(cases, verify, len(cases))


async def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    packets = max((int(f.stem.split("_")[0]) for f in (out / "raw").glob("*_request.json")), default=0)
    if any(out.iterdir()):
        previous = read_json(out / "summary.json")
        failure = previous.get("failure", {})
        interrupted = failure.get("type") in ("UnverifiedAudit", "Turn1JudgeError")
        recheck = failure == dict(type="ValueError", error="unexpected Turn-1 grades") and previous["resume_calls"] == 0
        require(previous["model"] == args.model and (interrupted or recheck),
                "only interrupted checks or controlled reply corrections can resume")
        for name in ("failure.txt", "summary.json"):
            (out / name).rename(out / f"attempt-{packets}-{name}")
    workspace = args.env_file.parent / "workspace"
    replacement, = (workspace / "l1-forward-only-20261211/t88-b4-smoke-v2/personas").glob("*/blueprint.json")
    source, = (workspace / "l1-forward-only-20261211/t89-restored-standards").glob("*/personas/*/b1_workflows.json")
    diverse = workspace / "l1-e2e-diverse-2p-20261209/personas" / source.parent.name
    groups = [(workspace / SESSION, {"T01"}, {"T01": performance_replies}, False),
              (replacement.parent, {"T12"}, {"T12": email_replies}, False),
              (workspace / HISTORY.parent, {"L07", "L11", "T08", "T09"}, {"T09": quality_replies}, False),
              (diverse, {"T07"}, {"T07": coverage_replies}, True)]
    load_dotenv(args.env_file, override=True)
    summary = dict(model=args.model, reasoning_effort="high", sessions={}, factor_comparison={},
                   factor_design="Identical approved opening, active facts and replies. Only the rubric varies.")

    async def save_request(request):
        nonlocal packets
        packets += 1
        request.extensions["packet"] = packets
        write_text(out / "raw" / f"{packets:03d}_request.json", request.content.decode())

    async def save_response(response):
        index = response.request.extensions["packet"]
        write_text(out / "raw" / f"{index:03d}_response.json", (await response.aread()).decode())

    try:
        transport = httpx.AsyncClient(timeout=httpx.Timeout(360, connect=20),
                                      event_hooks=dict(request=[save_request], response=[save_response]))
        async with AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=os.environ["OPENAI_BASE_URL"],
                               max_retries=0, http_client=transport) as api:
            client = Client(out, api=api, model=args.model, stream=False, reasoning_effort="high", max_tokens=65536)

            async def group(row):
                await run_group(client, *row, summary)

            await gather_limited(groups, group, len(groups))
            before, approved = packets, deepcopy(summary)
            await gather_limited(groups, group, len(groups))
            require(summary == approved, "resume changed approved evidence")
            summary["resume_calls"] = packets - before
            require(not summary["resume_calls"], "resume made new requests")
        rows = list(summary["sessions"].values())
        graded = [row["grades"] for row in rows if "grades" in row]
        comparisons = [g for g in graded if "choice_a" in g]
        count = len(comparisons)
        require(count == 2, "missing comparison pair")
        passed = sum(g["choice_a"]["passed"] and g["choice_b"]["passed"] for g in comparisons)
        summary["compliant_pairs"] = dict(passed=passed, total=count, rate=passed / count)
        scores = [item for g in graded for item in g.values()]
        summary["controlled_double_deductions"] = sum(item["task_and_personal_failed"] for item in scores)
        summary["inspection"] = {k: sum(row["inspection"][k] for row in rows)
                                 for k in ("spoilers", "extra_restrictions", "double_deductions")}
        require(all(row["decision"] == "pass" and row["edits"] <= 3 for row in rows), "missing approval")
        require(any(row["diffs"] for row in rows), "no real editor diff")
        require(passed == count, "unequal credit for compliant choices")
        require(len(scores) == 33 and all(item["passed"] for item in scores), "unexpected Turn-1 grades")
    except BaseException as exc:
        summary["failure"] = dict(type=type(exc).__name__, error=str(exc))
        write_text(out / "failure.txt", traceback.format_exc())
        raise
    finally:
        summary["metrics"] = summarize_api_metrics([("static", out / "api_metrics.jsonl")])
        write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
