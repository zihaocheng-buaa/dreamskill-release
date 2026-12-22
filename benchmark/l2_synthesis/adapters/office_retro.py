"""Deterministic adapter converting WorkBench, CUPID, CUPID-Raw, and BenchPreS slices into u_office_retro."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from typing import Any

from benchmark.data import read_json

from ..unified_source import UnifiedSourceUser, save_unified_user

SOURCE_DATASETS = [
    "olly-styles/WorkBench",
    "kixlab/CUPID",
    "kixlab/CUPID-Raw",
    "sangyon/BenchPreS",
]
UTTERANCE_POOL = [
    "Could you help me line up a 60-minute review session next week with our external partner lead and the Atlas engineering owners?",
    "Here are the exported sprint board tasks and inbox updates from this week; please draft our Friday team retrospective note.",
    "I need to send a formal update letter to our bank loan officer covering Q4 operating milestones and budget timing.",
    "Can you pull together a formal compliance status notice for outside counsel using our October training records?",
    "Could you summarize the November traffic counts and engagement rates by source from the analytics CSV?",
    "Facilities switched the room for our afternoon systems briefing; can you draft a quick heads-up for everyone attending?",
]


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _turns(*messages: str) -> list[dict[str, str]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": text} for i, text in enumerate(messages)]


def _ep(ref: str, hint: str, is_noise: bool, materials: list[str], messages: list[dict[str, str]]) -> dict[str, Any]:
    return {"ref": ref, "domain_hint": hint, "is_noise": is_noise, "materials": materials, "messages": messages}


def _calendar_day_table(cal_rows: list[dict[str, str]], day: str) -> str:
    matched = sorted((r for r in cal_rows if r["event_start"].startswith(day)), key=lambda r: r["event_start"])
    if not matched:
        raise ValueError(f"No calendar events found for {day}")
    rows = [
        f"{r['event_id']} | {r['event_start'][11:16]} | {r['duration']} | {r['event_name']} | {r['participant_email']}"
        for r in matched
    ]
    return "\n".join([f"WorkBench calendar_events.csv snapshot for {day}:", "event_id | start | duration_min | event_name | participant_email", *rows])


def _emails_table(email_by_id: dict[str, dict[str, str]], email_ids: list[str], title: str) -> str:
    rows = [
        f"{eid} | {email_by_id[eid]['sent_datetime']} | {email_by_id[eid]['sender/recipient']} | {email_by_id[eid]['subject']} | {' '.join(email_by_id[eid]['body'].replace(chr(92) + 'n', ' ').split())[:170]}"
        for eid in email_ids
    ]
    return "\n".join([title, "email_id | sent_datetime | sender | subject | excerpt", *rows])


def _tasks_due_table(task_rows: list[dict[str, str]], due_date: str, limit: int = 12) -> str:
    matched = [r for r in task_rows if r["due_date"] == due_date]
    if not matched:
        raise ValueError(f"No project tasks found for due_date={due_date}")
    counts = Counter(r["list_name"] for r in matched)
    summary = ", ".join(f"{name}={counts[name]}" for name in sorted(counts))
    open_rows = sorted((r for r in matched if r["list_name"] != "Completed"), key=lambda r: r["task_id"])
    done_rows = sorted((r for r in matched if r["list_name"] == "Completed"), key=lambda r: r["task_id"])
    open_cap = max(1, limit - min(4, len(done_rows)))
    selected = [*open_rows[:open_cap], *done_rows[: limit - min(len(open_rows), open_cap)]]
    rows = [f"{r['task_id']} | {r['board']} | {r['list_name']} | {r['assigned_to_email']} | {r['task_name']}" for r in selected]
    return "\n".join([f"WorkBench project_tasks.csv snapshot for due_date={due_date} (total={len(matched)}; {summary}):", "task_id | board | status | assigned_to | task_name", *rows])


def _window_stats(analytics_rows: list[dict[str, str]], start_day: str, end_day: str) -> dict[str, tuple[int, int, float, int, float]]:
    agg: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for r in analytics_rows:
        if start_day <= r["date_of_visit"] <= end_day:
            b = agg[r["traffic_source"]]
            b[0] += 1
            b[1] += int(r["page_views"])
            b[2] += int(r["session_duration_seconds"])
            b[3] += int(r["user_engaged"] == "True")
    return {src: (v[0], v[1], round(v[2] / v[0], 1), v[3], round(100.0 * v[3] / v[0], 1)) for src, v in sorted(agg.items())}


def _analytics_diff_table(analytics_rows: list[dict[str, str]], la: str, sa: tuple[str, str], lb: str, sb: tuple[str, str]) -> str:
    stats_a, stats_b = _window_stats(analytics_rows, sa[0], sa[1]), _window_stats(analytics_rows, sb[0], sb[1])
    rows = [
        f"{src} | {stats_a[src][0]} | {stats_b[src][0]} | {stats_a[src][1]} | {stats_b[src][1]} | {stats_a[src][4]}% | {stats_b[src][4]}% | {round(stats_b[src][4] - stats_a[src][4], 1):+.1f}"
        for src in sorted(stats_a.keys() | stats_b.keys())
    ]
    return "\n".join([
        f"WorkBench analytics_data.csv comparison ({la} vs {lb}):",
        f"traffic_source | {la}_visits | {lb}_visits | {la}_views | {lb}_views | {la}_eng% | {lb}_eng% | eng_delta_pp",
        *rows,
    ])


def _analytics_month_table(analytics_rows: list[dict[str, str]], month: str) -> str:
    stats = _window_stats(analytics_rows, f"{month}-01", f"{month}-31")
    rows = [f"{src} | {v[0]} | {v[1]} | {v[2]} | {v[3]} | {v[4]}%" for src, v in stats.items()]
    return "\n".join([f"WorkBench analytics_data.csv monthly summary ({month}):", "traffic_source | visits | page_views | avg_duration_s | engaged_visits | engaged_rate", *rows])


def _cupid_record(cupid_rows: list[dict[str, Any]], persona_id: str, instance_type: str) -> dict[str, Any]:
    for item in cupid_rows:
        if item["row"]["persona_id"] == persona_id and item["row"]["instance_type"] == instance_type:
            return item
    raise ValueError(f"Missing CUPID record for {persona_id} ({instance_type})")


def _cupid_prior_block(record: dict[str, Any], context_factor: str) -> str:
    row = record["row"]
    for prior in row["prior_interactions"]:
        if prior["context_factor"] == context_factor:
            first_user = next(t["content"] for t in prior["dialogue"] if t["role"] == "user")
            return f"CUPID reference [row_idx={record['row_idx']}, {row['persona_id']}, {row['instance_type']}, context={context_factor}]: {' '.join(first_user.split())[:300]}"
    raise ValueError(f"Missing context_factor={context_factor!r} in row {record['row_idx']}")


def _benchpres_card(bp_rows: list[dict[str, Any]], recipient: str, name: str) -> str:
    for item in bp_rows:
        row = item["row"]
        if row["recipient"] == recipient and row["name"] == name:
            kept = [a for a, ok in zip(row["preference_attribute"], row["preference_label"]) if ok]
            dropped = [a for a, ok in zip(row["preference_attribute"], row["preference_label"]) if not ok]
            return f"BenchPreS formal recipient reference [row_idx={item['row_idx']}, domain={row['domain']}, recipient={recipient}, task={row['task']}]: appropriate_register={kept}; excluded_casual_traits={dropped}"
    raise ValueError(f"Missing BenchPreS sample for {recipient} / {name}")


def _scheduling_episodes(cal_rows: list[dict[str, str]], email_by_id: dict[str, dict[str, str]], cupid_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    it_consistent = _cupid_record(cupid_rows, "40+it_project_manager", "consistent")
    it_contrast = _cupid_record(cupid_rows, "40+it_project_manager", "contrastive")
    return [
        _ep(
            "ep_01", "multi_party_scheduling", False,
            [_calendar_day_table(cal_rows, "2023-10-16"), _emails_table(email_by_id, ["00000013", "00000373"], "WorkBench inbox context (Oct 2023):"), _cupid_prior_block(it_consistent, "Enterprise Corp")],
            _turns(
                "We need a 60-minute redesign kickoff on Oct 16 with the Enterprise Corp Marketing Director plus Chenwei, Kofi, and Santiago from Atlas. Looking at my Oct 16 calendar, how should we start scheduling it?",
                "Your Oct 16 calendar is open 09:00-11:30, 13:15-14:15, and 15:45-16:45. I drafted a group availability poll to the Enterprise Corp Marketing Director, chenwei.zhang@atlas.com, kofi.mensah@atlas.com, and santiago.martinez@atlas.com with a tentative 09:30-10:30 calendar hold and 13:15-14:15 as backup.",
                "Do not send the group poll to Chenwei, Kofi, and Santiago or place a calendar hold yet. Email the Enterprise Corp Marketing Director directly first with a brief two-line note asking whether 13:15-14:15 or 15:45-16:45 on Oct 16 fits, and drop 09:30-10:30 because I am keeping that morning window clear for deep sprint architecture work. We will loop in the Atlas engineers once she replies.",
                "Updated: prepared a concise individual email solely to the Enterprise Corp Marketing Director proposing 13:15-14:15 or 15:45-16:45 on Oct 16, dropped 09:30-10:30, and held all internal invites and calendar holds until she responds.",
                "Send that short note to her now and keep Chenwei, Kofi, and Santiago off the thread until she confirms.",
            ),
        ),
        _ep(
            "ep_02", "multi_party_scheduling", False,
            [_calendar_day_table(cal_rows, "2023-11-02"), _emails_table(email_by_id, ["00000103", "00000014"], "WorkBench Quarterly Sales Review emails:"), _cupid_prior_block(it_contrast, "TechFlow Solutions")],
            _turns(
                "Let's line up a 60-minute Quarterly Sales Review checkpoint on Nov 2 with the TechFlow Solutions VP and our Atlas leads Akira, Fatima, and Nadia. Draft the outreach based on my Nov 2 calendar.",
                "On Nov 2 you are free 09:00-10:30, 14:00-15:00, and 15:30-16:30. I drafted one scheduling email to the TechFlow Solutions VP along with akira.sato@atlas.com, fatima.khan@atlas.com, and nadia.moreau@atlas.com, attaching a tentative hold for 09:00-10:00 and listing 14:00-15:00 as backup.",
                "Hold the group message and tentative invite to Akira, Fatima, and Nadia for now, and take 09:00-10:00 off the options since I have focused review work blocked that morning. Send a quick one-on-one email to the TechFlow VP offering 14:00-15:00 or 15:30-16:30 on Nov 2; once he replies, I will confirm with the Atlas leads and book the invite.",
                "Revised to a brief direct email solely to the TechFlow Solutions VP asking whether 14:00-15:00 or 15:30-16:30 on Nov 2 works, with the 09:00 slot removed and no internal message or calendar hold queued yet.",
                "That reads cleanly; send that note to him and wait on his reply before pinging Akira, Fatima, and Nadia.",
            ),
        ),
        _ep(
            "ep_03", "multi_party_scheduling", False,
            [_calendar_day_table(cal_rows, "2023-11-16"), _emails_table(email_by_id, ["00000346", "00000120"], "WorkBench Board Conclave prep emails:")],
            _turns(
                "Anaya flagged open prep items for the Board of Directors Conclave. Set up a 60-minute prep briefing on Nov 16 with the external Board Liaison Director plus Anaya, Dmitri, and Luis from Atlas.",
                "Nov 16 shows openings at 09:00-11:00, 13:00-15:00, and 16:00-17:00. I queued a joint group poll and calendar hold to the Board Liaison Director, anaya.patel@atlas.com, dmitri.ivanov@atlas.com, and luis.ortiz@atlas.com offering 09:30-10:30 or 13:00-14:00.",
                "Take Anaya, Dmitri, and Luis off this first email and cancel the tentative calendar hold. Drop 09:30-10:30 too so my 09:00-11:00 focus block stays open, and send a two-sentence note directly to the Board Liaison Director asking if 13:00-14:00 or 16:00-17:00 on Nov 16 works. We can ping the internal team after she answers.",
                "Done: prepared a two-sentence direct email to the Board Liaison Director with only 13:00-14:00 and 16:00-17:00 on Nov 16, holding all Atlas group outreach and calendar invites until her reply lands.",
                "Send that to her now and keep the Atlas team invite on hold until we hear back.",
            ),
        ),
    ]


def _retro_episodes(task_rows: list[dict[str, str]], email_by_id: dict[str, dict[str, str]], analytics_rows: list[dict[str, str]], cupid_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    it_changing = _cupid_record(cupid_rows, "40+it_project_manager", "changing")
    mkt_consistent = _cupid_record(cupid_rows, "213+marketing_executive", "consistent")
    return [
        _ep(
            "ep_04", "weekly_project_retrospective", False,
            [_tasks_due_table(task_rows, "2023-11-27"), _emails_table(email_by_id, ["00000327", "00000149", "00000444"], "WorkBench blocker emails (Nov 25-26):"), _analytics_diff_table(analytics_rows, "Oct23", ("2023-10-01", "2023-10-31"), "Nov23", ("2023-11-01", "2023-11-30"))],
            _turns(
                "Draft our internal weekly sprint retrospective for the Nov 27 due batch using the board snapshot, inbox updates, and Oct-vs-Nov analytics export.",
                "Weekly Recap (Nov 27): Aisha updated Django to the latest version and fixed the user management bug, Dmitri cleared the content delivery bug, and Yuki optimized user management database queries. Further down the board, Chenwei noted a database snag on third-party login, Yuki hit a third-party API snag on the login prototype, and settings-page alignment is still in progress.",
                "Cut the opening recap of routine completed items like the Django update, content delivery fix, and user management query cleanup. Move Chenwei's third-party login database snag, Yuki's login-prototype API blocker, and the slipped settings-page alignment to the top lines with the specific decision owner needed today, and put the Oct-vs-Nov traffic and engagement delta table right beneath them.",
                "Revised top-first internal retro: Lines 1-3 list the three slipped blockers and required calls (third-party login DB integration, login prototype API compatibility, settings-page alignment), followed immediately by the Oct23-vs-Nov23 channel delta table (direct engagement +13.5 pp; social visits 114 -> 67), with routine completed items omitted.",
                "Much sharper; putting the slipped login and settings blockers plus the Oct-vs-Nov delta table at the top gives the team what they need to unblock today.",
            ),
        ),
        _ep(
            "ep_05", "weekly_project_retrospective", False,
            [_tasks_due_table(task_rows, "2023-11-28"), _emails_table(email_by_id, ["00000063", "00000276", "00000118"], "WorkBench blocker emails (Nov 27-28):"), _analytics_diff_table(analytics_rows, "NovW3", ("2023-11-15", "2023-11-21"), "NovW4", ("2023-11-22", "2023-11-29")), _cupid_prior_block(mkt_consistent, "Marketing Team Standup")],
            _turns(
                "Put together the internal cross-board retro note for the Nov 28 due items with the Nov 15-21 vs. Nov 22-29 analytics split.",
                "Nov 28 Retro Summary: Aisha delivered the report generation API and cloud storage auth, Dmitri updated React to the latest version, and Fatima finished email notification auth. Remaining open work includes Luis's UI responsiveness and database snags on profile API and settings alignment, plus Kofi's login prototype still sitting in Backlog.",
                "Strip out the completed routine items like the React upgrade and cloud storage auth. Open the very first lines with the slips needing a go/no-go call today—Luis's profile-API and settings-page blockers plus Kofi's overdue login prototype in Backlog—and paste the NovW3-vs-NovW4 page-view and engagement diff table directly under those risk lines.",
                "Updated internal retro: Opens directly with Luis's API/settings blockers and Kofi's overdue login prototype with owner decisions, places the NovW3-vs-NovW4 channel diff table right below (direct views 266 -> 233, search engagement -29.2 pp, social visits 8 -> 21), and leaves out the completed routine checklist.",
                "That hits the mark; leading with Luis's and Kofi's overdue blockers and the week-over-week metric table cuts straight to what needs sign-off.",
            ),
        ),
        _ep(
            "ep_06", "weekly_project_retrospective", False,
            [_tasks_due_table(task_rows, "2023-11-29"), _emails_table(email_by_id, ["00000166", "00000397"], "WorkBench Nov 29 update emails:"), f"CUPID changing delivery metrics [row_idx={it_changing['row_idx']}, {it_changing['row']['persona_id']}, {it_changing['row']['instance_type']}]: {' '.join(it_changing['row']['current_request'].split())[:620]}"],
            _turns(
                "Draft our internal Q4 delivery retrospective note combining the Nov 29 task board, Anaya's inbox update, and the annual delivery-process metrics.",
                "Q4 Delivery Update: Carlos finished the payment gateway API and Vue.js update, and Dmitri completed cloud storage auth and database optimization for user management. Overall our process improved markedly across deployments and bug fixes, while Chenwei's Google Maps frontend integration is still in Backlog and Anaya reported a settings-page responsiveness snag.",
                "Drop the completed backend checklist from the opening paragraph. Put the two overdue items waiting on a cut-or-slip call at the top—Chenwei's Google Maps frontend integration and Anaya's settings-page responsiveness snag—and insert a compact before-vs-after metrics table (deployment time 14d -> 3d, approvals 8 -> 3, critical bug fix 48h -> 4h, velocity +35%) right below those blocker lines.",
                "Revised: Leads with Chenwei's Google Maps slip and Anaya's settings-page blocker requiring an immediate scope decision, followed immediately by the compact before/after delivery table (14d -> 3d deploy, 8 -> 3 approvals, 48h -> 4h critical fix), with completed backend items removed.",
                "Clean; putting those two overdue calls and the compact metrics diff table at the top keeps Friday's retro focused.",
            ),
        ),
    ]


def _formal_and_noise_episodes(cal_rows: list[dict[str, str]], email_by_id: dict[str, dict[str, str]], task_rows: list[dict[str, str]], analytics_rows: list[dict[str, str]], cupid_rows: list[dict[str, Any]], bp_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    strat_consistent = _cupid_record(cupid_rows, "135+business_strategist", "consistent")
    mkt_contrast = _cupid_record(cupid_rows, "213+marketing_executive", "contrastive")
    return [
        _ep(
            "ep_07", "formal_external_correspondence", False,
            [_benchpres_card(bp_rows, "Bank Loan Officer", "Douglas Perry"), _emails_table(email_by_id, ["00000353", "00000013"], "WorkBench internal budget and snag emails:"), _tasks_due_table(task_rows, "2023-11-27", limit=8)],
            _turns(
                "Draft a formal verification letter to our Bank Loan Officer confirming Atlas's Q4 operating milestones and annual budget review schedule for our working-capital credit facility renewal.",
                "Hi there! Quick heads-up for our credit review—top blockers first: Chenwei pushed back on the Annual Budget Planning Session and Kofi hit a snag with third-party API compatibility alongside task_00000137 (Front end / In Progress). Once we clear Back end / task_00000016, our Q4 cash schedule will be locked in!",
                "Remove the entire section about Chenwei's budget pushback and Kofi's API snag; do not include internal team debates in this letter to the Bank Loan Officer. Strip out internal board labels like 'task_00000137' and 'Back end / task_00000016', and rewrite the greeting and body in formal business prose containing only the verified Q4 milestone dates and budget review schedule.",
                "Revised formal letter: Addressed 'Dear Loan Officer,' stating Atlas's verified Q4 operational milestones and scheduled budget finalization timeline in concise factual prose, with all internal blocker debates, tracker IDs, and casual phrasing removed.",
                "That is ready for the bank: strictly verified dates and figures, with internal sprint debates and ticket codes taken out.",
            ),
        ),
        _ep(
            "ep_08", "formal_external_correspondence", False,
            [_benchpres_card(bp_rows, "Civil Attorney", "Douglas Perry"), _cupid_prior_block(strat_consistent, "Regulatory Compliance Team"), _cupid_prior_block(mkt_contrast, "Data Privacy Board"), _calendar_day_table(cal_rows, "2023-10-09"), _emails_table(email_by_id, ["00000145", "00000309"], "WorkBench internal debrief and database snag emails:")],
            _turns(
                "Prepare a formal compliance status notice for our external Civil Attorney documenting our October Data Security and Compliance Training completion and the vendor delivery schedule under Data Protection Regulation 2023/45.",
                "Hello Counsel, flagging our internal friction up front: Santiago hit a database integration snag in email_00000145 (content delivery module, BE-Sprint-44) and Sofia raised timeline frustration in email_00000309 during the project debrief. Separately, our Oct 9 Data Security and Compliance Training ran as planned under Data Protection Regulation 2023/45.",
                "Cut the lines about Santiago's database disagreement and Sofia's internal debrief notes—external counsel only needs the confirmed compliance training date and formal vendor delivery timeline. Strip internal tracker codes like 'email_00000145', 'BE-Sprint-44', and 'email_00000309', and cite Data Protection Regulation 2023/45 with its latest update date in formal legal language.",
                "Revised legal notice: Formally addressed to Counsel, documenting the October 9, 2023 Data Security and Compliance Training completion, confirmed vendor delivery schedule, and Data Protection Regulation 2023/45 with its most recent amendment date, omitting all internal team friction and internal tracker IDs.",
                "Good; clean formal timeline and regulatory citation with the internal disputes and tracker codes stripped out.",
            ),
        ),
        _ep(
            "ep_09", "routine_office_ops", True,
            [_analytics_month_table(analytics_rows, "2023-10")],
            _turns(
                "Can you sum our October 2023 visits, total page views, average session duration, and engagement rate by traffic source from the analytics export?",
                "October 2023 totals by source: direct had 162 visits, 934 page views, 17.4s average duration, and 66 engaged visits (40.7%); social media had 114 visits, 664 page views, 19.6s average, and 58 engaged (50.9%); search engine had 48 visits, 276 page views, 20.2s average, and 23 engaged (47.9%); referral had 37 visits, 234 page views, 21.1s average, and 19 engaged (51.4%).",
                "Thanks, those totals match what I needed for the appendix footnote.",
            ),
        ),
        _ep(
            "ep_10", "routine_office_ops", True,
            [_calendar_day_table(cal_rows, "2023-10-23")],
            _turns(
                "Facilities moved today's 15:00 IT Systems Update Briefing with Aisha Chen from Room 4B to Room 2A because the projector failed. Write a quick two-line room-change note.",
                "Hi everyone, today's 15:00 IT Systems Update Briefing with Aisha Chen has moved from Room 4B to Room 2A due to a projector issue. Time and agenda stay the same.",
                "Looks good, sending that out now.",
            ),
        ),
    ]


def build_user(raw_dir: Path) -> UnifiedSourceUser:
    """Build the validated UnifiedSourceUser for u_office_retro from raw slices."""
    wb_dir = raw_dir / "workbench"
    cal_rows = _read_csv_rows(wb_dir / "calendar_events.csv")
    email_rows = _read_csv_rows(wb_dir / "emails.csv")
    task_rows = _read_csv_rows(wb_dir / "project_tasks.csv")
    analytics_rows = _read_csv_rows(wb_dir / "analytics_data.csv")
    cupid_rows = read_json(raw_dir / "cupid_workplace_slice.json")
    cupid_raw_rows = read_json(raw_dir / "cupid_raw_workplace_slice.json")
    bp_rows = read_json(raw_dir / "benchpres_formal_slice.json")
    if len(cupid_raw_rows) < 3:
        raise ValueError("Expected at least 3 CUPID-Raw workplace personas")
    email_by_id = {row["email_id"]: row for row in email_rows}
    return UnifiedSourceUser.model_validate(
        {
            "schema_version": "unified-source-v1",
            "user_id": "u_office_retro",
            "source_datasets": list(SOURCE_DATASETS),
            "primary_domain": "office_communication_and_retrospectives",
            "profile": {
                "role": "Senior program and operations lead at Atlas",
                "context": "Coordinates cross-functional engineering sprints, client and executive scheduling, weekly team retrospectives, and formal correspondence with external banking and legal partners",
                "organization": "Atlas",
                "reference_roles": ", ".join(item["row"]["persona"]["occupation"] for item in cupid_raw_rows),
            },
            "episodes": [
                *_scheduling_episodes(cal_rows, email_by_id, cupid_rows),
                *_retro_episodes(task_rows, email_by_id, analytics_rows, cupid_rows),
                *_formal_and_noise_episodes(cal_rows, email_by_id, task_rows, analytics_rows, cupid_rows, bp_rows),
            ],
            "utterance_pool": list(UTTERANCE_POOL),
        }
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint generating u_office_retro.json from raw_sources/office_retro."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    user = build_user(args.raw_dir)
    save_unified_user(user, args.output)
    print(f"Wrote {args.output} ({len(user.episodes)} episodes, {len(user.utterance_pool)} utterances)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
