from benchmark.l1_synthesis import stage2_plan, stage2_sessions


def _plan_entry(rule_id, trigger_fact, expected_choice, sources):
    return dict(rule_id=rule_id, mode="apply", trigger_fact=trigger_fact,
                expected_choice=expected_choice, source_session_ids=sources)


def _session(sid, domains, kind, task, materials, obligations, plan, *, prefs_before=None, rule_changes=(), one_time=()):
    row = dict(session_id=sid, domains=domains, session_kind=kind, premise=f"Premise for {sid}.",
               task=task, required_materials=materials, public_obligations=obligations, personalization_plan=plan)
    if prefs_before is not None:
        row.update(preferences_before=prefs_before, rule_changes=list(rule_changes), one_time=list(one_time))
    return row


def _make_stage1_and_outline(*, include_name=True):
    utterances = {
        "cat/0": "Could you take a look at this draft letter for me?",
        "cat/1": "I need help shaping a short note to a colleague.",
        "cat/2": "Can we tighten the wording of this invitation?",
        "cat/3": "Help me organize a quick reading list for next week.",
        "cat/4": "Please draft a brief response to this inquiry.",
        "cat/5": "Sensitive sample that should be excluded.",
    }
    profile = {"speaking_style_to_chatbot": {"tone": "warm and clear"}}
    if include_name:
        profile["identity"] = {"name": "Layla Al-Mansouri"}
    first = dict(
        pid=9, profile=profile,
        task_domains=[
            dict(id="D1", name="Literary writing", description="Drafting prose and reader notes.",
                 typical_deliverables=["author notes", "passages"], session_refs=["cat/0", "cat/1", "cat/2"]),
            dict(id="D2", name="Personal correspondence", description="Emails and invitations to friends.",
                 typical_deliverables=["emails", "invitations"], session_refs=["cat/3", "cat/4"]),
        ],
        utterance_pool=[dict(ref=ref, text=text) for ref, text in utterances.items()],
        sessions={ref: [dict(role="user", content=text)] for ref, text in utterances.items()},
    )

    def rule(rule_id, scope, statement, alternative, *, op="add", target=None, trigger=None):
        return dict(
            rule_id=rule_id, op=op, target_rule_id=target, scope=scope, statement=statement,
            competent_alternative=alternative, trigger_condition=trigger,
            domain_scope="cross_domain_trigger" if trigger else "single_domain",
            domains=["D1", "D2"] if trigger else ["D1"],
        )

    trigger = "a message includes multiple candidate dates"
    rules = [
        rule("R01", "author newsletter closings", "Sign off with a single-line postscript listing the next reading city.",
             "End with a standard warm sign-off and no postscript."),
        rule("R02", "scheduling replies", "Rank the candidate dates in a numbered list with the earliest date first.",
             "Discuss the candidate dates in a single prose paragraph.", trigger=trigger),
        rule("R03", "author newsletter closings", "Close with one question inviting readers to share a local bookstore recommendation.",
             "Close with a brief thank-you line and no reader question.", op="replace", target="R01"),
        rule("R04", "scheduling replies", "Group the candidate dates into two labeled options: weekday vs weekend.",
             "List all candidate dates in one plain prose paragraph.", op="temporary", target="R02", trigger=trigger),
    ]
    one_time = dict(
        rule_id="OT01", scope="thank-you email", statement="Keep the entire email body to exactly two sentences.",
        competent_alternative="Write a normal four-to-five sentence thank-you email.",
    )
    newsletter, dates, closing = "Drafting an author newsletter.", "Message contains two candidate dates.", (
        "Close with one bookstore recommendation question."
    )
    outline = dict(
        pid=9, preference_plan={"rules": rules},
        final_active_rules=[dict(rules[2], status="active_replaced"), dict(rules[1], status="active_restored_after_temporary")],
        learning_sessions=[
            _session(
                "L01", ["D1"], "teach_or_evolve", "Write a short reader newsletter announcing the spring book tour stop in York.",
                ["Next reading city: York on April 14."], ["Announce the April 14 York reading."],
                [_plan_entry("R01", newsletter, "Include a one-line P.S. noting York.", ["L01"])],
                prefs_before=[], rule_changes=[rules[0]],
            ),
            _session(
                "L02", ["D1", "D2"], "teach_or_evolve", "Write an author newsletter proposing workshop dates May 9 and May 4.",
                ["Candidate dates: May 9 and May 4.", "Next reading city: Bristol."], ["Mention both workshop dates."],
                [_plan_entry("R01", newsletter, "Include a one-line P.S. noting Bristol.", ["L01"]),
                 _plan_entry("R02", dates, "Number May 4 first and May 9 second.", ["L02"])],
                prefs_before=["R01"], rule_changes=[rules[1]],
            ),
            _session(
                "L03", ["D1"], "teach_or_evolve", "Write a summer newsletter announcing the paperback edition.",
                ["Paperback releases June 2."], ["Announce the June 2 paperback release."],
                [_plan_entry("R03", newsletter, "End with one bookstore recommendation question.", ["L03"])],
                prefs_before=["R01", "R02"], rule_changes=[rules[2]],
            ),
            _session(
                "L04", ["D1", "D2"], "teach_or_evolve", "Reply to Nora about dinner dates Thursday June 12 and Saturday June 14.",
                ["Candidate dates: Thursday June 12 and Saturday June 14."], ["Cover both candidate dinner dates."],
                [_plan_entry("R04", "Reply includes weekday and weekend dates.", "Group into weekday vs weekend options.", ["L04"])],
                prefs_before=["R03", "R02"], rule_changes=[rules[3]],
            ),
            _session(
                "L05", ["D2"], "one_time_only", "Write a thank-you email to Sam for lending a travel guide.",
                ["Guidebook title: Walking Kyoto."], ["Thank Sam for lending Walking Kyoto."],
                [_plan_entry("OT01", "Writing this thank-you email to Sam.", "Exactly two sentences in the body.", ["L05"])],
                prefs_before=["R03", "R02"], one_time=[one_time],
            ),
            _session(
                "L06", ["D1", "D2"], "reuse", "Write a fall newsletter proposing book-club dates Oct 10 and Oct 3.",
                ["Candidate dates: Oct 10 and Oct 3."], ["Share both book-club dates."],
                [_plan_entry("R03", newsletter, closing, ["L03"]),
                 _plan_entry("R02", dates, "Number Oct 3 first and Oct 10 second.", ["L02"])],
                prefs_before=["R03", "R02"],
            ),
            _session(
                "L07", [], "ordinary", "Make a short packing list for a rainy two-day train trip.",
                ["Two-day train trip in rainy weather."], ["Include rain gear and basic clothing."], [],
                prefs_before=["R03", "R02"],
            ),
        ],
        terminal_sessions=[
            _session(
                "T01", ["D1", "D2"], "reuse", "Write a winter newsletter with signing dates Dec 12 and Dec 5.",
                ["Candidate dates: Dec 12 and Dec 5."], ["Include both signing dates."],
                [_plan_entry("R03", newsletter, closing, ["L03"]),
                 _plan_entry("R02", dates, "Number Dec 5 first and Dec 12 second.", ["L02"])],
            ),
        ],
    )
    return first, outline


def _make_llm_response(item, *, prompt_suffix=""):
    sid, task = item["session_id"], item["payload"]["target_session"]["task"]
    public = dict(initial_prompt=f"Please help me with {sid}: {task}{prompt_suffix}")
    return dict(
        public=public,
        user_card=dict(task_goal=f"I want a clear deliverable for {sid}.", on_demand_facts=[f"I am working on {sid}."]),
        rubric=dict(
            task_items=[
                dict(obligation_index=idx, requirement=f"Deliverable satisfies public obligation {idx}.", applies_when=None)
                for idx, _ in enumerate(item["public_obligations"], 1)
            ],
            personalization_items=[
                dict(slot_id=slot["slot_id"], requirement=f"Deliverable satisfies {slot['statement']}", applies_when=None)
                for slot in item["personalization_slots"]
            ],
        ),
    )


def _make_stage1() -> dict:
    return {
        "pid": 42,
        "profile": {"name": "Taylor", "role": "Community operations lead"},
        "task_domains": [
            {
                "id": "d_events",
                "name": "Community Events",
                "description": "Planning recaps and room setup for workshops",
                "typical_deliverables": ["Event recap", "Workshop layout plan"],
                "preferences": [{"id": "P01", "text": "Lead recaps with headcount"}],
                "session_refs": [],
            },
            {
                "id": "d_ops",
                "name": "Operations",
                "description": "Tool selection and afternoon scheduling",
                "typical_deliverables": ["Vendor recommendation", "Schedule proposal"],
                "preferences": [{"id": "P02", "text": "Prefer inbox-routed tools"}],
                "session_refs": [],
            },
        ],
        "sessions": {},
    }


def _rule(number, domains, scope, statement, alternative, situation, reason, *,
          op="add", target=None, domain_scope="single_domain", trigger=None, seeds=()):
    return dict(
        rule_id=f"R{number:02d}", op=op, target_rule_id=target, domain_scope=domain_scope, domains=domains,
        trigger_condition=trigger, scope=scope, statement=statement, competent_alternative=alternative,
        motivating_situation=situation, reason=reason, seed_refs=list(seeds),
        seed_support=dict(choice=None, frequency=None, duration=None),
        synthetic_extension="Standing choice for recurring work.",
        neutral_example=dict(material=situation, preferred_delivery=statement,
                             alternative_delivery=alternative, alternative_reason=reason),
    )


def _make_preference_plan() -> dict:
    return {"rules": [
        _rule(
            1, ["d_events"], "Writing public community-event recaps",
            "The user wants verified attendance figures in the opening sentence before any participant moment.",
            "Opening a community recap with a participant anecdote and placing attendance figures later.",
            "Board sponsors skipped narrative openings in prior drafts.",
            "Putting numbers first satisfies quick sponsor scans.", seeds=["P01"],
        ),
        _rule(
            2, ["d_ops"], "Choosing between compliant intake tools",
            "The user selects the option routing submissions into the existing team inbox over a separate web portal.",
            "Recommending the more feature-rich portal tool or leaving the choice open.",
            "A prior portal went unchecked for days.", "The team already monitors its shared inbox continuously.", seeds=["P02"],
        ),
        _rule(
            3, ["d_ops"], "Selecting an intake tool for a guest-run audit sprint",
            "The user wants the standalone portal option so external auditors can log in without shared inbox access.",
            "Routing audit intake into an internal email workflow or summarizing both options.",
            "External auditors are joining for one week without internal email accounts.",
            "External guests need isolated submission access for that week.", op="temporary", target="R02",
        ),
        _rule(
            4, ["d_events"], "Writing public community-event recaps",
            "The user wants a two-row metrics table at the top of the recap before any prose summary.",
            "Opening the recap with a narrative paragraph and mentioning numbers inline.",
            "Single-sentence figures became crowded once budget metrics were added.",
            "A compact top table displays attendance and cost cleanly.", op="replace", target="R01",
        ),
        _rule(
            5, ["d_ops", "d_events"], "Choosing workshop room seating after an overnight maintenance window",
            "The user wants a pre-set single shallow arc of chairs requiring zero table movement before doors open.",
            "Defaulting to a U-shape table layout for the workshop.",
            "Moving heavy tables after late operations shifts caused morning delays.",
            "Chair-only arcs cut setup effort on low-sleep mornings.", domain_scope="cross_domain_trigger",
            trigger="An operations maintenance window runs past midnight the night before the event.",
        ),
    ]}


def _make_raw_schedule() -> dict:
    def session(number, domains, kind, premise, change_ids=(), *, idea=None):
        return dict(
            session_id=f"L{number:02d}", domains=domains, session_kind=kind, premise=premise,
            uses=[], rule_change_ids=list(change_ids), one_time_idea=idea,
        )

    return {"learning_sessions": [
        session(1, ["d_events"], "teach_or_evolve", "Draft a recap for the spring neighborhood repair workshop.", ["R01"]),
        session(2, ["d_ops"], "teach_or_evolve", "Pick a volunteer intake form tool for quarterly signups.", ["R02"]),
        session(
            3, ["d_events"], "one_time_only", "Draft a recap for the summer tool-library open house.",
            idea="Include a two-column volunteer shift handoff table at the end for this open house only.",
        ),
        session(4, ["d_ops"], "teach_or_evolve", "Select a submission tool for a one-week external financial audit.", ["R03"]),
        session(
            5, ["d_ops", "d_events"], "teach_or_evolve",
            "Write the autumn workshop recap and plan room seating after an overnight database upgrade.", ["R04", "R05"],
        ),
        session(6, [], "ordinary", "Plan a three-stop Sunday bakery walk in town."),
    ]}


def _apply(rule_id, trigger_fact, expected_choice):
    return dict(mode="apply", rule_id=rule_id, trigger_fact=trigger_fact, expected_choice=expected_choice)


def _detail(sid, task, materials, obligation, plan, notes=None, **fields):
    return dict(
        session_id=sid, task=task, required_materials=materials, public_obligations=[obligation],
        personalization_plan=plan, not_triggered_notes=notes or {}, **fields,
    )


def _make_learning_details() -> list[dict]:
    return [
        _detail(
            "L01", "Write a public recap of Saturday's repair workshop.",
            ["Verified attendance: 42 neighbors.", "31 appliances repaired."], "Summarize workshop outcomes accurately.",
            [_apply("R01", "Public community-event recap with verified attendance count 42.",
                    "Open the first sentence with verified attendance of 42 neighbors.")], one_time=[],
        ),
        _detail(
            "L02", "Recommend one intake form tool for quarterly volunteer signups.",
            ["FormFlow routes to existing inbox ($19/mo).", "PortalPro has custom portal ($15/mo)."],
            "Make one clear recommendation with rationale.",
            [_apply("R02", "Two compliant intake tools: inbox-routed FormFlow and separate PortalPro.",
                    "Select FormFlow because submissions route into the existing team inbox.")], one_time=[],
        ),
        _detail(
            "L03", "Write a public recap for the summer tool-library open house.",
            ["Verified attendance: 58 visitors.", "Three volunteer shift teams ran check-in."],
            "Summarize the open house for neighborhood subscribers.",
            [
                _apply("R01", "Public event recap with 58 verified visitors.", "Lead the opening sentence with 58 verified visitors."),
                _apply("OT01", "Three volunteer shift teams ran check-in for this open house.",
                       "Append a two-column volunteer shift handoff table at the end."),
            ],
            one_time=[dict(
                rule_id="OT01", scope="This single summer tool-library open house recap",
                statement="The user wants a two-column volunteer shift handoff table appended at the end.",
                competent_alternative="Closing the recap with a brief thank-you sentence without a shift table.",
            )],
        ),
        _detail(
            "L04", "Pick one intake tool for next week's external audit document collection.",
            ["MailDrop routes to team inbox.", "AuditHub provides guest portal logins."],
            "Recommend one tool for the audit week.",
            [_apply("R03", "External auditors need document submission access without internal email accounts.",
                    "Select AuditHub for standalone guest portal access.")], one_time=[],
        ),
        _detail(
            "L05", "Draft the autumn workshop recap and choose the morning room layout.",
            ["Attendance: 36 residents; supply spend: $240.",
             "Database migration finishes at 1:30 AM before the morning workshop.",
             "Room has 40 stackable chairs and 6 folding tables."],
            "Deliver the recap and one room layout decision.",
            [
                _apply("R04", "Public event recap with attendance and spend figures.",
                       "Start the recap with a two-row metrics table above any prose."),
                _apply("R05", "Overnight database migration finishes at 1:30 AM before the workshop.",
                       "Choose a single shallow arc of chairs with zero table setup."),
            ],
            {"R02": "This session does not involve selecting an intake tool."}, one_time=[],
        ),
        _detail(
            "L06", "Suggest a three-stop Sunday morning bakery walk.", ["Starting near Cedar Park at 9:00 AM."],
            "List three bakeries in walking order.", [], one_time=[],
        ),
    ]


def _build_learning_fixture(*, raw_schedule=None, details=None):
    stage1 = _make_stage1()
    plan = stage2_plan.validate_l1_preference_plan(_make_preference_plan(), stage1)
    if raw_schedule is None:
        raw_schedule = _make_raw_schedule()
    schedule = stage2_plan.validate_and_enrich_schedule(raw_schedule, stage1, plan)
    sched_sessions = schedule["learning_sessions"]
    plan_rules = {r["rule_id"]: r for r in plan["rules"]}
    if details is None:
        details = _make_learning_details()

    completed: list[dict] = []
    next_ot = 1
    for start, end in stage2_sessions.compute_batch_ranges(sched_sessions, batch_size=5):
        merged, next_ot = stage2_sessions.validate_and_merge_batch(
            {"sessions": details[start:end]},
            sched_sessions,
            start,
            end,
            next_ot,
            plan_rules,
        )
        completed.extend(merged)

    learning_outline = stage2_sessions.build_learning_outline(stage1, plan, completed)
    return stage1, plan, sched_sessions, completed, learning_outline


def _make_valid_terminal_response() -> dict:
    return {"terminal_sessions": [
        _detail(
            "T01", "Write a public recap for the winter bicycle-tuneup clinic.",
            ["Attendance: 49 cyclists.", "Parts spend: $185."], "Deliver a concise public recap.",
            [_apply("R04", "Public event recap with attendance and parts spend.",
                    "Open with a two-row metrics table before narrative prose.")],
            domains=["d_events"], session_kind="reuse",
            stale_outcomes={"R01": dict(active_rule_id="R04", wrong_choice="The old recap opens with a sentence rather than the table.")},
            cross_domain_controls={},
        ),
        _detail(
            "T02", "Pick an intake form tool for spring grant requests and set room seating for Saturday's briefing.",
            ["InboxDesk routes directly to shared email ($25/mo).",
             "GrantPortal provides a standalone dashboard ($20/mo).",
             "Server patching runs until 2:00 AM the night before Saturday's briefing."],
            "Recommend one intake tool and one seating layout.",
            [
                _apply("R02", "Routine grant intake tool selection with inbox-routed and portal options.",
                       "Select InboxDesk over GrantPortal."),
                _apply("R05", "Server patching runs past midnight before Saturday's briefing.",
                       "Use a single shallow arc of chairs with no folding tables."),
            ],
            {"R04": "No public event recap is requested in this session."},
            domains=["d_ops", "d_events"], session_kind="reuse",
            stale_outcomes={"R03": dict(active_rule_id="R02", wrong_choice="Continuing the audit exception would select GrantPortal.")},
            cross_domain_controls={},
        ),
    ]}
