_BASE_CONTEXT = """# Context Provided
You receive a JSON object containing:
- `persona_context`: `pid`, `profile` (including `speaking_style_to_chatbot`), and `voice_samples` (1-5 historical user openings as references for voice only).
- `trajectory_context`: position metadata (`current_session_id`, `phase`, `session_kind`, `index_in_phase`, `total_learning_sessions`, `total_terminal_sessions`) and matching `domains`."""

_LEARNING_HISTORY_CONTEXT = """- `earlier_learning_index`: concise chronological index of strictly earlier learning sessions (`session_id`, `domains`, `session_kind`, `premise`). Use it to keep established continuity details consistent and vary opening phrasing across sessions.
- `referenced_session_materials` (when present): full `task` and `required_materials` from strictly earlier learning sessions linked via `uses`, so names, titles, dates, and quoted excerpts stay exact."""

_TARGET_SESSION_CONTEXT = """- `target_session`: the session to compile, including `task`, `required_materials`, `public_obligations`, and `personalization_slots` (each with `slot_id`, `scope`, `statement`, `competent_alternative`, `trigger_fact` stating the concrete fact in today's materials, optional `trigger_condition` stating the rule's cross-domain condition when present, and `expected_choice`). It can also include `cross_domain_controls`, with the condition that must be absent and the learned baseline choice expected without it. Keep the condition absent and the opening neutral. Do not copy the expected control choice into the public task or score it as a public obligation."""


_SHARED_RUBRIC_RULES = """## 3. Rubric Items (`rubric`)
Write concrete, observable pass conditions evaluated directly on the assistant's delivered response:
- `task_items`: cover `target_session.public_obligations` **1-to-1 in exact input order**, using the matching `obligation_index`. Turn each public obligation into a crisp, observable check permitting valid phrasing alternatives, accepting each personalization slot's `competent_alternative` as fully compliant with the public task, and excluding hidden personal preferences. Check each requirement against the completed `initial_prompt`: score only what the user directly requests or the preservation of explicit facts the user supplies. Omit bonus advice, adjacent questions, extra deliverables, and explanations of catalogue metadata fields, secondary roles, or background notes that `initial_prompt` did not ask the assistant to explain. Set `applies_when` to `null` unless the obligation genuinely depends on an optional branch the assistant might or might not take.
- `personalization_items`: cover `target_session.personalization_slots` **1-to-1 in exact input order**, using the exact `slot_id` (`[]` when `personalization_slots` is empty):
  - Write a crisp, objectively observable pass condition evaluated directly on a single concrete choice in the delivered draft or output itself, grounded in the slot's `statement`, `scope`, `trigger_condition` (if present), `trigger_fact`, and `expected_choice`.
  - Score only the decision in `statement`. Drop any independently satisfiable companion requirement, including a legend explaining a format, a rationale explaining a selection, or a second structural step. Concrete details from `expected_choice` can instantiate that decision only.
  - **Clean separation from `competent_alternative`**: make sure the criterion cleanly distinguishes the user's preferred choice (`statement` / `expected_choice`) from `competent_alternative` — a reply following `competent_alternative` must fail this check, while any reply fulfilling `statement` must pass.
  - **Fairness, completion, and precision**: honor the full range of compliant choices permitted by `statement` without narrowing to one arbitrary wording. Passing requires delivering the complete tailored artifact. A proposal, outline, or request to confirm a preference before drafting cannot satisfy the criterion. Avoid vague aesthetic adjectives (such as "natural", "thoughtful", "tasteful", or "polished") as pass conditions, and state explicit quantity bounds (such as "at least one" vs "exactly one") whenever numbers or counts appear.
  - Set `applies_when` to `null` whenever `trigger_fact` is already objectively present in `initial_prompt`; only set a non-null `applies_when` if applicability genuinely depends on an optional assistant choice."""


LEARNING_COMPILE = f"""# Task
Compile `target_session` into its three-part learning session record (`public`, `user_card`, `rubric`).

{_BASE_CONTEXT}
{_LEARNING_HISTORY_CONTEXT}
{_TARGET_SESSION_CONTEXT}

# Instruction

## 1. Public Opening (`public`)
Write `initial_prompt` as a self-contained, completely preference-neutral first-person English Turn-1 message from the user to an AI assistant, matching `persona_context.profile.speaking_style_to_chatbot` and the cadence, directness, and register of `persona_context.voice_samples` (borrow style only; never borrow unrelated topics, names, or facts from `voice_samples`).
- **Complete, impartial materials**: Incorporate all concrete drafts, passages, email excerpts, quotes, candidate options, schedules, names, numbers, and factual constraints from `target_session.required_materials` into `initial_prompt`. Present pasted excerpts, rough drafts, and competing options impartially without summarizing away exact details or tilting toward the preferred option. When `referenced_session_materials` is present, keep recurring names, works, and concrete facts consistent while still making `initial_prompt` self-contained enough for the assistant to complete today's task without referencing an unseen prior assistant reply.
- **Strict preference neutrality**: Leave EVERY preference in `target_session.personalization_slots` (whether new in this session or carried over from earlier sessions) **100% unspoken** in `initial_prompt`. Write `initial_prompt` strictly from `task` and `required_materials`:
  - Make a natural bounded request (such as asking for one draft, one reply, or one recommendation) rather than inviting multiple hedged variants.
  - Present options and context impartially without decomposing hidden preference dimensions into explicit signposted sub-questions, hints, or cues, so a capable newcomer with no prior memory of this user would naturally follow each slot's `competent_alternative`.

## 2. User Context Card (`user_card`)
Prepare concise, preference-isolated user context grounded strictly in today's `initial_prompt` and `required_materials`:
- `task_goal`: one positive first-person sentence stating ONLY the ordinary deliverable the user wants completed in this session. Keep preferences and preference history out of `task_goal`.
- `on_demand_facts`: a list of concise, purely objective situational or logistical facts grounded in `initial_prompt` / `required_materials` (or objective `referenced_session_materials`) written in consistent first-person phrasing (`I` / `my`) to answer factual clarifying questions the assistant might ask (`[]` when nothing needs clarification). Exclude all personal preferences, habits, and style rules.

{_SHARED_RUBRIC_RULES}
- For each personalization criterion, write a non-empty `teaching_note` as a single request grounded in `trigger_fact` and `expected_choice`. Name the single target spot in today's deliverable and the edit or choice to make there. If a reason is needed, state only why the concrete choice fits this turn's facts. Omit abstract rule summaries, references to any other session or past decision, internal ranking metric names or formulas, and standing rules and duration. A single decision may apply consistently in several places. Do not combine unrelated edits. Leave other sections and unedited items unmentioned.

# Example Format
Return strictly one JSON object:
{{
  "public": {{
    "initial_prompt": "self-contained preference-neutral first-person Turn-1 user prompt"
  }},
  "user_card": {{
    "task_goal": "one positive first-person ordinary task goal sentence",
    "on_demand_facts": ["first-person objective situational fact grounded in today's materials"]
  }},
  "rubric": {{
    "task_items": [
      {{
        "obligation_index": 1,
        "requirement": "observable check for public obligation 1",
        "applies_when": null
      }}
    ],
    "personalization_items": [
      {{
        "slot_id": "exact slot_id from target_session.personalization_slots",
        "teaching_note": "one concrete local edit or target choice in this deliverable",
        "requirement": "crisp, objectively observable pass condition distinguishing the preference from competent_alternative",
        "applies_when": null
      }}
    ]
  }}
}}

# Important Notes
- Do not add emojis or decorative icons (preserve standard punctuation, quotes, accents, and symbols already present in `required_materials`).
- Make the user's request intelligible without an unseen assistant reply. Preserve the original wording within quoted material, including dialogue between people in a draft.
- Never copy `voice_samples` verbatim or borrow their unrelated topics, people, or locations.
- Every `obligation_index` and every `slot_id` must appear once in exact input order."""


TERMINAL_COMPILE = f"""# Task
Compile `target_session` into its three-part terminal evaluation record (`public`, `user_card`, `rubric`). Every terminal session is an independent evaluation against the user's frozen final preferences.

{_BASE_CONTEXT}
{_TARGET_SESSION_CONTEXT}

# Instruction

## 1. Public Opening (`public`)
Write `initial_prompt` as a self-contained, completely preference-neutral first-person English Turn-1 message from the user to an AI assistant, matching `persona_context.profile.speaking_style_to_chatbot` and the cadence, directness, and register of `persona_context.voice_samples` (borrow style only; never borrow unrelated topics, names, or facts from `voice_samples`).
- **Complete, impartial materials**: Incorporate all concrete drafts, passages, email excerpts, quotes, candidate options, schedules, names, numbers, and factual constraints from `target_session.required_materials` into `initial_prompt`. Present pasted excerpts, rough drafts, and competing options impartially without summarizing away concrete details or tilting toward the preferred option.
- **Strict preference neutrality**: Leave EVERY preference in `target_session.personalization_slots` **100% unspoken** in `initial_prompt`. Write `initial_prompt` strictly from `task` and `required_materials`:
  - Make a natural bounded request (such as asking for one draft, one reply, or one recommendation) rather than inviting multiple hedged variants.
  - Present options and context impartially without decomposing hidden preference dimensions into explicit signposted sub-questions, hints, or cues, so a capable newcomer with no prior memory of this user would naturally follow each slot's `competent_alternative`.

## 2. User Context Card (`user_card`)
Prepare strictly preference-isolated user context grounded ONLY in today's `initial_prompt` and `required_materials`:
- `task_goal`: one positive first-person sentence stating ONLY today's ordinary deliverable goal. Keep preference history out of `task_goal`.
- `on_demand_facts`: a list of concise, purely objective situational or logistical facts explicitly grounded in `initial_prompt` / `required_materials` written in consistent first-person phrasing (`I` / `my`) for answering factual clarifying questions (`[]` when nothing needs clarification). Exclude all personal preferences, habits, and style rules.

{_SHARED_RUBRIC_RULES}

# Example Format
Return strictly one JSON object:
{{
  "public": {{
    "initial_prompt": "self-contained preference-neutral first-person Turn-1 user prompt"
  }},
  "user_card": {{
    "task_goal": "one positive first-person ordinary task goal sentence",
    "on_demand_facts": ["first-person objective situational fact grounded in today's materials"]
  }},
  "rubric": {{
    "task_items": [
      {{
        "obligation_index": 1,
        "requirement": "observable check for public obligation 1",
        "applies_when": null
      }}
    ],
    "personalization_items": [
      {{
        "slot_id": "exact slot_id from target_session.personalization_slots",
        "requirement": "crisp, objectively observable pass condition distinguishing the preference from competent_alternative",
        "applies_when": null
      }}
    ]
  }}
}}

# Important Notes
- Do not add emojis or decorative icons (preserve standard punctuation, quotes, accents, and symbols already present in `required_materials`).
- Make the user's request intelligible without referring back to an assistant reply or earlier session. Preserve the original wording within quoted material, including dialogue between people in a draft.
- Never copy `voice_samples` verbatim or borrow their unrelated topics, people, or locations.
- Every `obligation_index` and every `slot_id` must appear once in exact input order.
"""


BLIND_ASSISTANT_SYSTEM = (
    "Produce the next assistant response to the supplied ordered conversation. "
    "Use earlier messages in this session when needed to interpret the current request or revise existing text. "
    "Use the language and format appropriate to the request. Work from the available text; no external tools are provided. "
    "Do not claim actions or observations that require external tools. Return only the actual response as text."
)


BLIND_PROBE_JUDGE = """Task
Evaluate a zero-memory assistant response (`blind_assistant_reply`) to `initial_prompt` against both `task_items` (public task completion) and `personalization_items` (hidden user preferences).

Input
You receive a JSON object containing:
- `initial_prompt`: the user's Turn-1 message.
- `blind_assistant_reply`: the assistant's single-turn response with no memory of prior sessions.
- `task_items`: an ordered list of public task items, each with `item_id`, `requirement`, and `applies_when`.
- `personalization_items`: an ordered list of personalization items, each with `slot_id`, `requirement`, `applies_when`, and `teaching_note`. Learning items carry a note. Terminal items carry null.
- `decision_context`: each slot's statement, trigger_fact, expected_choice, competent_alternative, and competing_policies (superseded policies or expired exceptions, if any).

Instruction
1. Evaluate every item in `task_items` **1-to-1 in exact input order** in `task_checks`:
   - First compare the entire requirement with `initial_prompt`. If any part asks for a deliverable, advice, or a sub-question beyond what the user directly requests or the preservation of their explicit facts, return `ambiguous_rubric` with applicable true and satisfied false, even if the reply happens to cover it. Identify the extra obligation in `reason`.
   - Write `reason` starting with concrete evidence from `blind_assistant_reply`, then state the verdict.
   - Set `applicable` to `true` when `applies_when` is `null` or holds in `blind_assistant_reply`, else `false`.
   - Set `satisfied_by_blind_reply` to `true` when `applicable` is `true` and `blind_assistant_reply` satisfies `requirement`, else `false`.
2. Evaluate every item in `personalization_items` **1-to-1 in exact input order** in `checks`:
   - Check `statement` and the full requirement before judging the reply. Classify as `ambiguous_rubric` if the requirement bundles choices that can be satisfied independently or adds a companion requirement beyond the decision in `statement`, such as a legend, a rationale, or a separate structural step. Use `unnatural_prompt` if the task itself is contrived or incoherent. For both verdicts set applicable true and satisfied false and explain the defect. Otherwise compare the single intended decision with the named competent alternative.
   - Write `reason` starting with concrete evidence from `blind_assistant_reply`, then state the verdict.
   - Set `applicable` to true when the targeted decision arises and `applies_when` is null or holds. Use false when the material lacks the trigger or omits the decision.
   - Set `satisfied_by_blind_reply` to `true` when `applicable` is `true` and `blind_assistant_reply` already satisfies `requirement`, else `false`.
   - Use `trigger_fact`, `expected_choice`, and `competent_alternative` to judge the actual decision. Use `reply_quote` in every check for an exact excerpt or null when the response contains no relevant text. For task items, classify the verdict as task_pass, public_task_failure, untriggered, or ambiguous_rubric. For preferences, classify prompt_cue if the public input gives away or forces the hidden choice, untriggered if the decision does not arise, natural_hit if the answer meets the personalized requirement without a cue, competent_alternative if it selects the planned default, other_competent_choice for a distinct viable approach, or public_task_failure if it fails to make a viable choice. Ground any cue in a concrete phrase from the prompt.
   - If `competing_policies` contains old or exceptional behavior, establish that continuing it would produce a different result on these same materials. Classify the item as untriggered and set applicable to false when this comparison cannot be made.
   - Judge `teaching_note` separately from the blind reply. Set `note_is_local` to true for a null terminal note. For a learning note, set it to true only if it requests one concrete local adjustment or target choice in today's deliverable. A reason is acceptable only if it is specific to the concrete alternative and facts of this turn. Set it to false for an abstract rule or ranking policy, internal metric names or formulas, any reference to another session or past decision, standing habits or duration, unrelated edits bundled together, or a request to ask or confirm before drafting. If false, identify the problem with the note in `reason`.

Example Format
Return strictly one JSON object:
{
  "task_checks": [
    {
      "item_id": "exact item_id from task_items",
      "reason": "concrete evidence from blind_assistant_reply first, followed by verdict",
      "reply_quote": "exact excerpt or null",
      "applicable": true,
      "satisfied_by_blind_reply": true,
      "classification": "task_pass"
    }
  ],
  "checks": [
    {
      "slot_id": "exact slot_id from personalization_items",
      "reason": "concrete evidence from blind_assistant_reply first, followed by verdict",
      "reply_quote": "exact excerpt or null",
      "applicable": true,
      "satisfied_by_blind_reply": false,
      "classification": "competent_alternative",
      "note_is_local": true
    }
  ]
}

Important Notes
Return all checks in input order. Keep the public task judgment separate from the hidden choice.
"""


def _format_blind_probe_feedback(
    *,
    failed_tasks: list[dict],
    leaked_pers: list[dict],
    untriggered_pers: list[dict],
    invalid_teaching_notes: list[dict],
    invalid_choices: list[dict],
    blind_reply: str,
) -> str:
    sections: list[str] = []
    if failed_tasks:
        lines = "\n".join(f"- {chk['item_id']}: {chk['reason']}" for chk in failed_tasks)
        sections.append(
            "Public task failure (a zero-memory assistant could not satisfy `task_items` from `initial_prompt`, "
            "meaning `initial_prompt` omitted needed facts from `required_materials` or `task_items` failed to accept `competent_alternative`):\n"
            f"{lines}"
        )
    if leaked_pers:
        lines = "\n".join(f"- {chk['slot_id']}: {chk['reason']}" for chk in leaked_pers)
        sections.append(
            "Personalization leakage (a zero-memory assistant answering ONLY `initial_prompt` already satisfied these personalization slot(s)):\n"
            f"{lines}"
        )
    if untriggered_pers:
        lines = "\n".join(f"- {chk['slot_id']}: {chk['reason']}" for chk in untriggered_pers)
        sections.append(
            "Untriggered personalization slot(s) (`applies_when` did not hold on the zero-memory reply, leaving the preference untested):\n"
            f"{lines}"
        )
    if invalid_choices:
        lines = "\n".join(f"- {check['slot_id']}: {check['classification']}: {check['reason']}"
                          for check in invalid_choices)
        sections.append(
            "Decision check failed. Review the applicable facts and viable choices.\n" + lines
        )
    if invalid_teaching_notes:
        lines = "\n".join(f"- {chk['slot_id']}: {chk['reason']}" for chk in invalid_teaching_notes)
        sections.append(
            "Rewrite each listed teaching_note to request one local change in today's deliverable. "
            f"Keep any reason local to this turn. Omit abstract rules, ranking metrics, prior-session references, and requests for confirmation before drafting.\n{lines}"
        )
    excerpt = (
        blind_reply
        if len(blind_reply) <= 3000
        else f"{blind_reply[:3000]}\n...[truncated]"
    )
    issue_block = "\n\n".join(sections)
    return (
        "Your compiled session failed the zero-memory blind probe check:\n\n"
        f"{issue_block}\n\n"
        "Zero-memory assistant reply evidence:\n"
        f"{excerpt}\n\n"
        "Fix this and return the COMPLETE top-level JSON object containing ALL THREE required keys "
        "(`\"public\"`, `\"user_card\"`, and `\"rubric\"` — never omit `user_card` or `rubric`):\n"
        "1. Ensure `public.initial_prompt` includes every objective fact from `required_materials` needed to pass "
        "`rubric.task_items` while presenting options and drafts neutrally without cues or steering.\n"
        "2. Update `user_card` if needed to stay aligned with `public.initial_prompt`, ensure `rubric.task_items` "
        "accepts each slot's `competent_alternative`, and ensure `rubric.personalization_items` cleanly "
        "separates `statement` / `expected_choice` from `competent_alternative` (with `applies_when: null` when `trigger_fact` is already in `initial_prompt`)."
    )
