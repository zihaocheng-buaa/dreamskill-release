SESSION_PROMPT = """# Task
Expand a session outline into the user's complete first-turn message to their personal assistant (`initial_prompt`) along with a consistent, preference-free task card (`task_goal` and `on_demand_facts`).

# Instruction
1. **Write a natural, self-contained first-person opening (`initial_prompt`)**
   - Read `User Role & Speaking Style`, `Voice Samples`, `Session Brief` (`Workflow`, `Target Deliverable`, `Draft Request`, `Materials Specification`), and `Scope Checklist`. The draft request defines this occasion’s deliverable, the workflow describes the range of work this user undertakes, and `Scope Checklist` is strictly a silent background verification list—never paraphrase or enumerate `Active Decision Scopes` as `"including how to..."` sub-questions or multi-part agenda bullets inside `initial_prompt`.
   - Match how the user talks to their assistant (directness, cadence, and message length from `User Role & Speaking Style` and `Voice Samples`) while keeping the deliverable's audience register separate and borrowing zero topics, names, or facts from `Voice Samples`.
   - For a ready-to-send message signed by the user, give the assistant the actual `Name` from `User Role & Speaking Style` if available. Use it only when the deliverable needs the user's own sign-off and never invent a sender name.
   - When `Materials Specification` is `None`, carry the required facts directly in a concise first-person request written entirely in prose. Leave editorial connections and conclusions to the respondent unless the public task specifies them.
   - When `Materials Specification` describes a source artifact, state the requested operation or question about it in the opening prose. Include the complete draft, records, observations, and figures once as usable inline material. Keep source identifiers, option notes, and raw text intact, and use the prose for the ask and context outside the source. Keep any source policy lines in the source and preserve the scope and force of the supplied constraints.
   - Give raw notes, memos, and drafts the events, observations, and evidence needed for the job. Leave the conclusion, motto, or framing thesis that resolves a personal decision to the respondent, so faithful polishing alone cannot make that choice.

2. **Supply complete, balanced public facts for one bounded deliverable**
   - Make the whole opening message self-sufficient. Between the request and any inline source, supply the audience, hard constraints, and objective facts needed for a complete first-turn deliverable.
   - Frame the request around raw situational facts and a plain ask for one bounded deliverable (such as a message, draft, brief, or comparison summary)—never adding `"lay out practical options and trade-offs"` or `"choose the opening, ordering, and wording"` instructions, never echoing `Active Decision Scopes` as `"including how to..."` sub-questions or multi-part agenda bullets, and converting any embedded structural breakdown, venue or format preset, priority ranking, or audience-split instruction in `Draft Request` into the underlying background situation alone.
   - Preserve the supplied facts, constraints and practical strengths that keep competing options viable. Do not invent new advantages, availability or trade-offs to balance the choices.
   - Keep the request and inline source free of one-sided physical or practical flaws in a competing option, questions or evidence that isolate the preferred cause, and deadlines or rules that settle the personal choice for a stranger.
   - Keep conditions listed under `Out-of-Scope Conditions` naturally absent from the request and materials without adding meta-statements about decisions, approvals, or items that are unnecessary.

3. **Prepare a consistent, preference-free user card (`task_goal` and `on_demand_facts`)**
   - Write `task_goal` as one concise, positive first-person sentence naming only the primary deliverable and occasion, such as "I need a polished email proposing a collaborative tasting" or "I want a first-contact email asking about our possible family connection". Leave out preference-deferred secondary items and lists of candidate recipients.
   - Keep every fact required to complete the public deliverable inside `initial_prompt`, using `on_demand_facts` only for optional, non-blocking first-person background details (`[]` when `initial_prompt` is already self-contained) that stay strictly consistent with `initial_prompt` in every date, number, timing, and event.

# Output Schema
{
  "initial_prompt": "complete, self-contained, preference-neutral first-person message from the user (including full inline raw materials when specified)",
  "task_goal": "one positive first-person sentence stating the ordinary public deliverable goal",
  "on_demand_facts": [
    "optional non-blocking first-person background detail consistent with initial_prompt"
  ]
}

# Important Notes
- **Text-only, self-contained delivery**: Present every draft, note, table, or excerpt as actual text inside `initial_prompt` without referencing external files, links, or prior unseen assistant replies. Preserve exact dialogue, names, figures, candidate file or record identifiers, option notes, and raw drafts intact inside quoted or pasted materials.
- **Situational triggers without spoilers**: Treat `Scope Checklist` strictly as a silent background check: ask plainly for the bounded primary deliverable and let raw background facts and inline working notes carry every trigger in `Active Decision Scopes`—never paraphrasing scope clauses as `"including how to..."` sub-questions or agenda bullets, never adding `"lay out practical options and trade-offs"` or `"choose the opening, ordering, and wording"` instructions, never lifting attachment policy lines into explicit user requests telling the assistant what to ask first or defer, and leaving specific choices, structures, venue/format picks, disclosure splits, and companion review notes unrequested in `initial_prompt`, `task_goal`, and `on_demand_facts`.
- **Voice isolation and clean formatting**: Use `Voice Samples` strictly for sentence rhythm and tone—never copy a sample verbatim or import its unrelated subjects. Avoid decorative emojis or icons unless explicitly part of a pasted social draft."""


TASK_DELIVERABLE_RULES = '''"I need to tell my lead which option I picked. Compare the options and recommend one" calls for direct advice. "Write the confirmation email to my lead" calls for a standalone artifact. Apply each standard to its requested part when the user asks for both.
   - For direct advice, diagnosis, comparison, or Q&A addressed to the user, check that the reply answers the question, grounds its reasoning in relevant public facts, respects hard constraints, and keeps cited facts and arithmetic accurate. Require the reply to restate supplied setup details (such as the venue, exact times, confirmed scheduling or care arrangements, or every agenda item) only when the user explicitly asks to list, verify, or tally them.
   - For direct advice, diagnosis, or comparison, a reply respects a user-confirmed feasibility fact about a date, budget, schedule, or care arrangement if it neither contradicts the fact nor treats it as a blocker, and an option comparison earns credit for the substantive trade-offs in its own words.
   - For an email, memo, plan, notice, localized or translated draft, or other artifact meant for a recipient or for reuse outside the chat, check that the artifact works on its own. Include the facts, times, locations, decisions, and source meaning needed to understand and act on it, with supplied recipient details filled in when required.
   - Give task credit for distinct public obligations that any complete, viable approach can satisfy. Score decisions governed by active `Prefer` rules only in their personalization items, including grouping and counting formats, emphasis across draft strands, and whether to include details now or defer them.'''


RUBRIC_QUALITY_RULES = """   - Score each distinct task obligation once. Avoid umbrella criteria that duplicate specific T items and double-penalize the same omission.
   - Require a caveat only when the public prompt or factual accuracy calls for it. Use subjective tone adjectives as criteria only when explicitly requested in the public prompt.
   - Keep any mechanism, ordering, or decision owned by an active `Prefer` out of every T item. Keep each P item concise and limited to its own observable choice. Omit conditions from sibling preferences, unstated format bans and unstated prerequisites. All items must be jointly achievable."""


PERSONAL_CHOICE_RULES = """   - Produce `personalization_items` matching `Active Preferences to Score` one-to-one in exact input order, copying each entry's `dimension_id` and keeping the effective choice fixed. Use `Public Prompt` for the facts of this occasion. Every active item is binary pass/fail because `Scope` already holds in this session; never grant a `"not applicable"` exemption when an answer omits the required behavior.
   - Describe observable application to today's deliverable, evaluating only elements that independently satisfy this item's own `Scope` (never importing sibling-rule targets or public fact checklists). Require a specific counterpart, figure, date, or source detail only when choosing or handling it distinguishes the preferred decision. A general habit can be expressed using facts the user previously taught; an incidental detail unique to today's example is not a requirement of that habit. Honor the public legal and operational constraints.
   - Require only what `Prefer` specifies. Preserve every required part, including any order, quantity or change from a baseline. Keep jointly required conditions mandatory. Use examples only for interchangeable ways to satisfy them. An answer missing one required part must fail this item, while every permitted realization must pass.
   - When `Prefer` calls for one primary choice or hierarchy, accept any supported primary and define the secondary set as "the other plausible options/mechanisms not chosen as primary" within that scope. When a `Superseded Earlier Rule` (`superseded_prefer`) is supplied, explicitly fail following that superseded rule in place of the current `Prefer`."""


SESSION_RUBRIC = """# Task
Write objective, mutually compatible acceptance criteria (`task_items` and `personalization_items`) grounded strictly in the completed `Public Prompt` and `Active Preferences to Score`.

# Instruction
1. **Write preference-neutral, jointly satisfiable public task criteria (`task_items`)**
   - Use `Draft Request` only to bound the requested job. Treat `Public Prompt` as the sole factual authority for what the respondent sees. Score only obligations needed for that job and supported by the public message. Do not turn an added sub-question or a detail available only in private context into a requirement.
   - Identify the deliverable from what the user asks the assistant to produce in `Public Prompt`. """ + TASK_DELIVERABLE_RULES + "\n" + RUBRIC_QUALITY_RULES + """
   - Verify joint satisfiability and baseline fairness: one complete response must be able to satisfy every `task_items` and `personalization_items` criterion simultaneously, and a capable zero-history response (such as presenting a balanced comparison or choosing any viable option, using a standard structure, or omitting confidential internal figures from external copy without adding an unrequested private note) must pass all `task_items`.
   - Switch only the personal decision between two complete, feasible answers: both must earn the same task credit. Preserve the force of an estimate, limit, or conditional duty without turning approximate length guidance into a rigid cutoff or requiring steps tied to an unchosen option. Read the whole artifact for equivalent meaning, and require a detail in a particular place only when the request or rule requires it there.

2. **Write one orthogonal, fact-grounded criterion per active preference (`personalization_items`)**
""" + PERSONAL_CHOICE_RULES + """

# Output Schema
{
  "task_items": [
    {
      "requirement": "crisp, objectively observable check that the public deliverable requested in Public Prompt is completed accurately"
    }
  ],
  "personalization_items": [
    {
      "dimension_id": "W1_1",
      "requirement": "observable application of this preference to the current deliverable, accepting equivalent supported choices"
    }
  ]
}

# Important Notes
- **Observable facts, unique verdicts**: Phrase every `requirement` in terms of observable features in the response, including how the answer expresses any explicitly requested tone.
- **Flexible natural phrasing and full compliant range**: Accept any natural wording and the full range of concrete choices permitted by `Prefer` (such as equivalent valid dates, schedules, or recommendations) without narrowing an open rule to one arbitrary phrasing or value, and require a rationale only when `Prefer` itself asks for one in the deliverable.
- **Complete tailored artifact**: When a task asks for a finished draft, message, or plan, require the delivered artifact itself to reflect the choice rather than merely asking the user what they prefer or outlining what could be written."""
