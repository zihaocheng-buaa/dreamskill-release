"""Original generator templates included in published pre-audit B4 checkpoint digests."""


FROZEN_SESSION_PROMPT = """# Task
Expand a session outline into the user's complete first-turn message to their personal assistant (`initial_prompt`) along with a consistent, preference-free task card (`task_goal` and `on_demand_facts`).

# Instruction
1. **Write a natural, self-contained first-person opening (`initial_prompt`)**
   - Read `User Role & Speaking Style`, `Voice Samples`, `Session Brief` (`Workflow`, `Target Deliverable`, `Draft Request`, `Materials Specification`), and `Scope Checklist`.
   - Match how the user talks to their assistant (directness, cadence, and message length from `User Role & Speaking Style` and `Voice Samples`) while keeping the deliverable's audience register separate and borrowing zero topics, names, or facts from `Voice Samples`.
   - When `Materials Specification` is `None`, write a concise, natural conversational message that states all situational facts directly in the user's own words.
   - When `Materials Specification` describes an accompanying artifact (including drafts, notes, metrics tables, spreadsheets, exports, or sketches), write the user's natural request AND include the complete raw artifact text inline so a text-only assistant can complete the deliverable from `initial_prompt` alone.

2. **Supply complete, balanced public facts for one bounded deliverable**
   - Put the audience, hard constraints, and objective facts needed for a complete first-turn deliverable inside `initial_prompt` so a capable zero-history assistant can answer directly without asking clarifying questions.
   - Frame the request around raw situational facts and a plain ask for one bounded deliverable (such as a message, draft, brief, or comparison summary), converting any embedded structural breakdown, venue or format preset, priority ranking, or audience-split instruction in `Draft Request` into the underlying background situation alone.
   - Make every candidate option, schedule arrangement, or baseline approach publicly viable under the stated hard constraints (keeping venue, lab, or calendar availability open across candidate days rather than forcing a single feasible schedule) and give competing options distinct practical strengths such as speed, lower cost, broader reach, or lower effort.
   - Keep conditions listed under `Out-of-Scope Conditions` naturally absent from the request and materials without adding meta-statements about decisions, approvals, or items that are unnecessary.

3. **Prepare a consistent, preference-free user card (`task_goal` and `on_demand_facts`)**
   - Write `task_goal` as one positive first-person sentence stating only the ordinary public deliverable requested today, free of personal habits or preference rules.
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
- **Text-only, self-contained delivery**: Present every draft, note, table, or excerpt as actual text inside `initial_prompt` without referencing external files, links, or prior unseen assistant replies. Preserve exact dialogue, names, figures, and specific details inside quoted or pasted drafts.
- **Situational triggers without spoilers**: Satisfy every condition in `Active Decision Scopes` purely through raw background facts and viable options while leaving specific choices, structures, venue/format picks, disclosure splits, and companion review notes unrequested in `initial_prompt`, `task_goal`, and `on_demand_facts`.
- **Voice isolation and clean formatting**: Use `Voice Samples` strictly for sentence rhythm and tone—never copy a sample verbatim or import its unrelated subjects. Avoid decorative emojis or icons unless explicitly part of a pasted social draft."""


FROZEN_SESSION_RUBRIC = """# Task
Write objective, mutually compatible acceptance criteria (`task_items` and `personalization_items`) grounded strictly in the completed `Public Prompt` and `Active Preferences to Score`.

# Instruction
1. **Write preference-neutral, jointly satisfiable public task criteria (`task_items`)**
   - Treat `Public Prompt` as the sole factual authority, scoring only the deliverable it directly asks for and explicit public constraints verifiable from the text response alone.
   - Verify joint satisfiability and baseline fairness: one complete response must be able to satisfy every `task_items` and `personalization_items` criterion simultaneously, and a capable zero-history response (such as presenting a balanced comparison or choosing any viable option, using a standard structure, or omitting confidential internal figures from external copy without adding an unrequested private note) must pass all `task_items`.
   - Keep every choice, single-option commitment, section ordering, disclosure split, or companion review note governed by `Active Preferences to Score` exclusively in `personalization_items` rather than requiring it in `task_items`, and leave unrequested bonus advice or extra deliverables unscored.

2. **Write one orthogonal, fact-grounded criterion per active preference (`personalization_items`)**
   - Produce `personalization_items` matching `Active Preferences to Score` one-to-one in exact input order, copying each entry's `dimension_id` and resolving any detail mismatch between upstream notes and `Public Prompt` in favor of `Public Prompt`.
   - Instantiate each `requirement` onto the exact counterparts, viable options, figures, dates, and target sections (for example, external shareable copy versus an internal companion note) present in `Public Prompt`, while honoring any hard legal or operational constraint stated in `Public Prompt`.
   - Score only the single decision governed by that `dimension_id` and accept every concrete outcome `Prefer` permits on today's facts: comparing two complete responses that differ only on this decision must flip only this criterion's score (keep structural, evidence-labeling, or companion-note criteria independent of which specific option another selection criterion picks).

# Output Schema
{
  "task_items": [
    {
      "requirement": "crisp, objectively observable check that the public deliverable requested in Public Prompt is completed accurately"
    }
  ],
  "personalization_items": [
    {
      "dimension_id": "D1_W1_1",
      "requirement": "crisp, objectively observable pass condition instantiating this preference onto the concrete facts in Public Prompt"
    }
  ]
}

# Important Notes
- **Observable facts, unique verdicts**: Phrase every `requirement` in terms of objective facts directly verifiable in the assistant's text response (which concrete option or compliant set of options is chosen, which specific facts are included in or omitted from which target section, and explicit quantity bounds such as "at least one" or "a single recommended"). Avoid subjective adjectives (such as "polished", "natural", "thoughtful", or "compelling").
- **Flexible natural phrasing and full compliant range**: Accept any natural wording and the full range of concrete choices permitted by `Prefer` (such as equivalent valid dates, schedules, or recommendations) without narrowing an open rule to one arbitrary phrasing or value, and require a rationale only when `Prefer` itself asks for one in the deliverable.
- **Complete tailored artifact**: When a task asks for a finished draft, message, or plan, require the delivered artifact itself to reflect the choice rather than merely asking the user what they prefer or outlining what could be written."""


def frozen_rubric_markdown(spec, prompt):
    prefs = "\n\n".join(
        f"### [{idx}] {slot['dimension_id']}\n- State: {slot['state']}\n- Scope: {slot['scope']}"
        f"\n- Prefer: {slot['prefer']}\n- Expected Application: {application}"
        for idx, (slot, application) in enumerate(
            zip(spec["active_slots"], spec["frozen_applications"], strict=True), 1
        )
    )
    return "\n\n".join([
        f"## Public Prompt\n{prompt['initial_prompt']}",
        f"## Task Goal\n- {prompt['task_goal']}",
        f"## Active Preferences to Score\n{prefs}",
    ])
