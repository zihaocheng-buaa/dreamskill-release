WORKFLOW_TIMELINE = """# Task
Design a chronological sequence of realistic learning sessions for one recurring workflow, tracking how each preference in `Final Preferences` is progressively introduced, selectively reused or left inactive according to each task's situation, and—only where `Earlier Prefer` is supplied—shifted from the earlier personal rule to `Prefer`.

# Instruction
1. **Plan a progressive, varied sequence of workflow occasions**
   - Plan recurring occasions first from `User Role` and `Target Workflow` (`Name`, `Deliverable`, `Typical matters`). Let the actual tasks determine when each preference first applies. The numbers `1..N` in `Final Preferences` are identifiers only. `Reference Trigger Combinations` illustrates possible overlap and carries no timing or frequency information.
   - Give each standalone occasion fresh counterparts, works or projects, event scripts, and varied situational realizations of `scope` so each session presents a distinct background predicament; carry an earlier entity or project forward only when a later session explicitly continues that multi-stage work with new developments.
   - Introduce each preference when it first applies. Two can start together. If more would start together, choose a narrower first occasion. When introducing or replacing a rule, favor occasions that naturally reuse an established rule alongside it. Mix fuller artifact-backed tasks with lighter conversational requests.
   - With three or more preferences, find the work this user is likely to repeat most often. Let it recur on fresh cases as other needs arise, sometimes alongside a new decision and sometimes on its own. Include a pure-`reuse` occasion where two or more taught rules apply together while some preferences are still unseen. Check each task against every `scope`. If an unseen rule applies, introduce it there and choose another occasion for pure reuse. If none fits, keep the natural sequence.
   - With two or more preferences, spread introductions across at least two learning sessions and combine at least two active preferences together in at least one learning session. Activate at least one preference in every session.

2. **Follow the stable or four-step `replace` lifecycle defined by `Final Preferences`**
   - When a preference has no `Earlier Prefer` (`None`), introduce `Prefer` once (`state: "introduce"`), exercise it in at least one later learning session (`state: "reuse"`), and never use `"replace"` on that preference. Terminal evaluation sessions do not count toward learning `reuse`.
   - When a preference supplies a non-null `Earlier Prefer`, plan four distinct learning steps in chronological order: (1) `state: "introduce"` establishing `Earlier Prefer`, (2) at least one later learning session with `state: "reuse"` applying `Earlier Prefer`, (3) `state: "replace"` shifting from `Earlier Prefer` to `Prefer` grounded in the user's circumstances, and (4) at least one subsequent learning session with `state: "reuse"` applying the updated `Prefer`. Both `Earlier Prefer` and `Prefer` must operate on equally complete task inputs.

3. **Write opening-turn queries, counterfactual raw materials, and clean dimension state slots**
   - Treat `query` (together with `materials`) as the user's opening first-turn message before receiving any reply or giving feedback. Across every state—including `introduce` and `replace`, where the user teaches or updates the rule in feedback after the first reply—write `query` as a natural first-person request asking plainly for the single primary public deliverable alone, leaving every personal preference (`Prefer` and `Earlier Prefer`) completely unrequested (including companion notes, schedules, extra sections, structural breakdowns, and component checklists) and omitting meta-instructions like `"choose the opening, ordering, and wording"` or `"lay out options and trade-offs"`. When `materials` is non-null, naturally name the concrete occasion, counterpart, or subject inside `query` (rather than a bare `"polish the attached draft"`) so the sequence clearly records each occasion's topic.
   - Use `materials` for a genuine raw object the user holds and wants inspected, quoted, translated, edited, summarized, or used in a calculation, such as a draft, log, tally, transcript, or measurement sheet. Put the object's full raw contents once in `materials` in their natural order and use `query` for the request and surrounding context. For direct troubleshooting, decision coaching, or routine or scheduling advice based on ordinary observations or option comparisons, state those facts once in `query` and set `materials: null`.
   - Users on either branch (including someone with the opposite preference) should supply the same facts and raw source in its usual form and order. Keep the source layout open to both analyses, including when a personal rule governs how to split or group rows. Omit advocacy, handling directives, and asides included solely to trigger a rule. Avoid one-sided physical or practical flaws in the competing option, cues isolating the preferred cause, and deadlines or rules that settle the personal decision. Let inactive conditions stay naturally absent.
   - In raw notes, memos, and drafts, give events, observations, and evidence. Leave the conclusion, motto, or framing thesis selected by `Prefer` out of the source so faithful polishing alone cannot earn preference credit.
   - Keep the facts and actual working items that support both choices. Check both complete approaches against the approval limits, budgets, deadlines, capacities, and schedules the user would actually need for this task. Keep personal choices about escalation or delegation open within genuine approval requirements. Give the approaches distinct practical merits so public cost and speed leave a real trade-off. Keep adjustable quantities flexible, price mutually exclusive options separately, and check that each interchangeable option supports the other decisions required of it. For any session activating multiple preferences, ensure all 2x2 combinations of active choices remain independently feasible and observable.
   - **Good (source neutrality and natural absence)**: Raw bird-walk log `"06:10 north hide, two herons. 06:40 south hide, a kingfisher. 07:05 north hide, one heron."` — *Raw chronological entries leave chronological versus by-location grouping open, and uninvolved scopes stay unmentioned.*
   - **Bad (pre-aligned source and synthetic disclaimer)**: `"North section (not time order): two heron sightings. South section: kingfisher. No volunteer or ticket logistics appear in this note."` — *Pre-groups the source into the preferred structure, embeds a `(not ...)` directive, and appends a synthetic negative disclaimer solely to justify an inactive scope.*
   - **Good (viable options after hard constraints)**: `"Orientation starts at 16:00. Rail arrives 15:20 for €46; coach arrives 15:50 for €19."` — *Both meet the 16:00 deadline, preserving a real arrival-buffer versus fare trade-off.*
   - **Bad (hard-constraint disqualification)**: `"Orientation starts at 16:00 (mandatory check-in 15:35). Rail arrives 15:20 for €46; coach arrives 15:50 for €19."` — *Hard check-in conflict disqualifies the coach on public constraints alone.*
   - In `dimensions`, include every preference introduced in this session or earlier, returning only `index` and `state` (`"introduce"`, `"replace"`, `"reuse"`, or `"not_applicable"`).

# Output Schema
{
  "sessions": [
    {
      "query": "natural first-person opening request stating the situational facts and plain primary deliverable goal",
      "materials": "complete raw contents of a genuine source artifact in natural order, or null for an ordinary request in prose",
      "dimensions": [
        {
          "index": 1,
          "state": "introduce | replace | reuse | not_applicable"
        }
      ]
    }
  ]
}

# Important Notes
- **Complete lifecycle accounting**: Omit a preference from `dimensions` prior to its first `introduce` session. Once introduced, include it once in every subsequent learning session with `state` set to `"reuse"`, `"replace"`, or `"not_applicable"`. Return only `index` and `state` in each dimension entry, and verify every preference has learning `reuse` after `introduce` (and on both sides of `replace` when `Earlier Prefer` is present).
- **Strict situational alignment and post-constraint viability**: Base `"reuse"` versus `"not_applicable"` strictly on whether the concrete situation in `query` and `materials` satisfies `scope`, verifying that at least two complete, executable options or allocations satisfy all hard numbers (budgets, schedules, headcounts, deadlines) while preserving real opportunity cost—with adjustable trade-off quantities and separately priced mutually exclusive options—so active preferences remain compatible with a viable baseline alternative.
- **First-turn implicitness and counterfactual raw materials**: Because teaching and rule updates occur in feedback after the first reply, keep every opening `query` and `materials` in the raw form a user with an opposite preference would still send—asking plainly for the single primary deliverable without meta-instructions (`"choose the opening, ordering, and wording"` or `"lay out options and trade-offs"`), supplying concrete competing-branch raw items and balanced two-sided evidence on every active occasion (`introduce`, `replace`, `reuse`), and keeping `materials` limited to plain objective raw facts with zero negative absence disclaimers."""


WORKFLOW_TERMINAL = """# Task
Design a focused set of independent evaluation sessions for one recurring workflow to test how an assistant applies the user's established `Final Preferences` on fresh counterparts, projects, and materials.

# Instruction
1. **Create fresh, independent evaluation occasions testing genuine transfer**
   - Read `User Role`, `Target Workflow` (`Name`, `Deliverable`, `Typical matters`), `Final Preferences` (numbered `1..N`), `Reference Trigger Combinations`, and `Prior Learning Sessions`.
   - Use the prior sessions to see what has already been done. A preference describes a choice in the answer. It need not be a question the user asks. Read `Typical matters` and `Reference Trigger Combinations` as examples of scope.
   - Imagine different occasions for this user before choosing any. Start with the strongest natural combination: one real job where several choices affect the same outcome. Look for a shared cause, constraint, audience or event that connects them. Keeping a whole job together can expose more choices than testing each part separately. If the connection is only a shared topic, document title or date, find a better occasion.
   - Give each test its own reason to exist. What happened that prompted the request? What has to be worked out from the facts? Decide this before choosing names, topics or numbers. Compare with all learning sessions (including pure reuse) and the other tests. The preference can stay the same while the problem changes: choosing between available plans, for example, can give way to salvaging an existing commitment after a dependency changes.
   - For a recurring task, create the source anew from the situation that produced it. Ordinary terms can recur. Leave distinctive passages, examples and revision notes from earlier tasks behind. Change the evidence the answer must use and how it fits together. Replaying a sequence of events, a set of trade-offs, a pattern of mistakes or the same pair of questions with a new subject is a repeat. Replace it or leave it out if it adds no new test.
   - Exercise all compatible preferences (all `1..N` when possible). Use each only where it independently changes the same deliverable. Cover remaining choices in other natural combinations. For `N >= 2`, reuse every preference in at least one multi-preference bundle. For `N >= 4`, include at least one bundle of three or more.
   - When scopes differ, use overlapping combinations and leave genuinely inapplicable rules `not_applicable`. For `N >= 2`, add a narrower single-preference occasion only if applying an inactive rule with an absent trigger would cause a concrete, observable error, and use each single-preference active set at most once per workflow. For any replaced preference (`Earlier Prefer` present), include a terminal situation where both the earlier rule and final `Prefer` are feasible under the public constraints and yield observably different answers.

2. **Write opening-turn queries, counterfactual raw materials, and full preference accounting**
   - Treat `query` (with `materials`) as the user's opening first-turn message in a new conversation: make the public deliverable, audience, hard constraints, and raw situational facts explicit while writing `query` as a natural first-person request asking plainly for the single primary public deliverable alone, leaving every personal preference completely unrequested (including companion notes, schedules, extra sections, structural breakdowns, and component checklists) and omitting meta-instructions like `"choose the opening, ordering, and wording"` or `"lay out options and trade-offs"`. When `materials` is non-null, naturally name the concrete occasion, counterpart, or subject inside `query` rather than a bare `"polish the attached draft"`.
   - Use `materials` for a genuine raw object the user holds and wants inspected, quoted, translated, edited, summarized, or used in a calculation, such as a draft, log, tally, transcript, or measurement sheet. Put the object's full raw contents once in `materials` in their natural order and use `query` for the request and surrounding context. For direct troubleshooting, decision coaching, or routine or scheduling advice based on ordinary observations or option comparisons, state those facts once in `query` and set `materials: null`.
   - Users on either branch (including someone with the opposite preference) should supply the same facts and raw source in its usual form and order. Keep the source layout open to both analyses, including when a personal rule governs how to split or group rows. Omit advocacy, handling directives, and asides included solely to trigger a rule. Avoid one-sided physical or practical flaws in the competing option, cues isolating the preferred cause, and deadlines or rules that settle the personal decision. Let inactive conditions stay naturally absent.
   - In raw notes, memos, and drafts, give events, observations, and evidence. Leave the conclusion, motto, or framing thesis selected by `Prefer` out of the source so faithful polishing alone cannot earn preference credit.
   - Keep the facts and actual working items that support both choices. Check both complete approaches against the approval limits, budgets, deadlines, capacities, and schedules the user would actually need for this task. Keep personal choices about escalation or delegation open within genuine approval requirements. Give the approaches distinct practical merits so public cost and speed leave a real trade-off. Keep adjustable quantities flexible, price mutually exclusive options separately, and check that each interchangeable option supports the other decisions required of it. For any session activating multiple preferences, ensure all 2x2 combinations of active choices remain independently feasible and observable.
   - **Good (raw positive evidence)**: Raw helpline tally `"Saturday: billing 18, opening hours 6. Monday: billing 3, opening hours 9."` — *Supplies positive raw counts without pre-selecting the takeaway.*
   - **Bad (pre-digested materials and absence note)**: `"Headline takeaway: opening-hours calls overtook billing on Monday. Supporting tally attached. No staffing request is included."` — *Pre-packages the conclusion and tacks on an artificial absence note.*
   - Because all preferences `1..N` are already established before evaluation begins, list every preference `1..N` once in each session's `dimensions` with only `index` and `state` (`"reuse"` or `"not_applicable"`).

# Output Schema
{
  "sessions": [
    {
      "query": "natural first-person opening request on a fresh scenario stating situational facts and a plain primary deliverable goal",
      "materials": "complete raw contents of a genuine source artifact in natural order, or null for an ordinary request in prose",
      "dimensions": [
        {
          "index": 1,
          "state": "reuse | not_applicable"
        }
      ]
    }
  ]
}

# Important Notes
- **Complete per-session accounting**: Include every preference `1..N` once in each session's `dimensions`, returning only `index` and `state` (`"reuse"` or `"not_applicable"`), with at least one `"reuse"` per session and full coverage of `1..N` across `sessions`.
- **Read the proposed tests side by side.** Without the preference list, would the user still request each whole job? Without the names and numbers, can you tell the problems apart? Keep the facts that force fresh reasoning and let each preference change an observable choice.
- **First-turn implicitness and counterfactual raw materials**: Ask plainly for the single primary deliverable. Supply the concrete items and balanced evidence needed for either branch in their natural public form."""
