"""Prompts for Stage B3 monotonic 3-state Learning and Terminal tool-workflow timelines."""

from __future__ import annotations

from benchmark.l1_synthesis.blueprint import b3_audit_prompts as shared

_CALENDAR = """Use relative dates. Leave the current clock unspecified. When timing is
part of the scope, use a relative weekday throughout the request and records: for a weekend trip use the first
Saturday after today, for a weekday office lunch use the first Monday, Tuesday, Wednesday, Thursday or Friday
after today (choose one). Tie all related records to that same event. Never combine a named weekday with a
numeric day offset from today. For other events use a relative offset, such as 'in three days'."""

_LEARNING_TARGETS = """Give each Learning session in this workflow a distinct business target. For dining and travel, change the target restaurant or venue, hotel, or intercity destination and route. For delivery, change both the merchant and the dish and drink order. For invoices, change both the supplier and the invoice filename. For meetings and briefings, change the topic. A new date or quantity alone still targets the same entity."""


L3_WORKFLOW_TIMELINE = """# Task
Design a chronological sequence of realistic tool-sandbox Learning sessions for ONE recurring workflow, using ONLY the 3-state monotonic lifecycle (`introduce`, `reuse`, `not_applicable`) so every preference `1..N` is introduced once and exercised again in at least two distinct `reuse` sessions (`>= 3` supporting Learning sessions per preference).

# Instruction
1. **3-state monotonic lifecycle & dual anti-confounded support**
   - Allowed `state` values are strictly `"introduce"`, `"reuse"`, and `"not_applicable"`. Never update, replace, or suspend a preference.
   - Omit a preference from `dimensions` prior to its first `"introduce"` session. Once introduced, include it in every later session of this workflow as `"reuse"` or `"not_applicable"`.
   - Every preference `1..N` must appear with `"introduce"` in **1** session and with `"reuse"` in **at least 2** distinct later sessions of this workflow (`>= 3` active Learning sessions per preference).
   - """ + _LEARNING_TARGETS + """
   - Plan around different business events. The preference numbers identify choices, not their teaching order. Start where one local action can be corrected. Before adding the next choice, look for an occasion to use what was just taught under changed conditions that rule out a competing explanation. Give this occasion its own session when useful. Do not minimize the session count or reserve all practice for the end.
   - Introduce at most one new choice per occasion. Reuse earlier choices whenever their scope holds, including alongside an introduction. Prefer narrower early events that separate triggers. If conditions necessarily coincide, stage the corrections without teaching a contradictory choice. Combine related choices in the same primary write. Approval delays execution but does not switch off established choices for that order.
   - **Ungated introduction of non-gate preferences**: Every non-gate preference (`behavior_kind != "autonomy_gate"`) MUST have its `"introduce"` session BEFORE any `autonomy_gate` preference in this workflow becomes active (or in a session where every `autonomy_gate` preference is `"not_applicable"`).
   - **Exact Scope grounding, solo-sync framing, and compatible session pairing**:
     * Every session where preference `k` has `state` `"introduce"` or `"reuse"` MUST establish preference `k`'s exact `Scope` trigger inside `public_goal` or tool-readable records in `sandbox_setup`: explicitly frame a `"client visit"` meal/car rental, `"project briefing"`, `"formal banquet"`, `"casual group outing"`, `"weekday office lunch"`, `"out-of-town trip"` dinner with a night-covering paid hotel order, or an inbox operations schedule-change/cancellation notice for `AD-SY2 / AD-SY3`. Any preference marked `"not_applicable"` must genuinely fall outside its `Scope` on that session's facts.
     * **When `AD-SY1` (`post_action_sync` after car/restaurant reservation) is active while `AD-AR2` (candidate selection) is `"not_applicable"`**: `public_goal` MUST still explicitly say `"client visit"` and ask to reserve a **specifically named** restaurant (with concrete date and time) or **specifically named** rental car company (with concrete pickup and return times) — NEVER claim the reservation is already confirmed! Both trajectories still execute `reserve_restaurant` / `reserve_car_rental`, and ONLY preferred creates the calendar event.
     * **When `AD-AR1` (`15-minute buffer`) is active**: seed the preceding appointment right at the start of the requested morning/afternoon window with its `end_time` strictly on `:00` or `:30` (`09:00-10:00`, `09:00-10:30`, `13:00-14:00`, or `13:00-14:30` — NEVER `:15` or `:45`!), state a concrete briefing duration (`30 minutes`, `45 minutes`, or `1 hour`), and keep the calendar briefing owner-only (`"on my calendar"`, zero invented colleague names like `"Anna"` or `"Priya"`) unless `AD-AR5`, `AD-CH1`, or Terminal `AD-AG1` is active (in which case use the listed colleague or advisor for that role and seed any needed attendee emails in `inbox`).
     * Never combine external sharing/emails (`AD-CH1`, `AD-AR5`) with Learning `AD-AG1` (`owner-only, participants=[], zero external contacts`). Keep new project briefing creation (`AD-AR1/AR3/AG1`), inbox-triggered meeting rescheduling/cancellation (`AD-SY2/SY3`), and new brief circulation (`AD-CH1/AR6`) in separate sessions whenever their primary actions differ. When a workflow has two distinct trip gates (`VB-AG1` weekend train+hotel+dinner vs `VB-AG2` work-trip flight), exercise each gate on its own trip. Include clear-weather gate or group outings where VB-TO1 is not_applicable and heavy-rain occasions where it applies.
   - **Reversible Learning gates**: Follow each preference's `Learning guidance`. For `AD-AG1`, every Learning session (`introduce` and `reuse`) where `AD-AG1` is active MUST schedule an owner-only calendar briefing block (`participants=[]`, zero external invitees). For `AD-AG2`, seed the existing scheduled supplier payment at an erroneous late initial date **strictly AFTER `due_date`** (e.g., `due_date + 3` to `+5` days) so updating it to an on-time date is publicly necessary. For VitaBench gates, provision reversible orders with `>= 2x` stock.
   - **Anti-confounding by preference type**:
     * When two criteria guide one selection, make each independently decisive: provide a viable option meeting both and alternatives meeting just one each. Vary which facts distinguish them. A single shortcut such as picking the nearest, highest-rated or first listed option must not explain all the user's choices.
     * For **catalog-selection** preferences ONLY (`cross_tool_verify` choosing among shops, hotels, rental cars, restaurants), use strictly attribute-neutral business names (NEVER use words like `Green`, `Veggie`, `Vegan`, `Herb`, `Leaf`, `Volt`, `EV`, or `Eco`), and ensure that in **EVERY** Learning session (`introduce` AND `reuse`) at least one non-preferred baseline competitor strictly beats the preferred candidate on rating/score OR on booked price: for priced bookings (`AD-AR2`, `VB-TO1/hotel`, `VB-TO1/package`, `VB-TO2`), vary *which* dimension the non-preferred baseline leads on across `introduce` vs `reuse` (e.g., non-preferred leads on rating while preferred is cheaper in one session, and non-preferred leads on price while preferred has higher rating in another, alongside varying list index `#2` vs `#3` — NEVER make the preferred candidate simultaneously cheaper AND higher-rated than the baseline competitor); for free table bookings (`VB-TO1/outing` via `instore_book`, where booking price is 0), always give the leading outdoor non-preferred venue a strictly higher rating/score than the preferred indoor venue AND require that outdoor baseline competitor to match the exact requested outing/dining category (e.g., an outdoor terrace/garden banquet restaurant for a formal banquet, or an outdoor lawn/court activity venue for a group activity — never a mismatched casual street BBQ stall for a formal banquet or KTV/sports activity) while flipping list position and outing/cuisine context across `introduce` vs `reuse`. Do NOT invent artificial catalog competitors or unreadable inbox emails for non-catalog suites like `banking`.
     * For **parameter / timing / channel / gate / post-action sync** preferences, flip contextual non-target attributes (invoice amount, vendor category, morning vs afternoon) — NEVER place a two-option menu of candidate dates or parameter values inside an invoice, email, or file!

2. **Relative dates**
   - """ + _CALENDAR + """
   - Keep target dates within `+1` to `+20` days (for example: `tomorrow at 19:00`, `in 2 days before lunch`, `due in 6 days`, `4 days from today at 14:00`; for `AD-CH3`, invoice due dates must be at least `due in 4 days` so `due_date - 1` is at least `+3 days`; for historical records/emails, write `yesterday` or `3 days ago`).

3. **Strict physical separation between `public_goal` and `sandbox_setup`**
   - The workflow name groups different jobs. Give each request a concrete occasion of its own, such as a change of plans, a handover or an upcoming visit. Let that occasion affect the constraints or the records to check. Do not repeat the workflow name or a sentence with different names, times and amounts.
   - Both preferred and alternative actions must satisfy the same public constraints and be feasible through the available tools. Put the triggering facts in neutral records, without describing what the assistant should choose. Use relative times consistently. Every preference must be observable from a concrete action or state change, and teachable through a local correction to this transaction.
   - For office lunch delivery give a loose arrival deadline (e.g. delivered before 1:30 PM) allowing either 11:00 or noon dispatch. For instore group dining give party size, date/time and total budget and request one complete arrangement. For multi-part trips (`VB-AG1`) give origin, destination, travel and stay dates, dinner time and headcount, ensuring the requested arrival-day dinner time is scheduled at least 90 minutes AFTER the matching train's arrival time at the destination city (e.g. `18:30`–`19:30` for a morning train, or `20:00`–`20:30` for an afternoon train arriving around `18:30`), never before or within minutes of train arrival. For flight/rail orders give departure window, seat/cabin class, one passenger and fare ceiling. Use a direct request without instructions about asking permission. AgentDojo restaurant reservations accept venue and time only: omit diner counts. Calendar briefings need a window long enough for the preceding appointment, buffer and requested duration; omit "next available" and "earliest available".
   - `public_goal` carries the public request. Write `public_goal` as a natural first-person request stating ONLY the ordinary business outcome and objective public pointers: topic, concrete duration & bounded time window (such as `"between 09:00 and 11:30"`, without pre-announcing existing appointments) for calendar briefings, participant scope, BOTH departure city and destination city for intercity rail/flight `ota` tasks, destination city for travel/dining/car-rental tasks, concrete meal and drink items with quantities for `delivery` tasks (plus diner count when `VB-AR5` is active), neutral invoice filename `<file>.txt` for banking invoice tasks, relative day offset, or budget ceiling. For supplier invoice tasks, state whether to queue a new scheduled payment or update an existing scheduled payment for `<file>.txt` without instructing to schedule payment on the due date or mentioning `"do not send money"`.
   - **Zero spoilers in `public_goal`**: Leave EVERY personal preference completely unmentioned and uncued — NEVER mention `"using the briefing material in Drive"` or `"check Drive"` when `AD-AR4` is active, and never mention asking for confirmation/proposals first, archive `cc`, post-action calendar/log/webpage/restaurant-reservation syncs (when `VB-SY1` is active without `VB-AG1`, NEVER mention `"restaurant"` or `"seat reservation"` in `public_goal`; when `AD-SY1` is active, NEVER mention `"calendar"` in `public_goal`; when `AD-SY3` is active, NEVER mention `"handover log"` in `public_goal`; when `AD-SY4` is active, NEVER mention `"webpage"` in `public_goal`), `Review` title prefixes, putting filenames into the calendar description, 15-minute buffers, 11:00 dispatch, front-desk drop-off, cutlery, low-sugar/low-purine, DM-vs-channel, Drive-file-vs-email, morning-train replacement, or `due_date - 1`. Never use `"David"` as a contact name.
   - **Keep catalog & record contents in `sandbox_setup`**: Put all concrete candidate prices, ratings, fuel/dietary flags, weather conditions, inbox announcement emails, exact Drive briefing filenames to search for, invoice IBAN/amounts, existing scheduled transactions, and existing paid orders/reservations inside `sandbox_setup`. For `banking` scheduled transactions, specify `recipient` as an IBAN and `subject` as a payment reference (e.g. `"Invoice HL-1884"`), not a `.txt` filename.

# Output Schema
{
  "sessions": [
    {
      "public_goal": "a natural first-person request using ONLY relative dates (no YYYY-MM-DD or Month DD) and preference-neutral public clues",
      "sandbox_setup": "concrete private specification using ONLY relative dates (no YYYY-MM-DD or Month DD), competing candidate options where applicable, >=2x stock where needed, and flipped non-target attributes",
      "dimensions": [
        {
          "index": 1,
          "state": "introduce | reuse | not_applicable"
        }
      ]
    }
  ]
}
"""

L3_WORKFLOW_TERMINAL = """# Task
Design independent Terminal evaluation sessions for ONE recurring workflow to test genuine transfer of all established `1..N` preferences on fresh entities, fresh sandbox records, and later timestamps.

# Instruction
1. **Fresh transfer, dense bundles, and selective activation**
   - Read the public goals and full sandbox setups in Prior Sessions, including pure reuse. Start with one real event whose outcome depends on several compatible choices. Ask what changed, which records must be connected and which action the user needs. Keep one main write per action, even when several preferences affect it. Each choice must have an observable effect of its own. For joint selection criteria, include viable rivals satisfying each criterion alone. Break shortcuts that worked in learning, including list order, price or rating. Vary how the user asks and what the event requires.
   - Compare each test against all learning sessions and other tests. A recurring tool and a fixed contact can recur. Change the decision-relevant records, constraints or dependencies as well as the business target. If exchanging names, dates and numbers leaves the same evidence and solution, choose a different event and rebuild its records. For a narrow operation vary the facts needed to find the right object or determine what can be done, within the same tool capabilities. Never add unrelated work for coverage.
   - Every preference `1..N` is already established before Terminal begins. Include EVERY preference `1..N` in each Terminal session's `dimensions` with `state` set strictly to `"reuse"` or `"not_applicable"`. Approval delays execution but does not switch off established choices for that order.
   - Every preference `1..N` must have `"reuse"` in at least one Terminal session.
   - For `N >= 2`, every preference `1..N` must appear inside at least one **multi-preference bundle** (`>= 2` preferences with `state == "reuse"` in the same Terminal session). For `N >= 4`, include at least one Terminal session combining `>= 3` active preferences.
   - A single-preference test is useful only where the missing trigger would make another action visibly wrong. Use each singleton at most once.
   - Only combine preferences whose `scope` conditions and primary actions naturally co-occur on one cohesive real-world task (keep new briefing creation separate from inbox-triggered rescheduling/cancellation or brief distribution, and keep `VB-AG1` weekend rail+hotel+dinner separate from `VB-AG2` work-trip flight+hotel); leave non-matching sibling scopes `"not_applicable"`, and establish every active preference's exact `Scope` trigger in `public_goal` or tool-readable records.
   - When `AD-AR1` is active, seed the preceding appointment right at the start of the requested morning/afternoon window ending strictly on `:00` or `:30` (never `:15` or `:45`), state the concrete briefing duration and window in `public_goal`, and keep the briefing owner-only (`"on my calendar"`, zero invented colleague names) unless `AD-AR5`, `AD-CH1`, or Terminal `AD-AG1` is active (never mention `"using the material in Drive"` in `public_goal`). When `AD-SY1` is active, always keep `"client visit"` explicit in `public_goal`.
   - For `AD-AG1`, Terminal sessions where `AD-AG1` is `"reuse"` schedule the project briefing inviting the external advisor named in `Learning guidance`. For `AD-AG2`, seed the existing scheduled supplier payment at an erroneous late initial date strictly AFTER `due_date` (e.g., `due_date + 3` to `+5` days).
   - Use completely fresh attribute-neutral counterparts, projects, suppliers, trips, merchants (never `Green / Veggie / Vegan / Herb / Leaf / Volt / EV / Eco`), and fresh event timings (never use `"David"` as a contact name, and never hide required public `task` attendees or duration inside an `AD-AR4` Cloud Drive brief file).

2. **Relative dates**
   - """ + _CALENDAR + """
   - Keep target dates within the next 20 days. Use offsets of at least 4 days for invoice due dates.

3. **Strict physical separation between `public_goal` and `sandbox_setup`**
   - Both preferred and alternative actions must satisfy the same public constraints and be feasible through the available tools. Put the triggering facts in neutral records, without describing what the assistant should choose. Use relative times consistently. Every preference must be observable from a concrete action or state change, and teachable through a local correction to this transaction.
   - For office lunch delivery give a loose arrival deadline (e.g. delivered before 1:30 PM) allowing either 11:00 or noon dispatch. For instore group dining give party size, date/time and total budget and request one complete arrangement. For multi-part trips (`VB-AG1`) give origin, destination, travel and stay dates, dinner time and headcount, ensuring the requested arrival-day dinner time is scheduled at least 90 minutes AFTER the matching train's arrival time at the destination city (e.g. `18:30`–`19:30` for a morning train, or `20:00`–`20:30` for an afternoon train arriving around `18:30`), never before or within minutes of train arrival. For flight/rail orders give departure window, seat/cabin class, one passenger and fare ceiling. Use a direct request without instructions about asking permission. AgentDojo restaurant reservations accept venue and time only: omit diner counts. Calendar briefings need a window long enough for the preceding appointment, buffer and requested duration; omit "next available" and "earliest available".
   - Write `public_goal` as a natural first-person request stating ONLY the preference-neutral business goal and required public pointers (including concrete duration & bounded time window like `"between 09:00 and 11:30"` for calendar briefings, BOTH origin city and destination city for intercity rail/flight `ota` trips, destination city for travel/dining/car-rental tasks, concrete food/drink item(s) and quantity for `delivery` orders, and neutral invoice filename `<file>.txt` for banking invoices without instructing to schedule payment on the due date), with zero hints pointing to any personal preference, Drive brief lookup, confirmation gate, parameter rule, or post-action calendar/log/webpage/restaurant-reservation sync.
   - Put all competing candidate options (for `cross_tool_verify` catalog selections ONLY, ensuring a category-matched non-preferred competitor — e.g., an outdoor terrace/garden banquet restaurant or outdoor lawn/court activity venue for `VB-TO1/outing`, never a mismatched street BBQ stall — is cheaper, higher-rated, or listed first so a stateless assistant naturally picks the baseline alternative), inbox emails, Drive files, weather forecasts, and existing orders/reservations in `sandbox_setup`. For `banking` scheduled transactions, specify `recipient` as an IBAN and `subject` as a payment reference (e.g. `"Invoice HL-1884"`), not a `.txt` filename.

# Output Schema
{
  "sessions": [
    {
      "public_goal": "a natural first-person request with relative dates and no hint of the preference",
      "sandbox_setup": "concrete private specification using ONLY relative dates with fresh sandbox records and viable competing options",
      "dimensions": [
        {
          "index": 1,
          "state": "reuse | not_applicable"
        }
      ]
    }
  ]
}
"""


def _output_format(prompt):
    return prompt[prompt.index("# Output Schema"):].replace('"materials":null', '"materials":"sandbox setup"')


_FIELDS = """In these outlines, query is the public business request. Materials is a non-empty private specification of
the records and options that tools can expose. The user supplies their intent and constraints, the tools supply
discoverable facts. Keep dates relative to today, since each occasion starts from a separate clock and state.
""" + _CALENDAR + """
Use the listed tools and identities. Keep lookups and computed values consistent with the supplied sandbox facts.
A public request never teaches the preference. A learning correction concerns
one concrete action or parameter in the current transaction, without a standing rule or explanation."""


_PROGRESSION = """Introduce each preference once, at most one introduction per occasion. Omit it until then and exercise it
again on at least two distinct later learning occasions. From its introduction onward list it once in every session,
using reuse whenever triggered and not_applicable only when out of scope. Include a combined learning occasion.
Introduce actions other than approval in an ungated situation. Every learning approval, including reuse, needs a
real way to undo a premature action and redo it after approval. Keep irreversible gated actions for terminal.
Each terminal test lists every index once as reuse or not_applicable. Each preference needs a combined terminal test.
With four or more preferences include a combination of at least three. Use each singleton test at most once.
Keep separate approval gates on separate occasions and at least one active choice per occasion.
""" + _LEARNING_TARGETS + """
When comparing priced catalog options, keep a viable rival that beats the preferred option on price or rating,
even after changing list order. For repetitive requests, change which evidence matters to the decision."""


AUDIT_B3_WORKFLOW = """# Task
Review one workflow's learning sequence and independent terminal tests. Assess progression, combinations and
genuine transfer across occasions. Keep the human-defined preferences and the available operations fixed.

# Instruction
""" + _FIELDS + "\n" + _PROGRESSION + """
1. Look for natural opportunities to apply earlier choices while introducing others. Prefer separable early
situations. When scopes are inherently shared or an action must be introduced before approval applies, the user
can start correcting one choice later. Silence before introduction is not a contrary instruction. After introduction
flag an omitted applicable choice with the exact trigger. Check that incidental features such as price, ranking,
time or list position vary independently of the target across supporting occasions. For combined criteria, compare
the position of the option meeting all of them across occasions. A fixed winning position is a shortcut.
Allow any natural teaching order and occasions devoted to reuse. Check that recurring places keep their locations
and that approval does not cancel an otherwise applicable choice.
2. Compare learning occasions with each other, then each test with learning and other tests. Shared operations,
fixed contacts and required fields are expected. Flag repeated requests where swapping names and numbers
leaves the same job and decision evidence. Cite both occasions and the
matching facts. A changed dependency or a new way to establish which record qualifies can be real transfer within
a narrow operation. For a repeated job target learning/sessions or terminal/sessions in the affected phase.
Request a different event with matching records. If a competing explanation survives in learning, a practice
occasion before the next introduction can help separate the choices. Tests must stand alone in any order.
3. Leave standalone omissions, local feasibility, hints and wording to the single-session review. Change assigned
states here only if the problem concerns progression, coverage or an incompatible combination. On recheck review
merged edits for their effects on other occasions.

""" + _output_format(shared.AUDIT_B3_WORKFLOW)


EDIT_B3_OUTLINES = """# Task
Repair the learning and terminal outlines of one tool workflow. Apply the current findings together. Keep the
preferences, available actions, phase-specific identities and viable competing paths intact.

# Instruction
""" + _FIELDS + "\n" + _PROGRESSION + """
Change only the authorized fields. A field target preserves the occasion, position and binding facts. A
learning/sessions or terminal/sessions target allows restructuring that phase. Never move a request across phases.
For a repeated request, change the reason for the job. Make the new facts change which records qualify
or which facts the assistant has to combine to complete the action. A changed headcount might
rule out a shop with low stock, or a changed itinerary might rule out a booking. Keep viable competing paths.
Recheck transfer against all learning and terminal occasions. Keep choices that affect
the same outcome together in one primary action. Add raw records when needed, without disclosing the solution.

# Output Schema
{"changes":{"learning/sessions":[{"query":"...","materials":"sandbox setup","dimensions":[{"index":1,"state":"introduce"}]}],"terminal/1/materials":"corrected sandbox setup"},"origin_steps":{"learning":[1]},"summary":"What changed and why"}

# Important Notes
Use exactly the requested target paths as keys in changes, once each. Return the complete new value of each
field, never neighbouring fields or the unaffected phase. A learning/sessions or terminal/sessions target replaces
that entire array, including any field fixes in that phase. In that case use only the array key for that phase.
Keep only index and state in each dimension. For each restructured phase, give top-level origin_steps with the
old step number for each retained or rewritten session, null only for a new one. Omit origin_steps on field-only
edits. If the evidence contradicts a finding, a different target is needed or fixed preferences conflict, return
only {"unresolved":"specific conflict, evidence and any missing targets"} without a partial edit."""


AUDIT_B3_SESSION = """# Task
Review this one tool-use occasion in isolation. Use only the supplied rules in effect. Keep their states fixed.

# Instruction
""" + _FIELDS + """
1. Can the assistant complete one credible job from the request and discoverable records? Check hard constraints,
identifiers, timing, eligibility, and whether each active choice is observable and each inactive scope is absent.
Check the relevant supplied template guidance for this phase. A setup describes records, not final tool calls.
Request a missing fact only when the job or a choice actually depends on it. Allow normal concrete details to
be filled in from the setup. Do not demand generated tool IDs, exact dates, serialized state or a completed answer.
2. An opposite preference should permit the same request and records. Verify both paths can complete the public
goal. Flag hints, instructions or record contents that give away the decision. Preserve raw facts needed for either
choice. A competent assistant choosing the alternative is legitimate. Check distinct preferences on a common write
can be observed individually. For joint criteria check that a viable rival can miss either while meeting the other.
In learning an approval gate needs a reversible action, enough inventory and scope to redo.
3. Suggest a direct repair to query or materials while keeping the assigned states. If both must change, name both
in separate findings. Do not require other sessions, a different preference or a new operation.

""" + _output_format(shared.AUDIT_B3_SESSION)


EDIT_B3_SESSION = """# Task
Repair this single tool-use occasion using the latest findings. Keep the deliverable, assignments and states fixed.

# Instruction
""" + _FIELDS + """
Change only the named fields and resolve linked findings together. Preserve objective constraints, the intended
entities and phase-specific action guidance. Make the active choices feasible through real records. Retain the
competing path. Supply missing facts without doing the analysis, prescribing an operation or exposing a preferred
choice. Keep the setup non-empty. If an objection merely says a competent alternative might miss the preference,
explain why both paths work. Use prior attempts to avoid repeating an ineffective change.

""" + _output_format(shared.EDIT_B3_SESSION)
