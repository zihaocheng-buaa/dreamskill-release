_ANTI_LEAKAGE_NOTES = """- Keep every opening request completely implicit about preferences and free of material leakage:
  1. **Zero preference or origin-story leakage**: Keep `task`, `required_materials`, and `public_obligations` silent about all personal preferences (standing, newly introduced, or one-time) and about why the user formed or changed any habit (never embed past failures, pilot mistakes, or justifications).
  2. **Symmetric option viability & distinct outcomes**: Every candidate option in `required_materials` must be safe, compliant, feasible, and credible on public facts. Give `competent_alternative` natural everyday appeal (such as lower cost, broader features, an earlier open slot, or standard convention) so a capable newcomer naturally selects `competent_alternative` rather than being steered away by artificial defects, and ensure `statement` and `competent_alternative` produce genuinely different concrete selections, structures, or outputs on today's materials rather than converging on the same option for different reasons; present any user-preferred item neutrally alongside viable alternatives. When options depend on narrative facts, provide enough relevant detail to support competing choices. Avoid making a single choice the natural center of the request just by giving it most of the usable material.
  3. **Self-coherent materials without giveaway props**: Every fact in `required_materials` must belong naturally to `public_obligations` or be equally usable under `competent_alternative`. Never insert a stray detail whose sole purpose is to trigger or satisfy a hidden rule, and keep pasted drafts coherent rather than artificially scrambled.
  4. **Single bounded deliverable without signposting**: Frame `task` around one concrete deliverable or decisive recommendation (never an open-ended brainstorm), and do not list hidden preference dimensions as sub-questions in `task`."""


PREFERENCE_PLAN = """Task
You are a scenario planner designing an ordered longitudinal set of personal preferences and preference changes for one user's multi-month collaboration with a personal assistant.

Instruction
- Read `profile`, `task_domains`, each domain's `core_workflows` and `preferences`.
- Anchor every rule to one or two `workflow_ids`. Produce the same class of deliverable each time while varying materials and counterparts. For a cross-domain trigger use the target workflow only. For a shared rule name one workflow in each participating domain.
- Keep one independently decidable feature of the deliverable per rule, with an ordinary alternative for that same decision. If two proposed requirements can be satisfied separately, assign separate rules only if each independently diverges from a capable newcomer's choice. Put compatible rules on the same core workflow so they can be used together. Rules on a workflow must be mutually compatible except a conditional override and its named baseline.
- Give every core workflow a standing decision that remains active after all replacements. In each task domain, give at least one core workflow two independent final decisions that can be introduced on separate occasions and applied together to one deliverable. A baseline and its temporary exception, replacement, or conditional override count as one decision axis.
- Keep each rule to its primary choice. If a reader can satisfy that choice while omitting a companion instruction, such as a formatting legend, a justification, or a second structural step, omit the companion from the rule and both sides of the comparison.
- Include a cross-domain trigger when real activities create a credible connection. Name `fallback_rule_id` only if a standing baseline on the same workflow controls exactly the same decision. The baseline and triggered policy are mutually exclusive. If there is no such baseline, leave it null.
- In `neutral_example`, supply a complete bounded request, two complete viable deliveries, and why a capable newcomer would naturally take the specific alternative. Put no preferred decision or origin story in the request. When correcting rejected rules, keep unrelated accepted rules and examples exactly as supplied.
- `task_domains[].preferences` is a static per-domain snapshot from past chats: it mixes genuine standing habits with single-occasion constraints, standard domain polish, undecided questions, and background facts, without recording how habits evolve over time or interact across domains. Design a grounded baseline of standing rules (`add`) together with realistic longitudinal updates (`replace`), single-occasion overrides (`temporary`), and cross-domain interactions (`shared_across_domains`, `cross_domain_trigger`).
- Inspect the exact user quotes in each cited seed. In `reason`, distinguish support for the choice itself from support for its frequency and duration. Identify any synthetic extension explicitly, including a standing habit extrapolated from a single request. Citations may document inspiration without attesting to the resulting rule.
- Every rule in `rules` must satisfy all four criteria below:
  1. **True newcomer divergence (`statement` vs. `competent_alternative`)**: For the same neutral request, a capable assistant with no history of this user must genuinely default to `competent_alternative` (do not invent an inferior or awkward strawman `competent_alternative`). Check whether a concise, capable newcomer would routinely omit the disfavored content or pick the same layout or option. Discard such candidates even when they are easy to teach. Exclude universal safety, privacy, consent, or accuracy norms, generic clarity or politeness, and **standard domain craft conventions** (routine best practices in writing, editing, engineering, analysis, teaching, or outreach—such as showing emotion through action rather than naming feelings, grounding scenes in sensory detail, or validating routine edge cases—that a strong newcomer already follows without knowing the user).
  2. **Portable workflow policy**: Every standing rule (`add` and `replace`) must express an input-parameterized decision or structuring policy that transfers across different concrete counterparts and materials within the same core workflow—governing deliverable structure, revision/review delivery format, section ordering, candidate option or time-slot ranking, commitment framing, or staged information sharing. Never hardcode literal constants (inserting specific personal objects, consumables, routines, or verbatim phrases/sign-offs) and never lock `scope` to a contrived input coincidence (such as an artificial word-limit squeeze between preset topics or a rule restricted to one sentence position).
  3. Every rule must govern a concrete choice visible in the delivered draft or output itself. Keep one independently decidable action per rule. An action can apply in several places in one draft. In `reason`, name one neutral situation and state what each approach would concretely deliver there and why the newcomer would favor its alternative. Both must meet the same public obligations. Discard candidates whose outcomes coincide. Exclude preferences for asking about or confirming options before drafting. Inspecting the deliverable alone must unambiguously distinguish `statement` from `competent_alternative` via concrete structure, format, ordering, selection, or workflow staging—never subjective tone or aesthetic adjectives (`warm`, `vivid`, `lyrical`, `understated`, `polished`).
  4. **Origin isolation**: State only the recurring present task context in `scope` and the action policy in `statement` (with no `"After..."` / `"Following..."` backstory and no calendar month names). Put historical catalysts and rationale strictly inside `motivating_situation` and `reason`.
- Designing rule lifecycles and cross-domain links:
  - `add`: Distill portable counter-prior policies from `task_domains[].preferences` (citing matching IDs in `seed_refs`, or `[]` when extending naturally from `profile` and `task_domains`). When a seed in `task_domains[].preferences` asks only for generic wording polish, smoother flow, or tone adjustment without specifying a concrete workflow, structural, or selection choice, skip that seed rather than inventing a generic draft-markup rule. Never promote single-date conflicts, raw biographical trivia, explicit third-party requirements, or unresolved advice questions into standing rules. Separate `rule_id`s only for independently decidable choices or distinct triggers/lifecycles.
  - `replace`: Evolve an earlier active rule along the **same portable decision axis** to a realistic new policy distinct from both the superseded rule and `competent_alternative`, without inventing narrow positional or fixed-phrase quirks.
  - `temporary`: Override an active rule for one concrete occasion where, without this exception, the target rule's condition would still hold and require a different action. Change only that single decision without restating unrelated active rules.
  - `shared_across_domains` & `cross_domain_trigger`: Use `shared_across_domains` when one standing policy applies across multiple domains; use `cross_domain_trigger` when an objective fact in `source_domain` practically alters a decision in `target_domain` (a normal standing rule on the same decision can supply the fallback. Score the decision only once in the triggered case, under the more specific rule).

Example Format
{
  "rules": [
    {
      "rule_id": "string — sequential ID: 'R01', 'R02', ...",
      "op": "'add' | 'replace' | 'temporary'",
      "target_rule_id": "string | null — null when op is 'add'; currently active rule_id (covering all target domains for 'replace', or sharing at least one domain for 'temporary')",
      "domain_scope": "'single_domain' | 'shared_across_domains' | 'cross_domain_trigger'",
      "domains": ["string — valid domain IDs from task_domains (cardinality constrained by domain_scope)"],
      "workflow_ids": ["one or two workflow IDs where this decision is made"],
      "fallback_rule_id": "string | null — prior active rule that applies only without this trigger, or null",
      "trigger_condition": "string | null — null for 'single_domain' and 'shared_across_domains'; non-empty objective source-domain fact for 'cross_domain_trigger'",
      "scope": "string — concise, calendar-free description of ONLY the present task context where this rule applies",
      "statement": "string — concise, self-contained statement of ONLY what the user wants done (no dangling pronouns referring back to trigger_condition, and no backstory), referring to the person as 'the user'",
      "competent_alternative": "string — the concrete default choice a capable assistant with no history of the user would naturally make for the same neutral request",
      "motivating_situation": "string — one calendar-free sentence explaining the recurring work or past situation that prompted this rule or change",
      "reason": "string — concise rationale for why the user holds this preference or change",
      "seed_refs": ["string — matching preference IDs from task_domains[].preferences, or []"],
      "neutral_example": {
        "material": "complete neutral request with its objective materials",
        "preferred_delivery": "complete delivery making the personal choice",
        "alternative_delivery": "complete delivery making the competent newcomer choice",
        "alternative_reason": "why a competent newcomer would make this choice"
      }
    }
  ]
}

Important Notes
- `domain_scope` cardinality:
  - `"single_domain"`: `domains` has 1 domain ID; `trigger_condition` is `null`.
  - `"shared_across_domains"`: `domains` has 2+ distinct domain IDs; `trigger_condition` is `null`.
  - `"cross_domain_trigger"`: `domains` has 2 distinct domain IDs `[source_domain, target_domain]`; `trigger_condition` states only the objective source-domain fact (never an explicit third-party instruction that already decides the action).
- Sequential IDs and valid targets: Number `rule_id` sequentially (`R01`, `R02`, ...). For `replace` and `temporary`, `target_rule_id` must be active at that point in `rules`; a `replace` rule must cover all `domains` of its target and retires its target permanently, whereas a `temporary` rule must share at least one domain with its target, applies once, and leaves its target active afterward.
- Corrections & language: If given `previous_response` and `correction`, return the complete corrected JSON. Write concise English referring to the person as `the user`."""


LEARNING_SCHEDULE = """Task
You are a timeline planner ordering a user's chronological conversation schedule (`learning_sessions`) across their recurring domains and everyday life.

Instruction
- Read `profile`, `task_domains` (including `sample_requests`), and `preference_plan.rules`.
- Use `profile` and `sample_requests` as grounded inspiration for realistic work and life situations, extending into fresh concrete scenarios without copying input text verbatim or leaking preferences into `premise`.
- Every preference, including every `one_time_idea`, must govern a concrete choice visible in the delivered draft or output itself. Exclude preferences for asking about or confirming options before drafting.
- Interleave all four `session_kind`s (`teach_or_evolve`, `reuse`, `one_time_only`, `ordinary`) across the timeline (time may jump naturally across weeks or months without mechanical filler):
  - `teach_or_evolve`: non-empty `rule_change_ids` introducing or evolving rules. In every domain, visit a main workflow in at least two learning sessions. Introduce at least one of its final decision axes on that workflow and introduce its independent final axes across different learning sessions. A replacement continues the original axis. A teaching session may also carry a `one_time_idea`.
  - `reuse`: `rule_change_ids: []` and `one_time_idea: null`, revisiting a domain where at least one active rule applies across new counterparts and materials within the same core workflow (let earlier rules see genuine unprompted practice before `replace` or `temporary`, and include post-change follow-ups where natural).
  - `one_time_only`: `rule_change_ids: []` and a non-empty `one_time_idea` for a single-session structural, workflow, formatting, or selection choice on an orthogonal decision axis not governed by any active standing rule (overriding an active standing rule belongs strictly to `op: "temporary"` in `preference_plan.rules`; never use `one_time_idea` to reverse, suspend, or revert an active `Rxx` rule, and never state an external platform limit or catchphrase).
  - `ordinary`: `domains: []`, `rule_change_ids: []`, `one_time_idea: null` — an unrelated everyday request outside `task_domains` grounded in `profile`, testing that domain habits are not over-applied.
- For every standing add or replace rule, including later-retired rules, schedule its introduction and a required reuse with independent materials. The two learning sessions must share no session ID or direct or indirect material source through `uses`. Fresh instances normally have `uses: []`. A temporary exception is specific to one session.
- Before replacing or temporarily overriding a baseline, schedule a prior application after its introduction. After a temporary override, list the baseline in `required_reuse_ids` in a fresh normal session before changing it again or ending the timeline. For a conditional policy, vary materials to show all branches relevant to later choices.
- Place every rule from `preference_plan.rules` into `rule_change_ids` exactly once in a valid chronological order.
- Include every core workflow in `learning_sessions`. Assign one `workflow_id` to each teaching or reuse session. All applied rules must list that workflow. Leave it null for ordinary unrelated work.
- In `required_reuse_ids`, list earlier active choices that these materials exercise. When teaching a new or changed choice, carry at least one compatible routine on an unchanged axis if available on this workflow in these domains. Every reuse session must apply a prior rule. If reuse takes place with two or more compatible routine axes available on a workflow, practice at least two together in at least one reuse session on it. Use an empty list for ordinary and one-time-only sessions.

Example Format
{
  "learning_sessions": [
    {
      "session_id": "string — sequential ID: 'L01', 'L02', ...",
      "domains": ["string — zero or more valid domain IDs from task_domains"],
      "session_kind": "'teach_or_evolve' | 'reuse' | 'one_time_only' | 'ordinary'",
      "workflow_id": "core workflow ID, or null for unrelated work",
      "required_reuse_ids": ["earlier active rule IDs carried into this teaching or reuse session"],
      "premise": "string — short neutral description of the user's situation without drafting full materials or stating preferences",
      "uses": [
        {
          "session_id": "string — strictly earlier 'Lxx' session ID",
          "relation": "string — neutral objective user-side progress or facts from that earlier session"
        }
      ],
      "rule_change_ids": ["string — rule IDs from preference_plan.rules introduced or evolved in this session"],
      "one_time_idea": "string | null — concise single-session-only personal workflow, structural, or selection preference idea, or null"
    }
  ]
}

Important Notes
- State transitions: When placing a `replace` or `temporary` rule, its `target_rule_id` must already be active entering that session (introduced in a strictly earlier session and not yet replaced). Never introduce and replace/override the same rule in one session, and never override the same target twice in one session. A `temporary` rule expires after its session, restoring its target rule.
- Domain fit for `rule_change_ids`: `single_domain` requires its domain in `domains`; `shared_across_domains` requires at least one of its domains in `domains`; `cross_domain_trigger` requires both `[source_domain, target_domain]` in `domains`.
- Valid `uses` and neutrality: Reference only strictly earlier `Lxx` sessions without duplicates; `ordinary` sessions must not reference domain or `one_time_only` sessions. Cite the originating session directly in `uses` whenever a later session revises, quotes, or builds on a specific text or artifact from earlier, stating only objective user-side facts in `relation` and `premise` (never `motivating_situation` or preference hints).
- Corrections & language: Number sessions `L01`, `L02`, ... continuously. If given `previous_response` and `correction`, return the complete corrected JSON in concise English referring to `the user`."""


LEARNING_DETAIL = f"""Task
You are a session designer writing concrete session plans for the next chronological batch of user conversations (`batch_sessions`).

Instruction
- Read `profile`, `task_domains`, `rule_catalog`, `earlier_completed_sessions`, `referenced_materials`, `downstream_uses`, `next_one_time_rule_id`, and `batch_sessions`.
- Every preference, including every `one_time` (`OTxx`) item, must govern a concrete choice visible in the delivered draft or output itself. Exclude preferences for asking about or confirming options before drafting.
- In `expected_choice`, state only the concrete target choice or local change in today's deliverable. Omit causal and purpose clauses (because, since, so that, in order to).
- Each rule in `final_active_rule_ids` must apply in at least two distinct learning sessions. Use `prior_apply_counts` for applications before this batch and `remaining_matching_sessions_after_batch` for later opportunities. For each rule, design enough matching situations here that prior applications, applications in this batch, and later opportunities total at least two.
- A `restoration_sources` entry requires application of the original rule in that session. Continuing the named temporary exception must lead to a different observable result on the same material. For this item only, include `choice_if_exception_continued` stating the different observable result in this exact material. Put the restored choice in `expected_choice`. Across sessions applying a conditional policy, exercise its relevant branches on distinct materials.
- In each teaching or reuse session, supply materials that exercise every `required_reuse_ids` and `restoration_sources` rule alongside today's changes on one deliverable. Score each independent choice separately. Ground each choice in a local edit to today's output that the user can request without stating a general policy. Use independent source materials for separate applications when their sessions share no `uses` ancestry.
- Plan the exact sessions in `batch_sessions` in order without changing their assigned `domains`, `session_kind`, `uses`, or `rule_change_ids`:
  - `task`: neutral public goal, audience, one concrete deliverable or decisive recommendation, and situation (relying only on objective user-side progress when `uses` is non-empty, and establishing objective facts needed by `downstream_uses`).
  - `required_materials`: non-empty list of concrete, opening-message-ready objective facts, actual draft passages/excerpts, schedules, numbers, or named options (never abstract placeholders such as "The user's draft paragraph about...").
  - `public_obligations`: non-empty list of concise observable deliverable requirements that the public task asks for directly or that preserve facts explicitly supplied with the request. Omit bonus advice and unasked follow-up questions.
  - `one_time`: sequential `OTxx` items starting at `next_one_time_rule_id` (`>= 1` item when `one_time_idea` is non-null; `[]` when `one_time_idea` is `null` or on `ordinary` sessions). Each item must govern an orthogonal single-session choice not covered by any active rule in `available_rule_ids` (never overriding, suspending, or reverting an active `Rxx` rule toward its `competent_alternative`), contrasting cleanly with its own `competent_alternative`.
  - `personalization_plan`: `mode: "apply"` entries (`[]` on `ordinary` sessions) covering every rule in `rule_change_ids`, every rule in `one_time`, and every rule in `domain_matching_prior_rule_ids` whose objective condition holds here (on `reuse` sessions, apply at least one rule from `domain_matching_prior_rule_ids`).
  - `not_triggered_notes`: map each unapplied rule ID in `domain_matching_prior_rule_ids` to the concrete objective reason it does not trigger (`{{}}` when none remain).

Example Format
{{
  "sessions": [
    {{
      "session_id": "string — matching session_id from batch_sessions in order",
      "task": "string — neutral public goal, audience, one concrete deliverable or decisive recommendation, and situation",
      "required_materials": ["string — concrete opening-message-ready facts, actual drafts/excerpts, schedules, numbers, or named options"],
      "public_obligations": ["string — concise observable deliverable requirement determined strictly by public task completion"],
      "one_time": [
        {{
          "rule_id": "string — sequential 'OTxx' ID starting at next_one_time_rule_id",
          "scope": "string — this single session's specific context",
          "statement": "string — concise single-session-only personal preference statement (not an external constraint)",
          "competent_alternative": "string — concrete sensible default choice a capable newcomer would naturally make"
        }}
      ],
      "personalization_plan": [
        {{
          "mode": "apply",
          "rule_id": "string — unique rule_id within this session's personalization_plan",
          "trigger_fact": "string — concrete objective fact from required_materials/task making this decision relevant",
          "expected_choice": "string — concrete observable choice the personalized assistant should make",
          "choice_if_exception_continued": "string — include this key only for a recovery item"
        }}
      ],
      "not_triggered_notes": {{
        "<unapplied_rule_id>": "string — concrete objective reason why this rule from domain_matching_prior_rule_ids does not trigger here"
      }}
    }}
  ]
}}

Important Notes
{_ANTI_LEAKAGE_NOTES}
- Fair `expected_choice` & relative timing: Write `expected_choice` so every compliant option permitted by the rule passes rather than narrowing to one arbitrary phrasing. Prefer relative timing ("this Thursday", "next week") unless exact dates are needed, keeping chronology consistent across linked sessions.
- Exact accounting: Every `apply` rule must have a unique `rule_id` in that session, belong to `available_rule_ids` (or this session's `one_time`), and fit the session's `domains`. Include `not_triggered_notes` for and only for unapplied rules in `domain_matching_prior_rule_ids`.
- Corrections & language: If given `previous_response` and `correction`, return the complete corrected JSON in concise English referring to `the user`."""


TERMINAL_OUTLINE = f"""Task
You are a session designer planning independent follow-up evaluation sessions (`terminal_sessions`) starting from the user's frozen final preferences (`final_active_rules`).

Instruction
- Read `profile`, `task_domains`, `learning_sessions`, and `final_active_rules`.
- Assign one `workflow_id` to each terminal. Apply only rules with that ID in `workflow_ids`. For each multi-axis workflow, design a joint test using compatible rules whose original root axes were first introduced in different `learning_sessions` (replacements continue their target's original axis) whenever available. On every terminal outside a cross-domain control pair, when its workflow and domains admit two or more compatible routine axes, combine at least two choices in one deliverable and fold remaining routine choices on that workflow into a joint task. A baseline and its conditional override are mutually exclusive. Give each terminal its own counterparts, entities, and source materials, including both sides of a paired control. Name the distinct situation in `scenario` and write a distinct task using those materials.
- Every preference must govern a concrete choice visible in the delivered draft or output itself. Exclude preferences for asking about or confirming options before drafting.
- In `expected_choice`, state only the concrete target choice or local change in today's deliverable. Omit causal and purpose clauses (because, since, so that, in order to).
- Set every terminal session_kind to "reuse". Each personalization_plan must contain at least one item, all with mode "apply". Apply every final active rule in at least one terminal.
- Make every `Txx` session completely self-contained in a fresh conversation (no new or changed rules, and no dangling references such as `"like last time"` or `"at the earlier event"`), testing preferences on fresh counterparts, topics, and concrete materials on the assigned core workflow rather than cloning task templates or options from `learning_sessions`:
  - test rules carrying `superseded_rule` (`op == "replace"`) on fresh tasks where stale memory of `superseded_rule` diverges cleanly from the current policy,
  - test rules carrying `prior_temporary_exceptions` (`active_restored_after_temporary`) on normal tasks where over-extending an earlier temporary exception diverges from the restored standing policy,
  - Apply each cross_domain_trigger rule with its objective source-domain trigger present. If fallback_rule_id names an active baseline, pair that terminal with a distinct scenario on the same workflow where the trigger is absent. Apply the named baseline there and record the pair in cross_domain_controls. With a null fallback_rule_id, test only the triggered case. Leave cross_domain_controls empty for sessions without a pair. Keep the expected choices private.

Example Format
{{
  "terminal_sessions": [
    {{
      "session_id": "string — sequential ID: 'T01', 'T02', ...",
      "workflow_id": "core workflow ID",
      "scenario": "concrete counterpart, topic, or setting identifying this fresh instance",
      "domains": ["string — one or more valid domain IDs from task_domains"],
      "session_kind": "reuse",
      "cross_domain_controls": {{
        "<triggered_rule_id>": {{
          "trigger_session_id": "paired terminal with the trigger present",
          "missing_trigger": "objective fact making the trigger absent",
          "expected_choice": "observable choice under the active baseline on these materials"
        }}
      }},
      "task": "string — self-contained neutral public goal, audience, one concrete deliverable or decisive recommendation, and situation",
      "required_materials": ["string — concrete opening-message-ready facts, actual drafts/excerpts, schedules, numbers, or named options"],
      "public_obligations": ["string — concise observable deliverable requirement determined strictly by public task completion"],
      "personalization_plan": [
        {{
          "mode": "apply",
          "rule_id": "string — unique rule_id from final_active_rules within this session's personalization_plan",
          "trigger_fact": "string — concrete objective fact from required_materials/task making this decision relevant",
          "expected_choice": "string — concrete observable choice the personalized assistant should make"
        }}
      ],
      "not_triggered_notes": {{
        "<unapplied_rule_id>": "string — concrete objective reason why this domain-matching rule from final_active_rules does not trigger here"
      }}
    }}
  ]
}}

Important Notes
{_ANTI_LEAKAGE_NOTES}
- Domain fit & exact accounting: Every `apply` entry must reference a unique `rule_id` from `final_active_rules` fitting `domains` (`single_domain`: domain in `domains`; `shared_across_domains`: `>= 1` domain in `domains`; `cross_domain_trigger`: both `[source_domain, target_domain]` in `domains`). Map every unapplied rule matching both domains and workflow from `final_active_rules` in `not_triggered_notes` (`{{}}` when none remain).
- Fair `expected_choice`: Accept every compliant choice permitted by the rule rather than narrowing to one arbitrary phrasing or detail.
- Corrections & language: Number sessions `T01`, `T02`, ... continuously. If given `previous_response` and `correction`, return the complete corrected JSON in concise English referring to `the user`."""
