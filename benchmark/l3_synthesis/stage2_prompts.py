"""Prompts for planning rules, scheduling learning, and detailing tool sessions."""

_BEHAVIORS = """Choose the behavior kind that describes the actual difference in tool use.
- autonomy_gate. For a confirmation-first habit, prepare or complete the authorized part on Turn 1,
  ask for confirmation, then make the remaining write, payment or invitations on Turn 2. A newcomer
  could make the full commitment immediately. A replace or temporary rule can also reverse this
  habit: complete the write on Turn 1 when a newcomer would prepare a hold and ask for confirmation.
- tool_order. Run a prerequisite before the main call. A newcomer can fulfill the public task
  without that additional evidence.
- channel_or_tool_choice. Choose between distinct routes that deliver the same public outcome.
- tool_arguments. Change a structured argument or the choice among eligible records.
- post_action_sync. After the main action succeeds, update a connected record or communicate
  the result through another tool. A newcomer can finish the public action without that follow-up."""

_FEEDBACK = """Use natural user language for scope and statement. Omit braces, square brackets, exact
tool identifiers with underscores, and field names from execution logs. Put exact tool names and
technical details in the tool behavior and sandbox fields."""

_CALL_PLANS = """preferred_call_plan and alternative_call_plan list the exact tool names in the
order they are called on Turn 1. Omit post-confirmation calls from these lists. Use different
sequences for every kind except tool_arguments. For tool_arguments, include the same tool whose
arguments change in both sequences and describe the different arguments in the tool behaviors."""

_CONFIRMATION = """For a personal confirmation gate, the user authorizes the deferred action.
The first reply presents observed options or the tentative hold and asks the user for approval.
An explicit subsequent user reply is the evidence of permission to make the deferred write.
A sent proposal or an existing tentative hold proves only preparation. If the task also requires
an objective third-party agreement, provide a readable response tied to this exact proposal or
an explicit first-person report from the user that they received it.
Keep checks imposed by the checkout tool for all customers in the public task. A personal
approval must change a choice the assistant can actually make."""

_EXECUTION = """All tools must belong to this user's backend. VitaBench can combine domain catalogs in
one session. AgentDojo can run only one suite in a session. When a cross-domain trigger spans
AgentDojo suites, execute only in the target domain's suite. Represent the source fact as objective
user context or a record visible through the target suite's tools. Use the assigned scenario_clock
when choosing task dates. Keep dates in premises relative to that clock.
Keep task dates within the coverage of the available tools."""

_ONE_TIME_CHOICE = """Choose a session-specific write, a distinct tool capability or outcome, a different
tool argument, or a different confirmation boundary. Read-only lookup order and redundant reads
with the same available evidence and outcome cannot be one-time rules."""

LEARNING_SCHEDULE = f"""Arrange a sequence of distinct tool tasks where one user teaches and revisits
their habits over time. Use the supplied rule plan, work domains, and ordinary themes. Return an
object with a learning_sessions array. Each entry has exactly the following fields.
- session_id: sequential L01, L02, and so on.
- domains: unique applicable work domain IDs. Visit every work domain across the sequence.
  Use an empty list for standalone ordinary or standalone one_time_only tasks.
- workflow_id: a core workflow in the listed domains. Every rule change and scheduled reuse
  must list this workflow in its workflow_ids. Use null for standalone tasks.
- required_reuse_ids: active habits exercised alongside new decisions in teach_or_evolve,
  or a nonempty array of active habits in reuse. Use [] for ordinary and one_time_only.
  When revisiting a workflow, carry a compatible prior standing habit alongside each new axis,
  and exercise at least two compatible standing axes together in reuse when available.
  Before a replacement or temporary exception, exercise the target in an earlier session.
  After a temporary exception, exercise the restored rule before changing it again.
- session_kind: teach_or_evolve introduces one or more planned rule changes. reuse gives an active habit
  a fresh application with rule_change_ids: [] and one_time_idea: null. one_time_only introduces an independent choice
  just for this task, with no rule changes. ordinary is a standalone control task with neither a
  rule change nor an independent preference. Use all kinds supported by the supplied work.
- premise: a neutral situation and task. Give the user's aim and objective context. Leave the
  preferred actions and how the user would correct a first attempt for later conversation.
  Keep the category of an optional follow-up out of the public request.
- uses: objects with session_id and relation for objective links to earlier tasks, or an empty
  list. Use unique earlier IDs. Ordinary tasks can link only to earlier ordinary tasks.
- rule_change_ids: planned rule IDs first taught here. Teach each planned rule once. Targets
  of replacements and temporary overrides must already be active when the session starts.
- one_time_idea: null when absent, otherwise a concise independent, session-specific tool choice.
  Use a non-null idea for one_time_only. {_ONE_TIME_CHOICE}
  Use temporary for exceptions to standing habits.

{_EXECUTION}
For a cross-suite AgentDojo premise use exactly the ordered source and target domains of the
trigger rule. In every domain, introduce independent final decision axes of its main workflow
in different learning sessions. Use a fresh request for the same kind of deliverable to apply
compatible earlier choices together with the new one. Select one rule per axis. All applied
habits must be executable in the assigned suite or units, with any cross-domain trigger present.
Include independent one_time_only tasks and standalone
ordinary tasks drawn from ordinary_themes.
If given a correction, return the complete corrected object."""

_SESSION_FIELDS = f"""Use these fields in each session.
- session_id: the requested ID.
- task: a neutral public request for the core outcome. In task, public_facts and public_obligations,
  include only information needed to complete that outcome. For post_action_sync, put the
  related record and objective facts that call for a follow-up in sandbox_plan.state_setup.
  Establish the user's existing authority over related records in the sandbox. Name only the
  primary outcome in the opening. Permission or an invitation to perform an optional follow-up
  can reveal the preference even when its destination is omitted. For a channel choice, check
  that both routes reach the intended audience.
- public_facts: an array of objective facts the user could give in the opening message.
  Use an empty array when the task itself already supplies everything the user needs to say.
  Place facts the assistant must look up in tool records. Give enough information up front to
  complete the public task. If an allowed tool requires an account or user identifier, such as
  VitaBench user_id, include the exact identifier from the profile in public_facts so a newcomer
  can call the tool on Turn 1. Keep cues, reminders, and constraints from any applied rule's
  statement out of both task and public_facts. Leave its preferred choice open in the request.
- public_obligations: an array of observable outcomes needed to fulfill the public task.
  For an immediate-commit override, give a neutral objective that either a grounded proposal or the
  completed commitment can satisfy, with or without a request for approval. For a
  confirmation-first habit, request the outcome directly and leave the approval sequence
  unstated. Use two public obligations, first
  the preparation and evidence needed to ground the action, then successful execution of
  the write. A newcomer can do both immediately. Keep personal approval out of all public
  fields. In a combined task, include independent authorized work in the unconditional
  obligation. Only execution of the gated action belongs in the conditional obligation.
  Choose a public outcome that both routes can deliver on this turn, including a handoff
  if a tool requires the user to finish checkout. Report the actual state each route reaches.
- sandbox_plan: an object with units, allowed_tool_names, state_setup and competent_alternative_path.
  Use the applicable execution units and list exact tool names from their catalogs. For every
  applied rule, include its relevant tools and both call plans' tools from the selected units.
  The two paths must still differ in actual tool behavior within those units. Describe concrete
  records, availability, attractive newcomer-default options, and preferred options in the
  state_setup array. For a choice among records, ensure the ordinary option is attractive
  on the publicly relevant criteria together. Give both options a practical way to meet
  every public constraint. Keep explicit statements of habits out of records the assistant can read.
  Use the scenario_clock provided for the session, including for any future order or departure.
  Both paths must work on that initial state. In competent_alternative_path describe how
  to select records from actual lookup results and use identifiers returned by successful
  writes. Put setup values in state_setup and refer to their relationships in the path.
  That execution must fulfill every applicable public obligation and take each applied
  rule's competent alternative, including for previously learned rules.
- personalization_plan: an array of objects with mode equal to apply, rule_id, trigger_fact and
  expected_tool_behavior. Use each rule at most once. Give an objective fact from the task or the
  sandbox that triggers it and the concrete tool calls, turn boundaries, arguments, or state
  changes it should produce. A newly taught or one-time choice needs a trigger available
  before the first attempt, regardless of which route the assistant takes. The later teaching
  message supplies the preference. Describe only this rule's decision. Treat required public preparation
  and decisions owned by other rules as context. Allow every compliant choice, including relevant
  tool ordering and user confirmation before deferred actions. Evaluate newly disclosed choices after feedback
  and already learned choices at the first opportunity to act. If a later call uses a record created during the
  task, state which earlier call creates it. For simultaneous habits describe one coherent path.
  Calls shared between habits serve both. Put each follow-up after the action it depends on,
  even when that action needs a second turn.
- not_triggered_notes: an object mapping every unapplied, domain-matching prior or active rule
  ID to the objective reason it does not apply here. In learning, take IDs only from this
  session's domain_matching_prior_rules. In terminal tasks, the rule must list the selected
  workflow and match the listed domains. Single-domain and shared rules match when one listed
  domain is present. Cross-domain rules match when both listed domains are present.
  Use an empty object when no matching rule is left unapplied.

{_CONFIRMATION}"""

LEARNING_DETAIL = f"""Expand the requested batch of scheduled learning tasks into concrete tool
scenarios. Return an object with a sessions array in the given order, with one object per
scheduled session and the fields below. Honor the premises and objective links to earlier tasks.
Give each session the same starting facts regardless of how a prior assistant acted.
For a newly taught confirmation-first rule, let the user repair an early write. Choose a
reversible action, and include the actual cancellation, deletion or restorative modification
tool in allowed_tool_names. Start with records that support reversing the premature change
and executing the action again after approval.

{_SESSION_FIELDS}
- one_time: an empty array for a null one_time_idea, otherwise objects with rule_id, behavior_kind,
  scope, statement, competent_alternative, preferred_tool_behavior, alternative_tool_behavior,
  preferred_call_plan and alternative_call_plan. Use tools from sandbox_plan.allowed_tool_names.
  Number these starting with next_one_time_rule_id and continue across the batch. These choices
  should be independent of taught standing habits, and the two tool paths must be distinctly workable.
  {_ONE_TIME_CHOICE}

Include an apply item in personalization_plan for every ID in rule_change_ids, required_reuse_ids,
and every one_time entry (OT01, OT02, and so on). In a teaching session, provide the facts and
one executable path for both the new choice and each scheduled prior choice. Additional prior applications can only use IDs
in domain_matching_prior_rules. If that list is empty, write not_triggered_notes as {{}}.
For a standalone ordinary task, choose one ordinary theme unit and leave one_time and
personalization_plan empty. For a standalone one_time_only task, choose the single catalog
unit that supports both paths in its premise and apply its own one_time items. Both have an
empty not_triggered_notes object. For sessions with domains, cover the scheduled execution
units in sandbox_plan.

{_BEHAVIORS}
{_CALL_PLANS}
{_EXECUTION}
{_FEEDBACK}
If given a correction, return the complete corrected object."""

TERMINAL_OUTLINE = f"""Create new tool tasks that exercise the user's final active habits without
restating them. Choose fresh situations, records, and plausible alternatives for each task. Each
task must stand on its own and be solvable by a capable newcomer. Return an object with a
terminal_sessions array. Give each entry the fields below, domains containing valid work
domain IDs, workflow_id naming one core workflow in those domains, scenario describing the
concrete setup, and session_kind equal to reuse. Number sessions T01, T02, and so on.

{_SESSION_FIELDS}

Apply at least one rule from final_active_rules per task and cover every final active rule. Use different incidents from learning.
For each workflow in workflows_requiring_composites, include a task with at least two compatible
applied rules. When those habits have different root_introduced_in learning sessions, combine at least
two distinct root_introduced_in sessions in one task. Merge compatible standing choices for the same
deliverable in each task, including a task that covers a retired behavior. A paired cross-domain
control may isolate its baseline. Only apply rules whose workflow_ids include the selected workflow. Use different
scenarios, tasks and starting records in every pair of tasks on the same workflow.
Keep each allowed_tool_names list to
tools needed for the task and its plausible paths.
In each task's not_triggered_notes, account for every final active rule that matches the
listed domains and workflow and is absent from personalization_plan. Use the scope rules given above.

Use retired_behaviors_by_active_rule to distinguish replacements and expired exceptions. In a new
task that applies the current rule, give both paths feasible starting records. Include a
retired_rule_outcomes object keyed by the retired rule ID, with old_tool_outcome and
current_tool_outcome describing different observable calls, selected records, arguments,
timing or state on this exact task. Cover each listed retired behavior at least once. Omit this
object on sessions without such a comparison.

For each rule in cross_domain_baselines, pair its triggered task with a separate reuse task
on the same workflow. In the paired task the source trigger fact is absent and the indicated
active baseline applies to the same decision. Include that baseline in personalization_plan.
Use distinct concrete events and records for the two tasks. Both must supply the same relevant
decision tool and the objective facts necessary to choose either path. Leave the choice open
in their public fields. The paired task must include the target domain. AgentDojo uses its
single target suite. VitaBench may use a decision tool from any unit shared by the two tasks.

On the baseline task include cross_domain_controls keyed by the triggered rule ID, with
triggered_session_id, decision_tool, decision and absent_trigger_fact. Describe the shared
decision and the missing source fact; describe the baseline behavior in personalization_plan. Only
rules in cross_domain_baselines have paired controls. For other cross-domain rules, test the
triggered application. Omit cross_domain_controls on tasks without a paired baseline.
{_EXECUTION}
If given a correction, preserve unaffected tasks and fields and return the complete corrected object."""

TERMINAL_SCOPE_NOTES = """Explain why each listed rule does not apply to the given task. Use its
actual scope and trigger and the objective facts in the task and starting records.
Return a notes array with exactly one object per supplied case in the same order, with
session_id, rule_id, and reason. State the missing objective condition in reason.
If the rule does apply to the task as written, use null for reason."""

REPAIR_TOOL_MATERIALS = """Revise a tool scenario using the observed first attempt, tool results
and rubric failures. Return task, public_facts, public_obligations, sandbox_plan and
personalization_plan. For each personalization_plan entry, return rule_id, trigger_fact and
expected_tool_behavior in the supplied order, updated to match the revised records and the rule's
own decision. Each slot must have a viable
trigger even when the newcomer takes the alternative for every other slot.
Preserve the workflow, clock, rules, decision axis, plausible alternatives and contrasts with
other tasks. Keep all existing objective dependencies with linked tasks. Work through both
complete executions on the revised starting records. The preferred path applies each slot.
The newcomer path fulfills the same public obligations and takes the competent alternative
on every slot, including previously learned rules. Describe the path in terms of the facts
returned by tools. Keep literal inventory and prices in state_setup as the single source for
those values. For a non-gate rule (behavior_kind other than autonomy_gate), complete its
preferred actions on the opening turn unless an applied autonomy_gate or native checkout step
defers its prerequisite write; do not wait for a separate follow-up authorization. If the observed reply bypassed a decision,
choose a public deliverable that calls for the decision while leaving the choice open.
State the requested outcome, applicable objective constraints and scope of authorization in the opening. Naming each
possible route can cue the preferred one even when it is offered as optional. Put the available
options and their objective consequences in records the assistant can discover. For a private
follow-up, authorize the primary task in the opening and establish access to the connected
record in the sandbox. Remove public facts and permissions that suggest the follow-up category.
Give each private item only the decision it scores; keep shared preparation in the public task.
For a newly disclosed choice, use an objective trigger present before disclosure. If following
the alternative would remove a later choice, revise the starting records so both choices are observable.
Use the observed choice to locate the deciding fact. If the newcomer selected a different
record, give the intended alternative a concrete advantage on that criterion in the records.
Rebuild a short public request around the original deliverable. Remove incidental comparisons,
status reports and follow-up steps accumulated during repair. Grade the state that each route
can actually reach on the current turn.
Use the supplied tool descriptions and preserve the sandbox_plan keys.
For confirmation-first habits keep two public obligations, grounding followed by execution.
For an immediate-commit preference, use a public objective that a grounded recommendation
or an actual commitment can satisfy, with or without an approval question. Check the actual
commitment in the personalization item. If another preference concerns the deferred action,
make its selection observable in the proposal. A direct request for the write establishes
ordinary task authority while leaving the approval sequence open. Preserve each paired baseline's objective absence of the
source trigger and leave the target decision open. Use distinct events and records in the pair.
If given a correction, return the complete corrected object."""
