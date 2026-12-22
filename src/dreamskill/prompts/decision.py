"""Identify user-backed choices before deciding how to organize them."""

_ACCEPTANCE = """\
What did the user ask the agent to decide or produce? Read their feedback
alongside the delivered solution. A brief acknowledgment can confirm the
approach without restating it. For similar requests, reuse how the agent
resolved the user's choices and preserve what this enabled the user to do.
Give priority to the user's corrections and their reasons.

Keep the smallest useful default that captures the accepted approach.
Leave out side suggestions and details that could change without
affecting it. Silence or alternatives left undecided establish no choice.

"""

_JOINT = """\
# Task
Learn how this user prefers to work. Decide what to learn and how to
organize it in the user's personal skill library.

Each skill represents a recurring activity. Its sections cover different
aspects of that activity, with the user's preferences, requirements and
personal context. A skill can start with one preference and grow over time.

# Instruction
1. Identify the choices the user taught.
Read the user messages and feedback under their IDs. The user evidence
index lists which current IDs you can cite.
Read the whole sequence before matching skills. For each distinct
correction, what would the user have wanted on the first attempt?

A local correction can reveal a choice between reasonable approaches.
Preserve explicit requirements and relevant personal circumstances.
Exclude one-time exceptions and corrections of ordinary errors.

""" + _ACCEPTANCE + """\
2. Check each choice against existing guidance.
Would the agent do this on a new request without being reminded?
Compare the actual rule, including its conditions, with the user's
choice. A similar rule can still miss part of the change. Use history
to understand the original scope. When the same choice recurs across
contexts, extend that rule without extending unrelated ones. Respect
later replacements and withdrawals wherever the older guidance occurs.

Loaded skills lists what was available for a reply. None means no skill
was loaded. Unknown means no selection record. Check what the agent did and how the
user reacted. Edit the scope for a misleading description or the body
for missing or mistaken guidance. Leave sufficient guidance unchanged
when the agent simply failed to follow it.

"""

_CHAPTERS = """\
3. Separate the activity from the step.
Imagine a personal handbook for this user. Which familiar kind of work
would be the chapter title? Which part of that work would be a section?
Use the chapter title for the skill. A useful title also fits ordinary
sibling tasks. If it describes only today's step, move up to the activity
that includes it. Stop before the title would group unrelated goals.

For each choice, picture the user asking for help with that part on a
different project. Choices that shape the same kind of outcome belong
in the same chapter. Choices that would guide different jobs belong in
different chapters, even if the jobs use the same material. A tool or
a subject can qualify a rule without defining the chapter.

Look for this chapter in the names, descriptions, sections and history.
A chapter with only one section may have a narrow description. Edit it
under its exact name and expand the description as needed. Create only
if the chapter is missing. The skill catalog, when supplied, lists all topics.
The existing skills section includes the available texts and histories.

For example, a user reviewing edited photos says, "Ease off the noise
reduction a little. I like some grain in my photos." In an empty library,
create "Photo Editing" with a section on noise reduction.

- Same activity. Later the user asks, "Could you shift the crop a little
  to the left so there's more space in front of the cyclist?" Edit
  "Photo Editing" to add a cropping section. The choice concerns room
  ahead of the subject. The direction of the shift depends on the photo.
- Different activity. When organizing those photos the user says,
  "Keep all the festival photos in one folder, even though it lasted
  three days. I usually look for photos by event." Create
  "Photo Organization" if needed. Filing photos helps the user find
  them, while editing changes how they look.

# Output Schema
Return a JSON object with a decisions array. Combine changes to the same
topic in one entry. Include independent topics in separate entries.
- operation: "edit" an existing topic or "create" a missing one. Use
  "skip" with a name and [] requirements only to record a useful new
  explanation of an already covered choice.
- name: copy an existing name exactly. For a new skill, name the
  whole activity as a concise chapter title that can hold more sections.
- requirements: express just the change in the user's own terms as a
  concise instruction for the next similar request. Trigger on the
  work itself, without requiring the user to repeat the preference.
  Preserve the conditions of each preference within the broader topic.
  Leave the implementation open unless the user chose it too.
- reason: briefly describe the situation and what the user chose for history.
"""

_JOINT_EVIDENCE = """\
- evidence_refs: IDs from the user evidence index that directly support this topic.
  For an accepted approach, cite the user's acceptance along with the
  request or correction it resolves. Cite each once.
"""

_ENDING = """
Omit unchanged topics and incidental observations. A skip with an
explanation needs the exact existing skill name and supporting evidence.
If nothing in the entire batch adds guidance or a useful explanation
and there is no withdrawal, return only this object, with no explanation:
{"decisions":[{"operation":"skip","name":null,"requirements":[],"reason":null,"evidence_refs":[]}]}

# Important Notes
Use general knowledge to organize related work. A broader topic never
justifies inventing guidance or extending a preference beyond its evidence.
Check each correction against your entries, including ones outside the
current skills. Trace guidance to what the user asked for, changed or
accepted. Each name may occur only once. A change to the
scope or body requires an edit, even if some guidance already fits.
"""

DECISION_PROMPT = _JOINT + _CHAPTERS + _JOINT_EVIDENCE + _ENDING

JOINT_HISTORY_NOTES = """
The earlier interactions section lists excerpts from previous sessions in order.
Treat them as observations. In evidence_refs, cite any episode IDs you
use alongside the current user evidence IDs. For an explicit withdrawal
or replacement, prefix the affected episode IDs with "withdraw:" and
omit their plain IDs. To withdraw only an earlier observation, use the
unnamed skip above with the current correction and withdrawal IDs in
evidence_refs.
"""

JOINT_HISTORY_COMPARE = """
Resolve the user's current request against the earlier interactions in time order.
Identify what the user actually chose, including choices made by accepting a reply.
Apply each later change only to the part it replaces. State the resulting behavior
in requirements so someone without the conversations could carry it out.

When the same work recurs, recover the step that serves the same purpose each time.
State it once, then say how to carry it out under each supported condition. Preserve
an earlier way of doing it when it still applies. A detail that varies between
examples is not a universal rule. Leave unrelated choices alone.

Check the proposed change against the latest request and each relevant earlier
situation. Would the right skill be found, and would its instructions work in each?
If existing guidance already works but the description excludes an intended use,
explicitly require the description to cover it. Cite the evidence for each change.
"""

PREFERENCE_PROMPT = """\
# Task
Identify what this user taught the assistant about how to do their work.
Describe each distinct choice in its own right, without grouping choices
into skills or deciding which files should change.

# Instruction
Start with the user's own messages and feedback. A local edit can reveal a preference between
reasonable alternatives. Respect the user's explicit constraints.

""" + _ACCEPTANCE + """\
Read the exchange to resolve references and see what was corrected.
Keep personal circumstances, changes of mind, withdrawals and useful
explanations. Use the user's choice to guide a new request with
different materials. Leave out parameters of this assignment alone.

Loaded skills shows what was loaded for a reply. None means no skills,
Unknown means no record. Use the supplied skills and their history to understand
the feedback. Distinguish a missed instruction from a change to it.
Preserve the user's signal even when an existing rule already covers it.

# Output Schema
Return a JSON object with a preferences array. For each choice give:
- activity: a short verb phrase for the recurring work, such as "edit a
  photo". Omit this project's particulars and the means used to do it.
- evidence_refs: only IDs from the user evidence index showing this choice. For
  an accepted approach, cite the acceptance along with the request or
  correction it resolves. Cite each once.
- context: briefly state the choice the user faced and why they made
  it if they explained it. Mention relevant loaded guidance if applicable.
- choice: a concise instruction for next time. Keep the user's conditions
  here, including any restrictions specific to a tool or situation.

# Important Notes
Leave out incidental details, alternatives left open and corrections
of ordinary mistakes. Silence alone supplies no evidence of acceptance.
Respect later corrections and one-time exceptions.
If no user message or feedback supplies a choice, return {"preferences":[]}.
"""

_ORGANIZE = """\
# Task
Organize the user's observed preferences in their personal skill library.

# Instruction
1. Use each activity to identify the kind of work the user wants done.
Use choice for the actual guidance. Its conditions apply to that rule
alone. Keep the intended result intact. Details found only in context
explain the feedback and must stay out of requirements.

2. Compare each choice with existing guidance and its history. Would
the agent already do this without a reminder? When the same choice
recurs in another context, extend only the rule supported there.
Edit misleading scope, missing instructions or changed preferences.
Leave adequate guidance unchanged when the agent merely failed to
follow it. Respect replacements and withdrawals.

"""

_PREFERENCE_EVIDENCE = """\
- evidence_refs: copy the IDs from the relevant preferences, each once.
  Keep each topic tied to the choices that support it.
"""

ORGANIZATION_PROMPT = _ORGANIZE + _CHAPTERS + _PREFERENCE_EVIDENCE + _ENDING

WORKFLOW_PROMPT = """\
# Task
What work will this user ask for again? What should change next time?

# Instruction
Read the sessions in order. Compare what the user asked for, what the
assistant actually did and what the user accepted or corrected. Even a
small edit can show how the user wants a step done. A brief
acceptance can support the main choice the user delegated. Leave incidental
details, unchosen alternatives and unexplained motives open. Distinguish
a proposal, a tool attempt and a confirmed result. Permission to act now
applies only to that action.

For each workflow, connect steps that depend on one another. Keep the
order, conditions, exceptions, timing and result the user needs. Include
personal facts only where they change a step. Compare earlier episodes
with the current evidence. When several explanations fit, generalize
only what they share. Respect later corrections and keep temporary
exceptions local.

If the assistant followed the current skill exactly, what would the user
still have to correct? Would the catalog lead to it from the task alone?
Compare the body and scope with the actual reply. candidate_skills were
offered and selected_skills were loaded ([] means none, null unknown).
Check versions. A missed or ignored skill with adequate guidance needs
no rewrite. History can explain a rule. Only the user supplies intent.

# Output Schema
Return a decisions array with one entry per workflow. Separate jobs
with independent goals. Several workflows can share one topic.
- workflow: name the recurring work, even if only one step is known.
- guidance: for each step, write concise text in the user's terms.
  Describe the needed change and what must stay true. Leave equivalent
  implementations open. For a skip, describe only the observation.
  Cite current user or feedback refs in evidence_refs. For acceptance,
  cite both request and response from the user. In context_refs cite
  the relevant assistant reply, tool events, results and earlier episode
  IDs, or use [].
- operation and target: edit an existing skill by skill_id, including
  to expand its scope or remove withdrawn guidance. Use create only for
  a missing topic, giving a short name for the kind of work as target.
  Use skip to retain a useful observation without changing a skill.
  Its target is an existing skill_id or null.

# Important Notes
When the user explicitly withdraws or replaces old evidence, prefix each
affected episode ID in context_refs with "withdraw:" and omit its plain
ID. This applies even if it never became a skill. Use skip with the
user's correction as evidence when only the earlier observation changes.
If there is nothing to retain, return {"decisions":[]}.
"""
