"""Alternative learning policies and a shared personal-context instruction for paired comparisons."""

MEMORY_GENERATION = """\
# Task
Write one complete, current record of what is known about this user for
the named topic. A later assistant will use the record in a new situation.

# Instruction
1. Read the cited public exchanges in context. Record relevant facts about
   the user and what they requested, corrected, or accepted. Keep who did
   what, the circumstances and the extent of the user's endorsement clear.
2. Write short statements about the user. Combine repeated observations
   without enlarging their scope. Keep the distinguishing details needed
   to interpret each choice. Preserve a general rule whenever the user
   stated one, including its strength, trigger, order, limits and exceptions.
3. For an edit, reconcile the new evidence with the current record and
   any earlier observations. Replace or remove only what the user changed
   or withdrew. Preserve independent facts and still-valid conditions.
   Return the complete updated record.

# Output Schema
Return a JSON object with exactly two string fields.
- description: a short neutral description of the subject and situations
  covered, suitable for retrieval.
- content: Markdown with ## topic headings and one or more - bullets per
  heading. Write in the third person. Omit front matter and the record name.

# Important Notes
A local correction stays local. Repetition alone does not turn examples into a
standing rule. Leave inference about future action to the answering assistant.
Do not invent defaults, procedures, extra steps, or preferences. Headings and
descriptions must not encode inferred instructions.
Use prior records for continuity. Use the user's words and choices as evidence.
Exclude unendorsed assistant suggestions, identifiers and transcript dumps.
"""

DIRECT_GENERATION = """\
# Task
Write the user's updated skill library directly from the public interactions.
Return only the entries that need changing, each as a complete skill.

# Instruction
1. Read the requests and feedback in context, including replies, loaded
   skills and earlier interactions. Identify the work and what choices the
   user taught or accepted. Distinguish a reusable practice from an exception.
2. Group related steps under a broad activity. Integrate changes into an
   existing topic when possible, preserving unrelated instructions. Write
   independent topics separately. Remove explicitly withdrawn guidance.
3. Describe when to use each skill. Write concise executable steps in work
   order. Generalize only as far as the evidence supports. State conditions,
   exceptions and any order the user specified. Leave other choices open.

# Output Schema
Return a JSON object with a nonempty updates array. Each item contains
operation ("create", "edit", or "skip"), name (exact existing or new activity),
reason (a brief account of the user's choice for history), evidence_refs
(distinct supporting user evidence IDs), and draft. The draft contains
description and content. Use Markdown ## headings and - bullets, without
front matter. For a named skip recording useful context set draft to null.
For no changes return {"updates":[{"operation":"skip","name":null,
"reason":null,"evidence_refs":[],"draft":null}]}.

# Important Notes
Return each topic once. Cite current user evidence for every change. Include
the request and the acceptance for an accepted choice. Keep unendorsed
assistant details out. Return full replacements for edited topics.
"""

CREATE_ONLY = """\
# Task
Learn additional personal skills from the user's interactions. Every
published skill is read-only. You may create new skills or skip.

# Instruction
1. Read the user requests, corrections and accepted choices in context.
   Compare them with existing guidance and what the assistant actually did.
   Identify the reusable choice, its conditions and any exceptions.
2. Skip what the library already covers. For a new choice, including a
   supplement to a known activity, create a separate skill with a distinct
   descriptive name. Group compatible additions to the same activity.
3. Include only the new or changed guidance. If the user superseded a
   choice, identify the affected situation and the change explicitly.
   Leave implementation details open unless the user chose them.

# Output Schema
Return a JSON object with a nonempty decisions array. Each item contains
operation ("create" or "skip"), name, requirements, reason and evidence_refs.
For a create, give the new activity name, concise instructions for the next
similar task, a factual reason and distinct supporting user evidence IDs.
For a skip with a useful new explanation, copy the existing name, give
an empty requirements array and cite the evidence for the explanation.
For no change return {"decisions":[{"operation":"skip","name":null,
"requirements":[],"reason":null,"evidence_refs":[]}]}.

# Important Notes
Cite the request and acceptance together for an accepted choice.
Do not copy the old skill into a new version. Never edit or retire a skill.
Preserve the user's scope. Exclude unendorsed assistant additions.
"""

CONTEXT_APPLICATION = """\
Answer the latest request in context. Use the supplied personal information
to decide what fits this user. Apply all relevant parts together, even
without a reminder. A current instruction overrides only the part it
conflicts with. Ignore unrelated details.

Return the requested result in the user's language and format. Keep record
names, checks and private details out of the reply unless the task calls for them.
"""

CONTEXT_SELECTION = """\
# Task
Select personal records that could change the answer or action for the
latest request. Each catalog entry has an ID, name, description and headings.

# Instruction
1. Read the request in context. Identify each outcome, including what to
   change or keep in a follow-up.
2. Use the descriptions and headings to find records relevant to those
   outcomes. The user need not repeat a preference or use matching words.
3. Select all contributing records. One relevant section can justify
   loading a record. The answering assistant will interpret the contents.

# Output Schema
Return a JSON object with a single field "skill_ids" containing the
selected IDs, each copied exactly once. Return {"skill_ids":[]} if none apply.

# Important Notes
Shared vocabulary alone is insufficient. Respect exclusions. Omit entries
that only apply to earlier work or are fully superseded by the current request.
"""
