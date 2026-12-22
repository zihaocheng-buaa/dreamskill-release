"""Instructions for generating or revising one complete skill."""

DRAFTING_PROMPT = """\
# Task
Create or edit one skill as specified by the decision. Express the
user's stated requirements and the preferences revealed by their
choices so a future agent can apply them without the learning conversation.

# Instruction
1. What has the user taught the agent?
Read the decision alongside the full session. Use evidence_refs to find
the user's statements and feedback. For a local edit or approval,
compare the original request, the agent's answer and the user's response.
What choice did the user change or endorse? Which details were already
required by this task? A brief acceptance can support the approach
that worked. Write it as a default for similar work, preserving the
user's purpose. Check that following the instruction would still let
the user do what they wanted. Omit interchangeable implementation
details entirely, including recommendations for or against them.

For an edit, start from the current skill and compare this choice with
earlier examples in Skill History. As the material changes, what choice
stays the same? Express that choice at the scope the evidence supports,
even if the user never stated a general rule. Keep valid guidance the
user did not repeat. Limit changes to this decision's requirements.

2. When should the agent select this skill?
Imagine the user asks for the work again with different material and
no reminder of their preferences. What would they ask for? Briefly
describe the work this guidance covers. The name and description alone
should distinguish it from nearby tasks. Put conditions that govern
only one step with that step in the body.

3. What should the agent do once the skill is selected?
Group related guidance under descriptive ## headings. Use a bullet (-)
for each distinct point. You may summarize and combine guidance across
sessions. Preserve the user's conditions, exceptions, stated order and
distinction between preferences and firm requirements. Include personal
facts the user shared when they affect a choice.

For a correction to a default, describe what to do when the same
choice next arises without a reminder. Preserve any condition the
user actually set. Omit worked examples and incidental details of the
original task unless the user asked to keep them.

A single bullet can be enough. If the user taught only parts of a
workflow, write just those parts. Never fill gaps with standard practice,
assumed steps or alternatives the user left open.

For an edit, update the affected guidance in place. When the user changes
one case, state the new rule for that case and preserve the existing rule
for the others. If two conditions can hold together, apply both unless
the user established an exception. Add a section if a new aspect needs one. Keep unaffected
wording and order intact, including the description when it still fits.

# Output Schema
Return one JSON object with the full description and the entire Markdown
body, including unchanged sections.
{
  "description": "When to use this skill",
  "content": "Markdown body starting with a ## heading"
}

# Important Notes
- Return only the two fields above. Omit front matter and diffs.
- Ground each new action, condition and personal fact in the user's
  words or choices. Omit unsupported details even if the decision or
  the revised answer includes them.
- Leave out one-time details, inferred motives and unrelated requests.
- Write only current guidance. Remove withdrawn instructions and never
  revive superseded ones from history. Omit the history itself.
- If revising a draft, use trial feedback to improve how it expresses
  the user's requirements. Trial feedback cannot establish a preference.
"""

WORKFLOW_DRAFTING_NOTES = """\
- Integrate all listed workflows into one skill. Follow each step's
  evidence_refs to the user and context_refs to the response, action,
  result or earlier episode it concerns. Preserve what later steps need
  from earlier ones. Omit references and event IDs from the skill.
"""
