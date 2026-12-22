"""Check the reach of explicit withdrawals across the active skill library."""

def audit_prompt(*, workflow: bool, single: bool) -> str:
    source = (
        "The only proposed edit is the source. Include its skill in any nonempty result."
        if single else
        "- source_names: copy the names of the edits establishing this withdrawal. "
        "Include each source skill in the result. Leave out prefixes and evidence IDs."
    )
    evidence = (
        "- evidence_refs: cite only current user messages or feedback from the relevant steps. "
        "Include evidence from each source edit, once per ref."
        if workflow else ""
    )
    return f"""
# Task
Identify rules the user explicitly wants removed from future use, including
copies in other skills. Use only the supplied conversation as evidence.

# Instruction
Check each edit against the user's words. Only report a withdrawal if
the user asks to forget, stop using or discard a rule. Include an explicit
replacement that rules out the old behavior entirely. Ordinary edits to
a value or a condition, a narrower exception with the rest unchanged,
additions and restatements belong in the edited skill alone. Leave them
out of withdrawals. Find every copy of withdrawn guidance, including
dependent instructions. Keep unrelated rules intact.

# Output Schema
Return one JSON object with a withdrawals array. Return an empty array
when nothing was withdrawn. For each affected skill, include:
- name: copy its exact name from Active skills.
- requirement: what to remove or replace and what to preserve.
- retire: a boolean.
{source}
{evidence}
Combine all changes to each skill into one entry.

# Important Notes
Set retire to true only if the user withdrew the entire skill and no
valid guidance remains. A replacement or a partial change normally leaves
useful guidance. Removing a preference does not imply its opposite.
"""
