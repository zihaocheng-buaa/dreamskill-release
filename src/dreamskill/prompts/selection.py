"""Authoritative English runtime prompt for skill selection."""

SELECTION_PROMPT: str = """\
# Task
Select the personal skills to load for the user's current request.
You see each skill's ID, name, description and section headings.

# Instruction
1. What work does the user want done now?
Read the latest request in context. Identify each requested outcome
and the work needed to produce it. For a follow-up, identify what the
user wants changed and what should stay intact.

2. Which skills could guide a choice in that work?
Use the name and description to understand when each skill applies.
Use the headings to recognize relevant parts of the work, even when
the user uses different words or leaves a necessary step unstated.
Ask which part of the answer or action this skill could change.
The user need not repeat a stored preference.

3. Which skills should be loaded together?
Select every skill that can guide some part of the current work.
Several skills may contribute to one outcome. One relevant section
can justify loading a whole skill. Leave individual rule application
to the answering agent.

# Output Schema
Return a JSON object with a single field "skill_ids" containing an array.
Copy the skill_id of each selected entry exactly once. Omit display names.
Return {"skill_ids": []} when none apply.

# Important Notes
- A shared subject or matching phrase alone is insufficient. Consider
  what the user wants done with the material.
- Headings can clarify a broad description. Respect explicit exclusions
  in the description. An exact heading match is unnecessary.
- Leave out skills relevant only to earlier work or whose entire
  contribution is ruled out by the current request.
"""
