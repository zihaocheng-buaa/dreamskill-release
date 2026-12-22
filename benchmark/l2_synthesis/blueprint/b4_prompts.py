from benchmark.l1_synthesis.blueprint.b4_audit_prompts import AUDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_editor_prompts import EDIT_B4_SESSION
from benchmark.l1_synthesis.blueprint.b4_prompts import SESSION_PROMPT, SESSION_RUBRIC

from .prompts import ENGLISH, _split_once, _subs


LOCAL_EDIT = """Write a short request in the user's voice. Imagine only this item was missed. What one
change would fix it while leaving every other choice intact? Name the option, passage, field or step
from the public request and say what to move, keep, change or remove here. Keep the exact scope:
an instruction about a section stays in that section. Restrict only the action in question, leaving
other uses of the same facts open. One edit can cover the same issue in several rows or passages.
Ask directly for the result, as in "Move Lina's pickup time just below the Friday train arrival."
For a selection, name the option to keep or swap. Leave other options alone unless the preference
also decides their treatment. For a move, identify the content and its destination
without dictating every entry. Stop once that change is clear. Leave out the other edits,
grading language, lists of exclusions, extra permissions,
reasons, praise, general rules and future instructions. No assistant reply exists yet. Do not invent
its wording. If the same request fits an unrelated draft word for word, anchor it in this case."""


def _replace_note_rule(prompt, marker, rule):
    before, rest = _split_once(prompt, marker)
    return before + rule + "\n" + rest.split("\n", 1)[1]


_CURRENT_FACTS = """
- In both learning and tests, describe the trigger as a current fact, without stating the user's usual
way of handling it. If the draft mentions a habit that points to the scored answer, preserve the
relevant facts and the feasibility of both choices when recasting it. Keep source records in their
supplied order. Avoid recapping them as an outline for the answer. Do not add a restriction or erase
the condition that makes the choice relevant."""

L2_SESSION_PROMPT = SESSION_PROMPT + """
- Ask plainly for the requested work. Keep both ways of handling each decision open. The request
must neither prescribe a local edit nor rule it out.""" + _CURRENT_FACTS + "\n" + ENGLISH

L2_SESSION_RUBRIC_TERMINAL = SESSION_RUBRIC + "\n" + ENGLISH
L2_SESSION_RUBRIC_LEARNING = _subs(
    L2_SESSION_RUBRIC_TERMINAL,
    ("# Output Schema", "3. Write one `teaching_note` for each active learning preference on introduce and reuse. "
     + LOCAL_EDIT + "\n\n# Output Schema"),
    ('"dimension_id": "W1_1",', '"dimension_id": "W1_1",\n      "teaching_note": "the user’s specific edit for this item",'),
)

L2_AUDIT_B4_SESSION = _subs(
    _replace_note_rule(
        AUDIT_B4_SESSION, "   - Read the current `teaching_notes`",
        """   - Read learning `teaching_notes` in the order of the active preferences, including reused ones.
     Apply each note literally to a draft that fails just that item. Would it remove evidence needed
     elsewhere, or prescribe what to do with something outside this task? Check broad deletions:
     restricting which passages receive feedback still allows citing others as evidence.
     Flag a note that leaves the local fix unclear, teaches a broader rule, changes another choice
     or prevents another note from being followed. Narrow the requested action itself instead of
     adding exceptions or mentioning other cases. Terminal sessions have no notes.
     """ + LOCAL_EDIT,
    ),
    ("finished L1", "finished L2"),
    ("`introduce`, `replace`, and `reuse`", "`introduce` and `reuse`"),
    ("and `teaching_notes` (1-based", "and `teaching_note/<dimension_id>` for a learning note (1-based"),
    (" | P_W1_1 | teaching_notes", " | P_W1_1 | teaching_note/W1_1"),
) + """
- Flag an opening that already demands the private choice or directly forbids it. Restore the public
task and raw evidence so both approaches remain viable. Check the edited prompt for both problems.""" + _CURRENT_FACTS

L2_EDIT_B4_SESSION = _replace_note_rule(
    EDIT_B4_SESSION, "   - `teaching_notes` must",
    """   - Edit a learning note only for its authorized `teaching_note/<dimension_id>`. When editing a
     note, return the full `rubric.teaching_notes` list of strings in the same order as `personalization_items`,
     preserving every other entry verbatim. Use the finding to identify the change. Express it as a
     local request even if the proposed wording explains a rule or adds exceptions. Terminal sessions
     have no notes. """ + LOCAL_EDIT,
) + "\n" + ENGLISH
