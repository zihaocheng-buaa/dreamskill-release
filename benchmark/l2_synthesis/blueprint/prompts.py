from benchmark.data import require
from benchmark.l1_synthesis.blueprint import b3_audit_prompts as audit
from benchmark.l1_synthesis.blueprint import b3_prompts as outlines


def _split_once(text, sep):
    require(text.count(sep) == 1, f"expected exactly one prompt marker {sep!r}")
    return text.split(sep, 1)


def _sub(text, old, new):
    before, after = _split_once(text, old)
    return before + new + after


def _subs(text, *replacements):
    for old, new in replacements:
        text = _sub(text, old, new)
    return text


ENGLISH = "Write all generated text in concise, idiomatic English, and design tasks whose deliverables are completed in English."


_LOCAL_CHOICE = (
    "For each active preference imagine one concrete edit a user could request after reading the first draft. "
    "It can address a whole block or the same issue in several places. The user can name the current change "
    "without giving a general rule, rationale or future instruction. Keep both the edit and its opposite "
    "compatible with the request. Never require either approach, even indirectly by naming a subtask or "
    "preparing the source around it. When the choice concerns who, how many or in what order, give the "
    "available people or items without selecting them in the request. Keep flexible options genuinely "
    "available. When testing how to reorder or regroup information, check both the order of mentions in the "
    "request and the order of the raw material. Use a natural source where copying that order would "
    "miss the choice. For each choice in a combination, picture a complete draft missing only that "
    "choice. If another choice guarantees it or makes it unreachable, give each a necessary, "
    "independent part of the same job."
)
_DESIGN_CHOICE = (
    _LOCAL_CHOICE + " Show the trigger through current facts or raw material. Keep the user's usual treatment of it "
    "private. If the choice concerns which part to address, include genuinely actionable material both "
    "inside and outside that part. Leave the extent of the response open. For a private ordering "
    "choice, refer to the attachment as a whole in the request without listing its sections. For "
    "selections, vary the answer's list position and incidental ranks across occasions, including "
    "tests. If the best fit also costs most or least, let it fall between two rivals on price next "
    "time, unless price itself decides the choice. Keep a real trade-off.\n"
    "   - Compare the closest pair of tasks. Could the same answer work after swapping names, figures "
    "and subject matter? Change what the assistant must work out, such as the cause of a mistake or a "
    "conflict between commitments. Source samples illustrate the kind of work. Build each set of facts "
    "from the new event instead of filling in the same template."
)
_INDEPENDENT_SUPPORT = (
    "Link each learning session to the earlier learning steps whose project, exchange or materials it continues "
    "in `uses`. Give their step numbers starting at 1, or [] for a fresh occasion. Each introduction needs a "
    "later reuse that shares no material source, even indirectly. Imagine the user's first local edit. "
    "Which incidental fact could also explain it? At the first independent reuse, keep the trigger but reverse or remove "
    "that fact so the two explanations predict different edits. If the chosen supplier also delivered "
    "fastest, let another viable supplier win on speed next time. For a selection limit, change how many "
    "viable options remain after the other choices. Keeping a fixed number must look different from "
    "keeping everything or just dropping the weakest option. "
    "For an ordering choice, change the source order. Keep this reasoning private. "
    "Look for another real occasion where a different constraint, "
    "trade-off or combination would distinguish a remaining explanation. Include it when it teaches "
    "something the earlier cases could not."
)
_REVIEW_SUPPORT = (
    "For each preference reconstruct the local corrections a learner could see. The private scope is not "
    "evidence. Check that at least one reuse has no common material source with the introduction, even "
    "indirectly. Identify a plausible alternative tied to a fact in the first situation. Find the later "
    "case where it predicts a different edit. Count the options left after the other choices. Keeping "
    "everything available cannot teach a limit. If a contrast is missing, name the fact to vary while "
    "preserving the trigger in learning. A test cannot teach the distinction. In `uses` check only direct "
    "continuations of a project, exchange or material. A new task reusing a preference alone needs no link."
)
_TRANSFER = (
    "Compare each tested decision to those corrections. When a scope lists several triggers, look for a "
    "shared reason a learner can infer before extending the choice to an unseen trigger. If an equally "
    "plausible narrower reading would change the answer, support the distinction in learning or test "
    "only the shared ground. Check for shortcuts across learning and tests. Could copying the order of "
    "mentions or source sections earn credit for reordering them? Does the same list position, extra "
    "benefit or drawback keep identifying the right option? Break each pattern with a natural contrast "
    "on selected occasions, keeping the decision fixed. A position may repeat. New subject matter "
    "alone does not imply a missing distinction."
)
_PRESERVE_SUPPORT = (
    "When replacing a repeated occasion, check which introductions or independent reuses would be "
    "lost. Preserve those opportunities in fresh situations, even if the suggested fix omits them. "
)
_COMBINATIONS = (
    "With multiple preferences, combine each with another at least once in learning and at least once in "
    "terminal. Use each single-preference active set at most once in each phase. With four or more "
    "preferences include a combination of at least three in each phase. With just one preference, use at "
    "least two genuinely different occasions in each phase."
)

_start, _ = _split_once(outlines.WORKFLOW_TIMELINE, "2. **Follow the stable")
_start = _subs(
    _start,
    (", and—only where `Earlier Prefer` is supplied—shifted from the earlier personal rule to `Prefer`", ""),
    ("introducing or replacing a rule", "introducing a rule"),
)
_, _raw = _split_once(outlines.WORKFLOW_TERMINAL, "2. **Write opening-turn queries")
_raw, _ = _split_once(_raw, "   - Because all preferences")
WORKFLOW_TIMELINE = _start + """2. **Give each personal choice independent opportunities for a local correction**
   - Use only `introduce`, `reuse` and `not_applicable`. Introduce each preference once, then reuse it in a later learning session. Until a preference is introduced omit it. From its introduction onwards include it once per session, using `not_applicable` when its scope is absent.
   - For multiple preferences, use each single-preference active set at most once. Combine every preference with another in at least one learning session. With four or more preferences include a learning occasion combining at least three.
   - """ + _INDEPENDENT_SUPPORT + """
   - """ + _DESIGN_CHOICE + """

3. **Write opening-turn queries""" + _raw + """
# Output Schema
{"sessions":[{"query":"natural request for one primary deliverable","materials":null,"uses":[],"dimensions":[{"index":1,"state":"introduce | reuse | not_applicable"}]}]}

# Important Notes
For each preference return only index and state. Include uses on every session. A continuing task still needs its own facts and full raw materials. It must make sense after any competent response to the earlier task.
""" + ENGLISH

_terminal, _rest = _split_once(outlines.WORKFLOW_TERMINAL, " For any replaced preference")
_, _rest = _split_once(_rest, "\n\n2. **Write opening-turn queries")
WORKFLOW_TERMINAL = _terminal + """ For one preference, include at least two genuinely different new occasions.
   - Use only distinctions supported by the learning situations. If competing explanations still fit the local edits, test what they agree on.
   - A scope may list several ways to trigger the same choice. Use the one that fits.
   - """ + _DESIGN_CHOICE + """

2. **Write opening-turn queries""" + _rest + """
- Start each test from a development absent from the learning tasks. If those tasks used a full standard export, try a focused extract with a later correction or two conflicting records to reconcile. Supply complete facts for this job. Never reproduce a prior sequence of cases, statuses or errors row for row, even under new labels. Keep the user's decision transferable while making the old answer unusable.""" + "\n" + ENGLISH

AUDIT_B3_WORKFLOW = _subs(
    audit.AUDIT_B3_WORKFLOW,
    ("reuse alongside another introduction or replacement", "reuse alongside another introduction"),
    ("When an earlier practice exists, look for meaningful use of the earlier practice before the change and of the new one afterwards.",
     "Check the choice implied by local edits, without assuming that the user explains it. "
     + _REVIEW_SUPPORT + " " + _TRANSFER + " When flagging ambiguity, name the alternative, the edits "
     "it also explains and the concrete decision that would differ. For a missing or mistaken direct link, "
     "target learning/<step>/uses. Use learning/sessions if the learning situations lack independent support."),
    ("After the individual reviews pass, assess the merged changes for consistency, progression and transfer.",
     "After individual reviews, recheck the assigned choices on the changed facts. If new information "
     "rules out a path before the choice is reached, that occasion no longer exercises it. Flag effects "
     "on the sequence, assignments or transfer. A repeated local wording concern is still local."),
    (" and that a replaced preference yields an observable difference between the old and new choices", ""),
    ("including every affected occasion when a problem recurs. Number each phase from 1. A target authorizes one address. Use separate findings for linked fields.",
     "citing all similar occasions in evidence. Number each phase from 1. Give each field to change "
     "its own finding. Never combine several paths in one target."),
    ("With two or more preferences, keep a combined learning occasion and test every preference alongside another at least once. With four or more, keep at least one test combining three or more.",
     _PRESERVE_SUPPORT + _COMBINATIONS),
)

AUDIT_B3_SESSION = _subs(
    audit.AUDIT_B3_SESSION,
    ("At introduce and replace, the user teaches through feedback after the first answer.",
     "During learning the user can request one local change at a time after the first answer."),
    ("When both versions are relevant, check that the choice can distinguish them.",
     _LOCAL_CHOICE + " Check both directions on a shared passage. Flag overlap even if only the "
     "more specific choice guarantees the broader one. Respect the original scope of each."),
)

EDIT_B3_SESSION = audit.EDIT_B3_SESSION + "\n" + _LOCAL_CHOICE + "\n" + ENGLISH

EDIT_B3_OUTLINES = _subs(
    audit.EDIT_B3_OUTLINES,
    ("Stable preferences need later reuse. With Earlier Prefer, introduce the earlier practice, reuse it, replace it with Prefer and reuse the new practice in four distinct learning steps.",
     "Reuse each preference after its introduction. " + _PRESERVE_SUPPORT + _INDEPENDENT_SUPPORT + " " + _TRANSFER),
    ("Use any singleton active set at most once. Give replaced preferences a test separating the earlier and current choices.",
     _COMBINATIONS + " " + _LOCAL_CHOICE + " Show triggers through facts. Do not copy the scope into "
     "the request or add disclaimers about absent conditions to justify the assigned states."),
    ('"materials":null,"dimensions":[{"index":1,"state":"introduce"}]',
     '"materials":null,"uses":[],"dimensions":[{"index":1,"state":"introduce"}]'),
    ("List only the restructured phases.", "List only the restructured phases. Include uses on every learning "
     "session and never on terminal tests. Keep the same sources for retained materials, renumbering uses to match "
     "the new order. Preserve both the source and its dependent task unless authorized to revise their relationship."),
) + "\n" + ENGLISH
