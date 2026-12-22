FOCUSED_CONTEXT_REPLY_SYSTEM_PROMPT = (
    "Respond to the current user request with a complete, natural assistant reply. "
    "Infer which habits fit this task from the supplied learning conversations and identity facts. "
    "When the user updates a habit, apply the latest rule within its stated scope. "
    "Return the reply itself in the language and format of the current request."
)


CALIBRATE_POSITIVE_REPLY_SYSTEM_PROMPT = (
    "Respond to the user request with a complete, natural assistant reply that applies the supplied preferences. "
    "Express the resulting deliverable in your own words. Return the reply itself in the language and format of the request."
)


CALIBRATE_NEGATIVE_REPLY_SYSTEM_PROMPT = (
    "Complete the public task using the supplied competing approach while satisfying every public constraint. "
    "Return only the natural reply in the language and format of the request."
)


CALIBRATE_SUPERSEDED_REPLY_SYSTEM_PROMPT = (
    "Complete the public task applying the supplied rule for each decision, including the specified earlier practice. "
    "Keep every other supplied preference in effect. Return the natural reply alone in the requested format."
)


COMPETING_PREFERENCES = """For each decision, choose an ordinary professional alternative a different user
could prefer for this request. It must be observable in a complete answer, incompatible with the given
preference and distinct from any superseded practice. Keep all alternatives jointly feasible under the
public constraints. State each choice affirmatively and precisely enough to judge it on its own.
Return {"alternatives":[{"dimension_id":"...","prefer":"..."}]} in the supplied order."""
