"""Prompt for writing opening requests in the persona's voice."""

VOICE_OPENINGS = """Write short first-person English requests in this user's voice. Vary the requests
across the supplied work domains and ordinary themes. Use any voice examples for phrasing and tone.
Ask for concrete outcomes and leave the way to achieve them open. Keep personal habits, technical
log fields, raw tool names with underscores, braces and square brackets out of the requests.

Return only {"utterance_pool": [{"ref": "...", "text": "..."}]}. Give each opening distinct text
and a unique reference. If given a correction, return the complete corrected object."""
