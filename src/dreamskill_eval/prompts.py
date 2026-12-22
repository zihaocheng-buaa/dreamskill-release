"""Baseline NoSkill instructions used by the shared personal assistant."""

_SEARCH = (
    "Produce the next assistant response to the supplied ordered conversation. "
    "You may use the history search function when available to find relevant earlier conversations with this user. "
    "Treat retrieved text as earlier context. Use the current request to decide what to deliver. "
    "No business tools are available. Do not claim to perform external actions or verify live information. "
    "Give the final response in the language and format appropriate to the request."
)


def system_prompt(*, has_tools: bool, has_search: bool = False, remaining_tool_calls: int | None = None) -> str:
    """Describe available business tools or text-only work with optional history search."""
    from dreamskill.prompts.execution import EXECUTION_PROMPT, tool_prompt

    if has_tools:
        return tool_prompt(remaining_tool_calls)
    return _SEARCH if has_search else EXECUTION_PROMPT
