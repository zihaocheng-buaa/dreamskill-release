"""Shared text responder for use and closed-book verification."""

from __future__ import annotations

from collections.abc import Sequence

from dreamskill.contracts.conversation import InputMessage
from dreamskill.contracts.library import SkillVersion
from dreamskill.prompts.ablation import CONTEXT_APPLICATION
from dreamskill.prompts.execution import EXECUTION_PROMPT, SKILL_APPLICATION_PROMPT, tool_prompt
from dreamskill.runtime import CallSpec, ChatMessage, ModelRuntime
from dreamskill.runtime.types import ToolExecutor, ToolInput
from dreamskill.storage.library import render_skill


async def respond(
    messages: Sequence[InputMessage],
    selected_skills: Sequence[SkillVersion],
    runtime: ModelRuntime,
    *,
    call: CallSpec,
    neutral_context: bool = False,
    deadline: float | None = None,
    tools: Sequence[ToolInput] | None = None,
    tool_executor: ToolExecutor | None = None,
    max_tool_calls: int = 20,
) -> str:
    """Generate one visible assistant response from messages and selected pinned skill versions."""
    system = tool_prompt(max_tool_calls) if tools else EXECUTION_PROMPT
    chat_messages = [ChatMessage(role="system", content=system)]
    if selected_skills:
        application = CONTEXT_APPLICATION if neutral_context else SKILL_APPLICATION_PROMPT
        chat_messages.append(ChatMessage(role="system", content=application))
        chat_messages.extend(ChatMessage(role="system", content=render_skill(skill)) for skill in selected_skills)
    chat_messages.extend(ChatMessage(role=message.role, content=message.content) for message in messages)
    if tools:
        return await runtime.text_with_tools(
            "responder", chat_messages, tools=tools, tool_executor=tool_executor,
            max_tool_calls=max_tool_calls, tool_prompt=tool_prompt, call=call, deadline=deadline,
        )
    return await runtime.text("responder", chat_messages, call=call, deadline=deadline)
