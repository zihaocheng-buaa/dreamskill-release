"""Blind grading with ordered, program-assigned criterion identifiers."""

from __future__ import annotations

from typing import Any

from dreamskill.contracts.evolution import JudgeOutput, ValidationTaskOutput
from dreamskill.presentation import format_material
from dreamskill.prompts.judge import JUDGE_PROMPT
from dreamskill.runtime import CallSpec, ChatMessage, ModelRuntime


def numbered_checks(task: ValidationTaskOutput) -> dict[str, list[dict[str, str]]]:
    return {
        group: [
            {"criterion_id": f"{prefix}{index}", "criterion": criterion}
            for index, criterion in enumerate(checks, 1)
        ]
        for group, prefix, checks in (
            ("task_checks", "T", task.task_checks),
            ("preference_checks", "P", task.preference_checks),
        )
    }


def judge_payload(task: ValidationTaskOutput, response: str) -> dict[str, Any]:
    return {"request": task.request, **numbered_checks(task), "response": response}


def validate_judge_output(output: JudgeOutput, task: ValidationTaskOutput) -> None:
    expected = [row["criterion_id"] for group in numbered_checks(task).values() for row in group]
    actual = [result.criterion_id for result in output.criterion_results]
    if actual != expected:
        raise ValueError(f"include each criterion_id exactly once in order {expected}, got {actual}")


async def judge(
    task: ValidationTaskOutput, response: str, runtime: ModelRuntime, *, call: CallSpec,
) -> JudgeOutput:
    return await runtime.structured(
        "response_judge",
        (
            ChatMessage(role="system", content=JUDGE_PROMPT),
            ChatMessage(role="user", content=format_material(judge_payload(task, response))),
        ),
        JudgeOutput,
        validate=lambda parsed: validate_judge_output(parsed, task),
        call=call,
    )
