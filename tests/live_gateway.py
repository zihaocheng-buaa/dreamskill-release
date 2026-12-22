"""Optional real-gateway smoke tests (Spec #60 §8.3; not collected by default pytest).

Run explicitly with DREAMSKILL_SMOKE_CONFIG pointing to a unified Spec #60 YAML file:
    DREAMSKILL_SMOKE_CONFIG=/path/to/config.yaml uv run --locked python -m pytest -q tests/live_gateway.py::test_native_stream
    DREAMSKILL_SMOKE_CONFIG=/path/to/config.yaml uv run --locked python -m pytest -q tests/live_gateway.py::test_tool_stream
"""

from __future__ import annotations

import asyncio
from importlib.metadata import version
import json
import os
from pathlib import Path
from typing import Literal
import uuid

from pydantic import BaseModel, ConfigDict
import pytest

from dreamskill import RoleConfig, load_config
from dreamskill.runtime import CallSpec, ChatMessage, ModelRuntime
from dreamskill.storage.runs import RunArchive, read_call


class SmokeDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selected_id: str
    reason: str


def _load_smoke_role(mode: Literal["native", "tool"]) -> tuple[Path, RoleConfig]:
    cfg_env = os.environ.get("DREAMSKILL_SMOKE_CONFIG", "").strip()
    if not cfg_env:
        pytest.skip("DREAMSKILL_SMOKE_CONFIG is not set; skipping optional live gateway smoke check.")
    app_cfg = load_config(cfg_env)
    base_role = app_cfg.resolve_role("learner")
    role = base_role.model_copy(update={"stream": True, "output_mode": mode, "max_repair_attempts": max(base_role.max_repair_attempts, 2)})
    return app_cfg.runs_dir, role


def _run_gateway_probe(mode: Literal["native", "tool"]) -> dict[str, object]:
    runs_dir, role = _load_smoke_role(mode)
    run_id = f"live-gateway-{mode}-{uuid.uuid4().hex[:8]}"
    archive = RunArchive.create(runs_dir, run_id=run_id)

    rejected_once = False

    def validate(item: SmokeDecision) -> None:
        nonlocal rejected_once
        if item.selected_id not in {"skill-alpha", "skill-beta"}:
            raise ValueError("selected_id must be 'skill-alpha' or 'skill-beta'")
        if not rejected_once:
            rejected_once = True
            raise ValueError("Deterministic check: choose 'skill-beta' instead and confirm your reason.")
        if item.selected_id != "skill-beta":
            raise ValueError("Please update selected_id to 'skill-beta' as requested.")

    async def execute() -> SmokeDecision:
        async with ModelRuntime({"learner": role}, archive=archive) as runtime:
            return await runtime.structured(
                "learner",
                [
                    ChatMessage(
                        role="system",
                        content="Return a SmokeDecision choosing selected_id from ['skill-alpha', 'skill-beta'] with a short reason.",
                    ),
                    ChatMessage(role="user", content="Pick skill-alpha for this smoke test."),
                ],
                SmokeDecision,
                validate=validate,
                call=CallSpec(call_id=f"live-{mode}", kind="learn", stage="decision", action="decide"),
            )

    result = asyncio.run(execute())
    call_rec = read_call(archive.run_dir / "calls" / f"live-{mode}.json")
    assert result.selected_id == "skill-beta"
    assert len(call_rec.attempts) >= 2
    assert call_rec.status == "succeeded"

    summary = {
        "run_id": run_id,
        "run_dir": str(archive.run_dir),
        "base_url": role.base_url,
        "model": role.model,
        "output_mode": mode,
        "stream": role.stream,
        "reasoning_effort": role.reasoning_effort,
        "packages": {
            "pydantic-ai-slim": version("pydantic-ai-slim"),
            "openai": version("openai"),
        },
        "result": result.model_dump(mode="json"),
        "attempts": len(call_rec.attempts),
        "reasoning_provided": any(a.reasoning_provided for a in call_rec.attempts),
        "tool_calls": [a.tool_calls for a in call_rec.attempts if a.tool_calls],
        "usage": call_rec.usage.model_dump(mode="json"),
        "usage_status": call_rec.usage.status,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def test_native_stream() -> None:
    summary = _run_gateway_probe("native")
    assert summary["output_mode"] == "native"


def test_tool_stream() -> None:
    summary = _run_gateway_probe("tool")
    assert summary["output_mode"] == "tool"
    assert summary["tool_calls"]
