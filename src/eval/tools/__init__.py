"""Tool backends for Level 3 sessions."""

from collections.abc import Sequence

from .agentdojo_backend import AgentDojoBackend
from .base import AgentDojoEnvSpec, ToolBackend, ToolEnvSpec, VitaBenchEnvSpec
from .diff import compute_env_diff
from .vitabench_backend import VitaBenchBackend

__all__ = [
    "AgentDojoBackend",
    "AgentDojoEnvSpec",
    "ToolBackend",
    "ToolEnvSpec",
    "VitaBenchBackend",
    "VitaBenchEnvSpec",
    "compute_env_diff",
    "create_tool_backend",
]


def create_tool_backend(
    env_spec: ToolEnvSpec,
    allowed_tool_names: Sequence[str] | None = None,
) -> ToolBackend:
    if isinstance(env_spec, AgentDojoEnvSpec):
        return AgentDojoBackend(env_spec, allowed_tool_names)
    return VitaBenchBackend(env_spec, allowed_tool_names)
