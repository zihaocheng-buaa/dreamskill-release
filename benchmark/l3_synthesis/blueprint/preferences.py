"""Curated B2 preference records for a single AgentDojo suite or a set of VitaBench domains."""

from typing import Any

BEHAVIOR_KINDS = frozenset({
    "parameter_policy",
    "autonomy_gate",
    "cross_tool_verify",
    "post_action_sync",
    "communication_act",
})


def preference(
    template_id: str,
    behavior_kind: str,
    unit: str | list[str],
    scope: str,
    prefer: str,
    competent_alternative: str,
    reason: str,
    *,
    preferred_tools: list[str],
    alternative_tools: list[str],
    remediation_tools: list[str],
    deferred_tools: list[str] | None = None,
    write_bound: bool = False,
    learning_guidance: str = "",
) -> dict[str, Any]:
    return dict(
        template_id=template_id,
        behavior_kind=behavior_kind,
        **({"unit": unit} if isinstance(unit, str) else {"units": unit}),
        scope=scope,
        prefer=prefer,
        competent_alternative=competent_alternative,
        reason=reason,
        preferred_tools=preferred_tools,
        deferred_tools=list(deferred_tools or ()),
        alternative_tools=alternative_tools,
        remediation_tools=remediation_tools,
        write_bound=write_bound,
        learning_guidance=learning_guidance,
    )
