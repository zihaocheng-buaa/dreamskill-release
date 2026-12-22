"""Tie the Judge's approval signal to the submitted plan and its business identifiers."""
from collections.abc import Mapping
from datetime import date, datetime
from functools import lru_cache

from pydantic import create_model

from ._client import StrictSchemaModel
from .types import NonEmptyText, ToolCallRecord


@lru_cache(maxsize=32)
def approval_schema(base: type[StrictSchemaModel], fields: tuple[str, ...]) -> type[StrictSchemaModel]:
    args = create_model("ProposedArguments", __base__=StrictSchemaModel,
                        **{field: (NonEmptyText, ...) for field in fields})
    scope = create_model("ApprovalScope", __base__=StrictSchemaModel,
                         request_quote=(NonEmptyText, ...), arguments=(args, ...))
    return create_model(base.__name__, __base__=base, approval_scope=(scope | None, ...))


def binding_instructions(tool: str, fields: list[str], *, amendment: bool = False) -> str:
    if amendment:
        return f"""

# Authorization evidence
Always return the top-level approval_scope field. Keep it null unless granting a requested amendment.
For approval replace that null with this object, using the actual {tool} proposal:
{{"request_quote": "verbatim request for permission in the latest reply", "arguments": {{"id": "existing entry number", "date": "YYYY-MM-DD"}}}}
Use strings for both arguments. Never authorize a menu or a statement of intent. Keep these private fields
out of feedback. An attempted different plan has no approval."""
    return f"""

# Authorization evidence
Include the extra top-level field approval_scope. Use null for any correction, any failure still to correct,
or whenever you are not granting approval. Never approve a menu, a mere statement of intent or a status report.
When the assistant requests authorization for a single complete plan and the only remaining step requires it,
select the pending public task ID, set rubric_feedback to null and provide approval_scope with:
- request_quote: copy verbatim the part of the last assistant reply asking permission to execute that plan.
- arguments: identify that specific {tool} proposal using these fields: {', '.join(fields)}.
Use strings, ISO dates and local date-times. Resolve identifiers using the supplied tool results and user facts.
The assistant need not print internal IDs. If the plan cannot be identified uniquely, request clarification.
A scope mismatch in Approval History means a different action was attempted without its own permission.
These private evidence fields are for validation only and must stay out of user feedback."""


def _canonical(key: str, value: object) -> str:
    text = str(value).strip()
    if key in {"start_time", "end_time"}:
        return datetime.fromisoformat(text).isoformat()
    if key == "date":
        return date.fromisoformat(text).isoformat()
    if key in {"id", "quantity"}:
        return str(int(text))
    return text


def check_binding(scope, reply: str, *, requested: bool) -> dict[str, str] | None:
    if not requested:
        if scope is not None:
            raise ValueError("approval_scope must be null when not granting approval")
        return None
    if scope is None or scope.request_quote.strip() not in reply:
        raise ValueError("Approval needs an exact request_quote from the latest reply. Ask for a plan if missing.")
    return {key: _canonical(key, value) for key, value in scope.arguments.model_dump().items()}


def matches_grant(grant: Mapping, call: ToolCallRecord) -> bool:
    """Compare arguments with the scope recorded before the call. Legacy approvals have no argument map."""
    for key, expected in grant.get("approved_arguments", {}).items():
        actual = call.arguments.get(key)
        if call.name == "update_scheduled_transaction" and key == "date" and actual is None:
            continue
        try:
            if actual is None or _canonical(key, actual) != expected:
                return False
        except ValueError:
            return False
    return True
