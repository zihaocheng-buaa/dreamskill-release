"""Production 4-role model runtime seam (PydanticAI + OpenAI SDK kept internal).

Seam guarantees:
- ``ModelRuntime.text`` delivers visible assistant text with no output repair.
- ``ModelRuntime.structured`` delivers a schema-validated ``BaseModel`` instance with bounded repair.
  Its ``validate`` hook is validation-only (``Callable[[T], None]``): raise ``ValueError``
  (including ``DataError``) to request output repair, return ``None``, and never mutate or replace
  the parsed model output.
- Recoverable model/transport/repair failures raise ``ModelCallError``; required ``CallRecord``
  persistence failures raise the distinct fatal ``CallArchiveError`` (carrying known usage and
  prior failure diagnostics); external cancellation preserves ``asyncio.CancelledError`` semantics.
"""

from dreamskill.runtime.delivery import ModelRuntime
from dreamskill.runtime.types import CallArchiveError, CallSpec, ChatMessage, ModelCallError, normalize_messages

__all__ = [
    "CallArchiveError",
    "CallSpec",
    "ChatMessage",
    "ModelCallError",
    "ModelRuntime",
    "normalize_messages",
]
