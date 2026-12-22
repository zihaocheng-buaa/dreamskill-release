"""Validate individual generations in the isolated SDK before resuming its operation."""

from contextlib import nullcontext
import json

from ..models import CompletionTruncated, InvalidOutput


async def checked_output(child, resources, role, messages, *, index=None, pipe_lock=None, **options):
    """Send one text at a time. The worker waits for a replacement only on rejection."""
    async def validate(text):
        payload = text if index is None else [index, text]
        async with pipe_lock or nullcontext():
            child.stdin.write(json.dumps(payload).encode() + b"\n")
            await child.stdin.drain()
            if text is None:
                return
            line = await child.stdout.readline()
        if not line:
            raise RuntimeError(f"{role} worker exited before validation")
        reply = json.loads(line)
        if "rejection" not in reply:
            raise RuntimeError(f"{role} worker failed during validation: {reply!r}")
        if reply["rejection"] is not None:
            raise InvalidOutput(reply["rejection"], retry_feedback=reply.get("feedback"))
        return text

    try:
        return await resources.model.parsed(role, messages, validate, **options)
    except (InvalidOutput, CompletionTruncated) as exc:
        resources.record("method_output_skipped", role=role, error=type(exc).__name__, reason=str(exc))
        await validate(None)
        return None
