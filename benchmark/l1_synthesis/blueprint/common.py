import asyncio
import re
from uuid import uuid4

import httpx
from openai import APIError, APIStatusError

from benchmark.data import loads_llm_object, require, write_json

from ..client import RETRY_DELAYS, RETRYABLE_HTTP_STATUS, validation_attempt
from .contracts import QualityFailure, UnverifiedAudit, WorkflowReviewExhausted, fields, is_text


class InsufficientSource(ValueError):
    pass


def is_persona_id(pid):
    if type(pid) is int:
        return pid >= 0
    return (isinstance(pid, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", pid) is not None
            and re.fullmatch(r"p?[0-9]+", pid) is None)


def user_id_for(pid: int | str) -> str:
    require(is_persona_id(pid), f"invalid persona ID: {pid!r}")
    return f"p{pid}" if type(pid) is int else pid


def normalized(value):
    return " ".join(value.casefold().split())


def quote_normalized(value: str) -> str:
    punctuation = str.maketrans("‘’“”–—", "''\"\"--")
    return " ".join(value.translate(punctuation).split())


def strings(value, label, *, minimum=1):
    require(isinstance(value, list) and len(value) >= minimum and all(map(is_text, value)),
            f"{label}: expected at least {minimum} non-empty strings")
    return value


def refs(value, allowed, label, *, minimum=0):
    values = strings(value, label, minimum=minimum)
    require(len(set(values)) == len(values) and (allowed is None or set(values) <= allowed),
            f"{label}: invalid or duplicate references")
    return values


def reasons(value, allowed, label):
    require(isinstance(value, dict) and value.keys() <= allowed and all(map(is_text, value.values())),
            f"{label}: expected references with non-empty reasons")
    return value


def profile_bullets(value, label, *, prefix=""):
    full_label = f"{prefix} {label}".strip() if prefix else label
    if isinstance(value, dict):
        for key, entry in value.items():
            if key.casefold().startswith(("health", "therapy", "psychological_triggers", "financial", "sensitive_information")):
                continue
            child = key.replace("_", " ")
            next_label = f"{full_label} {child}" if prefix else child.capitalize()
            yield from profile_bullets(entry, next_label)
    elif isinstance(value, list):
        for entry in value:
            if isinstance(entry, dict):
                yield from profile_bullets(entry, "", prefix=full_label)
            else:
                yield from profile_bullets(entry, full_label)
    elif value is not None and str(value).strip():
        yield f"- {full_label}: {' '.join(str(value).split())}"


def profile_section(profile, title):
    keys = ("career", "summary", "education", "family_and_location", "personality_and_interests")
    lines = [line for key in keys for line in
             profile_bullets(profile.get(key), key.replace("_", " ").capitalize())]
    raw_name = (profile.get("identity") or {}).get("name")
    if is_text(raw_name):
        lines.insert(0, f"- Name: {' '.join(str(raw_name).split())}")
    if not lines:
        lines.append("- Role: Infer the user's recurring role, habits, and speaking style from the past conversations.")
    return "\n".join([f"## {title}", *dict.fromkeys(lines)])


async def retry_incomplete(call, *, max_validation_retries=3, validate=None, label="response"):
    require(type(max_validation_retries) is int and max_validation_retries >= 0,
            "max_validation_retries must be a non-negative integer")
    for attempt in range(max_validation_retries + 1):
        token = validation_attempt.set(attempt)
        try:
            response = await call()
        except (APIError, httpx.HTTPError, TimeoutError, ValueError) as exc:
            if isinstance(exc, APIStatusError) and exc.status_code not in RETRYABLE_HTTP_STATUS:
                raise
            if isinstance(exc, ValueError) and not str(exc).startswith(("incomplete response:", "empty plain-text")):
                raise
            if attempt == max_validation_retries:
                raise UnverifiedAudit(f"{label}: {exc}") from exc
            if RETRY_DELAYS:
                await asyncio.sleep(RETRY_DELAYS[min(attempt, len(RETRY_DELAYS) - 1)])
            continue
        finally:
            validation_attempt.reset(token)
        if validate is None:
            return response
        try:
            return validate(response)
        except ValueError as exc:
            if attempt == max_validation_retries:
                raise UnverifiedAudit(f"{label}: {exc}") from exc


def _check_complete_object(response):
    error = "incomplete JSON object"
    require(isinstance(response, str), error)
    text = response.strip()
    if text.startswith("```"):
        require(text.endswith("```") and "\n" in text, error)
        text = text.partition("\n")[2][:-3]
    start = text.find("{")
    require(start >= 0, error)
    stack = []
    in_string = escaped = False
    for char in text[start:]:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "{[":
            stack.append("}" if char == "{" else "]")
        elif char in "}]":
            require(stack and stack.pop() == char, error)
    require(not in_string and not stack, error)


async def checked_messages(client, label, messages, validate, max_validation_retries, *, grading=False):
    json_mode = True
    original = messages[1]["content"]
    number = 1
    last_invalid = None

    def request():
        suffix = f"a{number}" if grading else str(number)
        return client.ask_messages(f"{label}-{suffix}", messages, json_mode=json_mode, cache=False)

    def check(response):
        nonlocal json_mode, number, last_invalid
        parsed = False
        try:
            _check_complete_object(response)
            value = loads_llm_object(response)
            require(value, "empty JSON object")
            parsed = True
            return validate(value)
        except ValueError as exc:
            if (output := getattr(client, "output", None)) is not None:
                write_json(output / "validation_errors" / f"{uuid4().hex}.json",
                           dict(label=label, attempt=number, error=str(exc), response=response))
            number += 1
            feedback = str(exc)
            if parsed:
                last_invalid = response, feedback
            else:
                json_mode = False
                if last_invalid:
                    response, reason = last_invalid
                    feedback = f"{reason}\nLatest attempt: {exc}. Return complete valid JSON."
            if grading:
                messages[2:] = [
                    {"role": "assistant", "content": response or ""},
                    {"role": "user", "content": f"Validation error: {feedback}\nFix the JSON object and return all fields."},
                ] if last_invalid else []
            elif not parsed and last_invalid is None:
                messages[1]["content"] = (
                    f"{original}\n\n## Validation Feedback\n{feedback}\n"
                    "Return a fresh, complete valid JSON object. Escape quotes and line breaks in strings."
                )
            else:
                messages[1]["content"] = (
                    f"{original}\n\n## Previous Candidate\n{response}\n\n## Validation Feedback\n{feedback}\n"
                    "Correct the reported problem in the previous candidate while retaining valid content. "
                    "Return the complete corrected object."
                )
            raise

    return await retry_incomplete(request, max_validation_retries=max_validation_retries, validate=check, label=label)


async def ask_checked(client, label, prompt, markdown, validate, max_validation_retries):
    messages = [
        {"role": "system", "content": prompt + "\nReturn exactly one JSON object."},
        {"role": "user", "content": markdown},
    ]
    return await checked_messages(client, label, messages, validate, max_validation_retries)


async def gather_limited(items, run, concurrency, *, prefer_technical: bool = True):
    require(type(concurrency) is int and concurrency > 0, "session_concurrency must be a positive integer")
    limit = asyncio.Semaphore(concurrency)

    async def limited(item):
        async with limit:
            return await run(item)

    results = await asyncio.gather(*(limited(item) for item in items), return_exceptions=True)
    if prefer_technical:
        for result in results:
            if isinstance(result, BaseException) and not isinstance(result, (QualityFailure, InsufficientSource)):
                raise result
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results


async def gather_approved_workflows(workflows, run, concurrency):
    missing = []

    async def run_one(workflow):
        try:
            return await run(workflow)
        except WorkflowReviewExhausted:
            return None
        except InsufficientSource as exc:
            missing.append(str(exc))
            return None

    results = await gather_limited(workflows, run_one, concurrency)
    approved = [row for row in results if row is not None]
    if not approved:
        if missing and len(missing) == len(results):
            raise InsufficientSource("; ".join(sorted(missing)))
        raise QualityFailure("No workflow passed review")
    return approved
