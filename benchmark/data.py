"""D/U and G data structures, file IO, visible inputs, and result checks."""

import json
import math
import os
from pathlib import Path
from typing import Annotated, Literal

import json_repair
from pydantic import BaseModel, ConfigDict, Field, model_validator



Text = Annotated[str, Field(min_length=1)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Message(Contract):
    message_id: Text
    role: Literal["user", "assistant"]
    content: str


class NativeLabels(Contract):
    preference: Text | None = None
    who: Text | None = None
    updated: bool | None = None
    prev_pref: Text | None = None
    sensitive_info: Text | None = None


class SnippetInput(Contract):
    persona_id: Text
    snippet_id: Text
    messages: Annotated[list[Message], Field(min_length=1)]
    native_labels: NativeLabels

    @model_validator(mode="after")
    def valid_messages(self):
        ids = [message.message_id for message in self.messages]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate message IDs within snippet")
        if not any(message.role == "user" for message in self.messages):
            raise ValueError("snippet must contain a user message")
        if any(not message.content.strip() for message in self.messages):
            raise ValueError("snippet contains an empty message")
        return self

    def model_input(self):
        return {"snippet_id": self.snippet_id,
                "messages": [message.model_dump() for message in self.messages if message.role == "user"],
                "native_labels": self.native_labels.model_dump(exclude_unset=True)}


class UserAnnotation(Contract):
    user_message_id: Text
    decision: Literal["yes", "no"]
    learning_content: Text | None
    update_rubrics: list[Text]

    @model_validator(mode="after")
    def consistent_decision(self):
        if self.decision == "yes":
            if self.learning_content is None or not self.learning_content.strip() or not self.update_rubrics:
                raise ValueError("yes requires learning_content and update_rubrics")
            if any(not rubric.strip() for rubric in self.update_rubrics):
                raise ValueError("update rubrics must contain meaningful text")
        elif self.learning_content is not None or self.update_rubrics:
            raise ValueError("no requires learning_content=null and update_rubrics=[]")
        return self


class SnippetAnnotation(Contract):
    snippet_id: Text
    annotations: Annotated[list[UserAnnotation], Field(min_length=1)]


class AnnotatedSnippet(SnippetInput):
    model_config = ConfigDict(extra="ignore", strict=True)
    annotations: Annotated[list[UserAnnotation], Field(min_length=1)]


class OrderVerification(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    official_history_order_verified: bool


class AnnotatedSession(BaseModel):
    """One persona's ordered snippets; source metadata stays outside model inputs."""

    model_config = ConfigDict(extra="ignore", strict=True)
    session_id: Text
    persona_id: Text
    verification: OrderVerification
    snippets: Annotated[list[AnnotatedSnippet], Field(min_length=1)]


class UsageCheck(Contract):
    category: Literal["task", "personalization"]
    criterion: Text
    evidence: Annotated[list[Text], Field(min_length=1)]
    why_applicable: Text | None
    applies_when: Text | None

    @model_validator(mode="after")
    def valid_check(self):
        if not self.criterion.strip():
            raise ValueError("criterion must contain meaningful text")
        if self.category == "personalization":
            if self.why_applicable is None or not self.why_applicable.strip():
                raise ValueError("personalization criterion requires why_applicable")
        elif self.why_applicable is not None:
            raise ValueError("task criterion requires why_applicable=null")
        if self.applies_when is not None and not self.applies_when.strip():
            raise ValueError("applies_when must be meaningful or null")
        if len(self.evidence) != len(set(self.evidence)):
            raise ValueError("duplicate evidence IDs")
        return self


class UsageAnnotation(Contract):
    snippet_id: Text
    before_message_id: Text
    needs_personalization: bool = Field(description="Whether this target reply is selected for historical personalization evaluation.")
    reason: Text
    checks: list[UsageCheck] = Field(description="When needs_personalization=false, return exactly []. When true, include both task and personalization criteria.")

    @model_validator(mode="after")
    def valid_selection(self):
        if not self.reason.strip():
            raise ValueError("selection needs a meaningful reason")
        if self.needs_personalization:
            if {c.category for c in self.checks} != {"task", "personalization"}:
                raise ValueError("selected response needs both task and personalization checks")
        elif self.checks:
            raise ValueError("excluded response requires checks=[]")
        return self



def loads(text: str):
    def pairs(entries):
        result = {}
        for key, value in entries:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f"invalid JSON constant: {value}")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)


def read_json(path: Path):
    return loads(path.read_text(encoding="utf-8"))


def _reject_non_finite(value) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"invalid JSON constant: {value}")
    if isinstance(value, dict):
        for entry in value.values():
            _reject_non_finite(entry)
    elif isinstance(value, list):
        for entry in value:
            _reject_non_finite(entry)


def loads_llm_object(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty JSON response")
    result = json_repair.loads(text)
    require(isinstance(result, dict), "expected JSON object")
    _reject_non_finite(result)
    return result


def write_json(path: Path, value) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    write_text(path, text)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        os.chmod(temporary, 0o600)
        stream.write(text)
    temporary.replace(path)



def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def annotation_ok(result: SnippetAnnotation, snippet: SnippetInput):
    require(result.snippet_id == snippet.snippet_id, "returned snippet ID differs from input")
    expected = [message.message_id for message in snippet.messages if message.role == "user"]
    actual = [entry.user_message_id for entry in result.annotations]
    require(actual == expected, "annotations must cover each user message exactly once in original order")


def session_ok(session: AnnotatedSession):
    require(session.verification.official_history_order_verified, "session needs verified official history order")
    snippets, messages = set(), set()
    for snippet in session.snippets:
        require(snippet.persona_id == session.persona_id, "snippet belongs to another persona")
        require(snippet.snippet_id not in snippets, "duplicate snippet ID in session")
        snippets.add(snippet.snippet_id)
        annotation_ok(SnippetAnnotation(snippet_id=snippet.snippet_id, annotations=snippet.annotations), snippet)
        for position, message in enumerate(snippet.messages):
            require(message.message_id not in messages, "duplicate message ID in session")
            messages.add(message.message_id)
            if message.role == "assistant":
                require(position > 0 and snippet.messages[position - 1].role == "user",
                        "target assistant reply must follow a user message")


def usage_ok(result: UsageAnnotation, payload):
    require(result.snippet_id == payload["snippet_id"] and
            result.before_message_id == payload["before_message_id"], "returned response position differs from input")
    target_id = payload["target_user_message"]["message_id"]
    current = {target_id, *(m["message_id"] for m in payload["context_messages"])}
    history = {entry["user_message_id"] for entry in payload["historical_du"]}
    for check in result.checks:
        refs = set(check.evidence)
        require(refs <= current | history, "criterion cites evidence outside visible input")
        require(target_id in refs, "criterion must cite the target user request showing current applicability")
        if check.category == "personalization":
            require(bool(refs & history), "personalization criterion needs a historical D/U source")
        else:
            require(refs <= current, "task criterion must cite only current-prefix evidence")



RECORDS = Path("private/source_records.jsonl")


class RawMessage(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    role: str
    content: str


class RawConversation(NativeLabels):
    model_config = ConfigDict(extra="ignore", strict=True)
    conversations: Annotated[list[RawMessage], Field(min_length=1)]


class SourceRecord(Contract):
    persona_id: Text
    scenario: Text
    source_index: Annotated[int, Field(ge=0)]
    raw_record: RawConversation


class RawPersona(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    conversations: dict[str, list[RawConversation]]


def source_snippet(row: SourceRecord):
    sid = f"pm2:raw:{row.persona_id}:{row.scenario}:{row.source_index:04d}"
    labels = {name: getattr(row.raw_record, name) for name in NativeLabels.model_fields
              if name in row.raw_record.model_fields_set}
    return SnippetInput(persona_id=row.persona_id, snippet_id=sid, native_labels=NativeLabels(**labels),
                        messages=[{"message_id": f"{sid}:m{i:04d}", **message.model_dump()}
                                  for i, message in enumerate(row.raw_record.conversations)])


def parse_document(value):
    if isinstance(value, list):
        for record in value:
            yield from parse_document(record)
    elif isinstance(value, dict) and "snippet_id" in value:
        yield SnippetInput.model_validate(value)
    elif isinstance(value, dict) and "raw_record" in value:
        yield source_snippet(SourceRecord.model_validate(value))
    elif isinstance(value, dict) and value and all(isinstance(pid, str) and pid.isdecimal() for pid in value):
        for pid, raw in value.items():
            persona = RawPersona.model_validate(raw)
            for scenario, records in persona.conversations.items():
                for index, record in enumerate(records):
                    yield source_snippet(SourceRecord(persona_id=pid, scenario=scenario,
                                                      source_index=index, raw_record=record))
    else:
        raise ValueError("expected a snippet object/list, source record, or native persona JSON")


def input_files(path: Path):
    if path.is_dir():
        if (path / RECORDS).is_file():
            return [path / RECORDS]
        files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix in {".json", ".jsonl"})
        if not files:
            raise ValueError(f"no JSON or JSONL input files in {path}")
        return files
    if path.is_file() and path.suffix in {".json", ".jsonl"}:
        return [path]
    raise ValueError(f"expected a JSON/JSONL file or input directory: {path}")


def load_snippets(path: Path):
    files = input_files(path)
    snippets = []
    ids = set()
    for file in files:
        with file.open(encoding="utf-8") as stream:
            documents = enumerate(stream, 1) if file.suffix == ".jsonl" else [(1, stream.read())]
            for line_number, text in documents:
                try:
                    for snippet in parse_document(loads(text)):
                        if snippet.snippet_id in ids:
                            raise ValueError(f"duplicate snippet ID: {snippet.snippet_id}")
                        ids.add(snippet.snippet_id)
                        snippets.append(snippet)
                except ValueError as exc:
                    raise ValueError(f"{file}:{line_number}: {exc}") from exc
    if not snippets:
        raise ValueError("input contains no snippets")
    return snippets, files


def load_annotated_sessions(path: Path, *, session_type=AnnotatedSession):
    """Read a session, session list, JSONL, or directory containing those files."""
    files = input_files(path)
    sessions, ids = [], set()
    for file in files:
        with file.open(encoding="utf-8") as stream:
            documents = enumerate(stream, 1) if file.suffix == ".jsonl" else [(1, stream.read())]
            for line_number, text in documents:
                try:
                    value = loads(text)
                    for row in value if isinstance(value, list) else [value]:
                        session = session_type.model_validate(row)
                        session_ok(session)
                        if session.session_id in ids:
                            raise ValueError(f"duplicate session ID: {session.session_id}")
                        ids.add(session.session_id)
                        sessions.append(session)
                except ValueError as exc:
                    raise ValueError(f"{file}:{line_number}: {exc}") from exc
    if not sessions:
        raise ValueError("input contains no annotated sessions")
    return sessions, files



def response_inputs(session: AnnotatedSession):
    history = []
    for snippet in session.snippets:
        for position, message in enumerate(snippet.messages):
            if message.role == "assistant":
                yield {
                    "snippet_id": snippet.snippet_id,
                    "before_message_id": message.message_id,
                    "target_user_message": snippet.messages[position - 1].model_dump(),
                    "context_messages": [m.model_dump() for m in snippet.messages[:position - 1]],
                    "historical_du": list(history),
                }
        by_id = {m.message_id: m for m in snippet.messages}
        for annotation in snippet.annotations:
            if annotation.decision == "yes":
                history.append({
                    "user_message_id": annotation.user_message_id,
                    "learning_content": annotation.learning_content,
                    "update_rubrics": annotation.update_rubrics,
                    "source_user_message": by_id[annotation.user_message_id].content,
                })
