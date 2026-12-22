"""Single-version run archiving (input.json, run.json, calls/<call_id>.json) and offline read_run."""

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import types
import typing
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from pydantic.fields import FieldInfo

from dreamskill.config import JOINT_HISTORY_MODES, DataError, RoleConfig
from dreamskill.contracts.library import StorageID
from dreamskill.contracts.runs import CallRecord, LearnRun, UseRun
from dreamskill.json_input import read_json

_SENSITIVE_HEADER_KEYS = frozenset({
    "authorization", "proxy-authorization", "x-api-key", "api-key", "x_api_key", "api_key",
})
_STORAGE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"
_DIGEST_PATTERN = r"^[0-9a-f]{64}$"
_MODEL_LINK_ID_FIELDS = frozenset({
    "group_id", "task_id", "positive_task_id", "restraint_task_id", "criterion_id",
})
_INPUT_LINK_ID_FIELDS = frozenset({
    "batch_id", "session_id", "message_id", "feedback_id",
    "conversation_id", "record_id", "source_name", "source_version",
})
_TIMESTAMP_FIELDS = frozenset({"started_at", "finished_at"})
_ALIAS_PREFIXES = ("redacted-id", "safe-id", "alias-id", "id")
_STORAGE_ID_ADAPTER = TypeAdapter(StorageID, config=ConfigDict(hide_input_in_errors=True))


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _secret_tokens(secrets: Sequence[str]) -> tuple[str, ...]:
    tokens: list[str] = []
    for secret in secrets:
        if not secret or not secret.strip():
            continue
        for candidate in (secret, secret.strip()):
            tokens.append(candidate)
            escaped = json.dumps(candidate, ensure_ascii=False)[1:-1]
            if escaped != candidate:
                tokens.append(escaped)
    return tuple(dict.fromkeys(tokens))


def _is_credential_like(token: str) -> bool:
    """True unless token is a short plain lowercase word (e.g. 'test', 'content') used as a local dummy key."""
    return len(token) >= 8 or not (token.isascii() and token.isalpha() and token.islower())


def _has_genuine_secret(value: str, tokens: Sequence[str]) -> bool:
    return any(value == tok or (_is_credential_like(tok) and tok in value) for tok in tokens)


def _redact_text(text: str, secrets: Sequence[str]) -> str:
    """Redact all occurrences of secrets in one pass, merging overlapping spans."""
    spans: list[tuple[int, int]] = []
    for secret in _secret_tokens(secrets):
        start = 0
        step = len(secret)
        while True:
            pos = text.find(secret, start)
            if pos == -1:
                break
            spans.append((pos, pos + step))
            start = pos + 1
    if not spans:
        return text
    spans.sort()
    merged: list[tuple[int, int]] = [spans[0]]
    for s, e in spans[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            if e > prev_e:
                merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))
    parts: list[str] = []
    cursor = 0
    for s, e in merged:
        parts.append(text[cursor:s])
        parts.append("[REDACTED]")
        cursor = e
    parts.append(text[cursor:])
    return "".join(parts)


def redact(value: Any, secrets: tuple[str, ...]) -> Any:
    """Redact secret values and sensitive header values while preserving mapping keys."""
    if isinstance(value, str):
        return _redact_text(value, secrets)
    if isinstance(value, Mapping):
        return {
            k: "[REDACTED]" if isinstance(k, str) and k.strip().lower() in _SENSITIVE_HEADER_KEYS else redact(v, secrets)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(v, secrets) for v in value]
    return value


def _sanitize_base_url(value: str, tokens: tuple[str, ...]) -> str:
    if not tokens:
        return value
    parsed = urlsplit(value)
    hostname = parsed.hostname or ""
    raw_host = parsed.netloc.rsplit(":", 1)[0] if ":" in parsed.netloc and not parsed.netloc.endswith("]") else parsed.netloc
    if _has_genuine_secret(hostname, tokens) or _has_genuine_secret(raw_host, tokens):
        raise DataError("cannot archive base_url whose hostname conflicts with a configured credential")
    path_tokens = []
    for token in tokens:
        encoded = quote(token, safe="")
        if _is_credential_like(token) or encoded in parsed.path.split("/"):
            path_tokens.extend((token, encoded))
    redacted_path = _redact_text(parsed.path, tuple(dict.fromkeys(path_tokens)))
    if redacted_path != parsed.path:
        if redacted_path and not redacted_path.startswith("/"):
            redacted_path = "/" + redacted_path
        return urlunsplit((parsed.scheme, parsed.netloc, redacted_path, "", "")).rstrip("/")
    return value


def _is_literal_annotation(ann: Any) -> bool:
    origin = typing.get_origin(ann)
    if origin is typing.Literal:
        return True
    if origin is typing.Annotated:
        return _is_literal_annotation(typing.get_args(ann)[0])
    if origin in (typing.Union, types.UnionType):
        non_none = [arg for arg in typing.get_args(ann) if arg is not type(None)]
        return bool(non_none) and all(_is_literal_annotation(arg) for arg in non_none)
    return False


def _metadata_has_pattern(metadata: Sequence[Any], pattern: str) -> bool:
    for item in metadata:
        if getattr(item, "pattern", None) == pattern:
            return True
        nested = getattr(item, "metadata", None)
        if isinstance(nested, Sequence) and not isinstance(nested, (str, bytes)) and _metadata_has_pattern(nested, pattern):
            return True
    return False


def _is_storage_id_field(field_name: str, info: FieldInfo) -> bool:
    if field_name == "target_skill_id":
        return True
    for pattern in (_STORAGE_ID_PATTERN, _DIGEST_PATTERN):
        if _metadata_has_pattern(info.metadata, pattern):
            return True
        stack = [info.annotation]
        while stack:
            current = stack.pop()
            origin = typing.get_origin(current)
            if origin is typing.Annotated:
                args = typing.get_args(current)
                if _metadata_has_pattern(args[1:], pattern):
                    return True
                stack.append(args[0])
            elif origin in (typing.Union, types.UnionType, list):
                stack.extend(typing.get_args(current))
    return False


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".record-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _dump_json(payload: Any, *, path: Path, label: str) -> str:
    try:
        return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise DataError(f"{label} {path}: {exc}") from exc


def write_json(path: Path, value: Any, *, secrets: tuple[str, ...] = ()) -> None:
    _write_text_atomic(path, _dump_json(redact(value, secrets), path=path, label="json record"))


def _storage_id(value: str) -> str:
    try:
        return _STORAGE_ID_ADAPTER.validate_python(value)
    except ValidationError as exc:
        raise DataError(f"invalid storage identifier: {exc}") from exc


def _parse_versioned_object(text: str, *, source: Path, label: str) -> dict[str, Any]:
    try:
        data = read_json(text)
    except ValueError as exc:
        raise DataError(f"{label} {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise DataError(f"{label} {source}: expected JSON object")
    schema_version = data.get("schema_version")
    if type(schema_version) is not int or schema_version != 1:
        raise DataError(f"{label} {source}: unsupported schema_version {schema_version!r} (expected 1)")
    return data


def _check_canonical_keys(raw: Any, model: Any, *, exclude: frozenset[str] = frozenset(), path: str = "") -> None:
    """Verify every serialized model object contains all canonical fields emitted by the writer."""
    if isinstance(model, BaseModel):
        if not isinstance(raw, dict):
            raise ValueError(f"{path or type(model).__name__} must be a JSON object")
        expected = [
            name for name, field in type(model).model_fields.items()
            if name not in exclude and not (field.exclude_if and field.exclude_if(getattr(model, name)))
        ]
        missing = [name for name in expected if name not in raw]
        if missing:
            raise ValueError(f"{path or type(model).__name__} missing required fields: {', '.join(missing)}")
        for name in expected:
            _check_canonical_keys(raw[name], getattr(model, name), path=f"{path}.{name}" if path else name)
    elif isinstance(model, list):
        if not isinstance(raw, list):
            raise ValueError(f"{path} must be a JSON array")
        for idx, (raw_item, model_item) in enumerate(zip(raw, model)):
            _check_canonical_keys(raw_item, model_item, path=f"{path}[{idx}]")
    elif isinstance(model, dict):
        if not isinstance(raw, dict):
            raise ValueError(f"{path} must be a JSON object")
        for key, model_val in model.items():
            if key not in raw:
                raise ValueError(f"{path} missing key {key!r}")
            _check_canonical_keys(raw[key], model_val, path=f"{path}[{key!r}]")


def _validate_run_text(text: str, *, run_dir: Path, source: Path) -> LearnRun | UseRun:
    data = _parse_versioned_object(text, source=source, label="run record")
    kind = data.get("kind")
    config = data.get("effective_config")
    if isinstance(config, dict) and isinstance(config.get("verification"), dict):
        config["verification"].setdefault("enabled", True)
    if kind == "learn":
        model: type[LearnRun | UseRun] = LearnRun
        decisions = data.get("decisions")
        if isinstance(config, dict) and config.get("decision_mode") not in JOINT_HISTORY_MODES:
            workflow = config.get("decision_mode") == "workflow"
            if isinstance(decisions, list):
                for decision in decisions:
                    if isinstance(decision, dict) and "skill_topic" not in decision:
                        decision.setdefault("episode_refs", [])
                        if not workflow:
                            decision.setdefault("workflows", [])
        if isinstance(config, dict) and config.get("decision_mode") in (None, "joint", "split"):
            data.setdefault("episodes_changed", False)
            recognized = data.get("recognized_requirements")
            if isinstance(recognized, list):
                for requirement in recognized:
                    if isinstance(requirement, dict):
                        requirement.setdefault("context_refs", [])
        if isinstance(decisions, list) and decisions and isinstance(decisions[0], dict) and "skill_topic" in decisions[0]:
            for item in data.get("items") or ():
                if isinstance(item, dict):
                    item.setdefault("history_added", False)
                    item.setdefault("deactivated", False)
    elif kind == "use":
        model = UseRun
        data.setdefault("candidate_skills", None)
        data.setdefault("tool_activity", None)
    else:
        raise DataError(f"run record {source}: unsupported run kind {kind!r}")
    if "run_dir" in data and not isinstance(data["run_dir"], str):
        raise DataError(f"run record {source}: run_dir must be a string when present")
    try:
        parsed = model.model_validate({**data, "run_dir": run_dir}, strict=True)
        _check_canonical_keys(data, parsed, exclude=frozenset({"run_dir"}))
        return parsed
    except (ValueError, ValidationError) as exc:
        raise DataError(f"run record {source}: {exc}") from exc


def _validate_call_text(text: str, *, source: Path) -> CallRecord:
    data = _parse_versioned_object(text, source=source, label="call record")
    try:
        parsed = CallRecord.model_validate(data, strict=True)
        _check_canonical_keys(data, parsed)
        return parsed
    except (ValueError, ValidationError) as exc:
        raise DataError(f"call record {source}: {exc}") from exc


class RunArchive:
    """Exclusive writer handle for one run's input.json, run.json, and calls/<call_id>.json."""

    def __init__(self, run_id: str, run_dir: Path, secrets: tuple[str, ...] = ()):
        self.run_id = run_id
        self.run_dir = run_dir
        self.secrets = _secret_tokens(secrets)
        self._aliases: dict[str, str] = {}
        self._preserved_ids: set[str] = set()

    def register_secrets(self, secrets: Sequence[str]) -> None:
        """Merge additional resolved role credentials into archive redaction protection."""
        merged = _secret_tokens((*self.secrets, *secrets))
        if _has_genuine_secret(self.run_id, merged):
            raise DataError("cannot protect credential that conflicts with archive run_id")
        self.secrets = merged

    @classmethod
    def create(cls, runs_dir: str | Path, *, run_id: str, secrets: Sequence[str] = ()) -> "RunArchive":
        validated_id = _storage_id(run_id)
        clean_secrets = _secret_tokens(secrets)
        if _has_genuine_secret(validated_id, clean_secrets):
            raise DataError("cannot create run archive: run_id conflicts with a configured credential")
        root = (Path(runs_dir) / validated_id).resolve()
        try:
            root.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            raise DataError(f"could not create run archive {root}: {exc}") from exc
        return cls(validated_id, root, clean_secrets)

    def _alias(self, value: str) -> str:
        if value in self._aliases:
            return self._aliases[value]
        prefix = next((p for p in _ALIAS_PREFIXES if not any(t in p for t in self.secrets)), "x")
        idx = len(self._aliases) + 1
        while idx <= 10_000:
            candidate = f"{prefix}-{idx}"
            if (
                candidate not in self._preserved_ids
                and candidate not in self._aliases.values()
                and not any(t in candidate for t in self.secrets)
            ):
                self._aliases[value] = candidate
                return candidate
            idx += 1
        raise DataError("cannot construct safe non-secret identifier alias")

    def _sanitize_storage_id(self, value: str, *, field_name: str) -> str:
        if _has_genuine_secret(value, self.secrets):
            raise DataError(f"cannot archive identifier field {field_name!r} without exposing a configured credential")
        self._preserved_ids.add(value)
        return value

    def _sanitize_model_id(self, value: str) -> str:
        if any(t in value for t in self.secrets):
            return self._alias(value)
        self._preserved_ids.add(value)
        return value

    def _sanitize_input_id(self, value: str) -> str:
        if _has_genuine_secret(value, self.secrets):
            return self._alias(value)
        self._preserved_ids.add(value)
        return value

    def _sanitize_field(self, field_name: str, info: FieldInfo, field_val: Any) -> Any:
        if field_val is None or _is_literal_annotation(info.annotation):
            return field_val
        if _is_storage_id_field(field_name, info) or field_name in _TIMESTAMP_FIELDS:
            if isinstance(field_val, str):
                return self._sanitize_storage_id(field_val, field_name=field_name)
            if isinstance(field_val, list):
                return [
                    self._sanitize_storage_id(item, field_name=field_name) if isinstance(item, str) else self._sanitize(item)
                    for item in field_val
                ]
        if field_name in _MODEL_LINK_ID_FIELDS and isinstance(field_val, str):
            return self._sanitize_model_id(field_val)
        if field_name in _INPUT_LINK_ID_FIELDS and isinstance(field_val, str):
            return self._sanitize_input_id(field_val)
        if field_name == "selections" and isinstance(field_val, Mapping):
            return {
                self._sanitize_model_id(k) if isinstance(k, str) else k: self._sanitize(v)
                for k, v in field_val.items()
            }
        return self._sanitize(field_val, dynamic_keys=field_name in {"parsed_output", "result"})

    def _sanitize(self, value: Any, *, dynamic_keys: bool = False, exclude: frozenset[str] = frozenset()) -> Any:
        if isinstance(value, RoleConfig):
            dumped = value.model_dump(mode="json")
            dumped["base_url"] = _sanitize_base_url(value.base_url, self.secrets)
            if _has_genuine_secret(value.api_key_env, self.secrets):
                raise DataError("cannot archive api_key_env without exposing a configured credential")
            if _has_genuine_secret(value.model, self.secrets):
                dumped["model"] = _redact_text(value.model, self.secrets)
            return dumped
        if isinstance(value, BaseModel):
            return {
                name: self._sanitize_field(name, info, getattr(value, name))
                for name, info in type(value).model_fields.items()
                if name not in exclude
            }
        if isinstance(value, Mapping):
            result = {}
            for k, v in value.items():
                if isinstance(k, str) and k.strip().lower() in _SENSITIVE_HEADER_KEYS:
                    result[k] = "[REDACTED]"
                elif isinstance(k, str) and k in _MODEL_LINK_ID_FIELDS and isinstance(v, str):
                    result[k] = self._sanitize_model_id(v)
                elif isinstance(k, str) and k in _INPUT_LINK_ID_FIELDS and isinstance(v, str):
                    result[k] = self._sanitize_input_id(v)
                elif isinstance(k, str) and k == "arguments" and isinstance(v, str):
                    try:
                        decoded = json.loads(v)
                        result[k] = json.dumps(self._sanitize(decoded, dynamic_keys=dynamic_keys), ensure_ascii=False)
                    except (ValueError, RecursionError):
                        result[k] = _redact_text(v, self.secrets)
                else:
                    key = self._sanitize_model_id(k) if dynamic_keys and isinstance(k, str) and k != "content" else k
                    result[key] = self._sanitize(v, dynamic_keys=dynamic_keys)
            return result
        if isinstance(value, (list, tuple)):
            return [self._sanitize(item, dynamic_keys=dynamic_keys) for item in value]
        if isinstance(value, Path):
            return _redact_text(str(value), self.secrets)
        if isinstance(value, str):
            return _redact_text(value, self.secrets)
        return value

    def _sanitize_snapshot(self, value: Any, *, exclude: frozenset[str] = frozenset()) -> Any:
        saved_aliases, saved_preserved = dict(self._aliases), set(self._preserved_ids)
        try:
            return self._sanitize(value, exclude=exclude)
        except Exception:
            self._aliases, self._preserved_ids = saved_aliases, saved_preserved
            raise

    def write_input(self, payload: BaseModel | Mapping[str, Any]) -> Path:
        path = self.run_dir / "input.json"
        text = _dump_json(self._sanitize_snapshot(payload), path=path, label="input record")
        _write_text_atomic(path, text)
        return path

    def write_run(self, record: LearnRun | UseRun) -> Path:
        if record.run_id != self.run_id:
            raise DataError(
                f"run record run_id {_redact_text(record.run_id, self.secrets)!r} differs from archive {self.run_id!r}"
            )
        path = self.run_dir / "run.json"
        data = self._sanitize_snapshot(record, exclude=frozenset({"run_dir"}))
        if isinstance(record, LearnRun) and record.effective_config.decision_mode not in JOINT_HISTORY_MODES:
            for decision in data["decisions"]:
                decision.pop("episode_refs", None)
        text = _dump_json(data, path=path, label="run record")
        verified = _validate_run_text(text, run_dir=self.run_dir, source=path)
        if verified.run_id != self.run_id:
            raise DataError(f"serialized run record run_id {verified.run_id!r} differs from archive {self.run_id!r}")
        _write_text_atomic(path, text)
        return path

    def write_call(self, record: CallRecord) -> Path:
        if record.run_id != self.run_id:
            raise DataError(
                f"call record run_id {_redact_text(record.run_id, self.secrets)!r} differs from archive {self.run_id!r}"
            )
        call_id = _storage_id(record.call_id)
        if _has_genuine_secret(call_id, self.secrets):
            raise DataError("cannot write call archive: call_id conflicts with a configured credential")
        path = self.run_dir / "calls" / f"{call_id}.json"
        text = _dump_json(self._sanitize_snapshot(record), path=path, label="call record")
        verified = _validate_call_text(text, source=path)
        if verified.run_id != self.run_id or verified.call_id != call_id:
            raise DataError(f"serialized call record identity differs from archive {self.run_id}/{call_id}")
        _write_text_atomic(path, text)
        return path


def read_run(run_dir: str | Path) -> LearnRun | UseRun:
    """Directly read and validate <run_dir>/run.json (schema_version=1) without touching calls/ or credentials."""
    root = Path(run_dir).resolve()
    main_path = root / "run.json"
    try:
        text = main_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise DataError(f"run record {main_path}: {exc}") from exc
    return _validate_run_text(text, run_dir=root, source=main_path)


def read_call(path: str | Path) -> CallRecord:
    """Read and validate one calls/<call_id>.json archive record."""
    resolved = Path(path).resolve()
    try:
        text = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise DataError(f"call record {resolved}: {exc}") from exc
    return _validate_call_text(text, source=resolved)


def read_repair_stats(run_dir: str | Path) -> dict[str, dict[str, int]]:
    """Count logical calls by stage and action, excluding network retries and normal tool turns."""
    run = read_run(run_dir)
    stats = {}
    for path in (run.run_dir / "calls").glob("*.json"):
        call = read_call(path)
        if call.run_id != run.run_id:
            raise DataError(f"call archive belongs to a different run: {path}")
        counts = stats.setdefault(f"{call.stage}.{call.action}", dict(
            first_pass=0, repaired=0, exhausted=0, other_failures=0, running=0,
        ))
        if call.status == "succeeded":
            key = "repaired" if any(a.status == "failed" for a in call.attempts) else "first_pass"
        elif call.status == "running":
            key = "running"
        elif call.error and call.error.kind in {"repair_exhausted", "invalid_output", "truncated"}:
            key = "exhausted"
        else:
            key = "other_failures"
        counts[key] += 1
    return stats
