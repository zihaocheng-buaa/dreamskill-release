"""Evaluation dataset loading and strict cross-part validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

from pydantic import TypeAdapter, ValidationError

from ._dataset_models import (
    PUBLIC_DIR,
    RUBRICS_DIR,
    TOOL_ENVS_DIR,
    USER_CARDS_DIR,
    DatasetFileLevel,
    PrivateRubricFile,
    PrivateUserCard,
    PrivateUserCardsFile,
    PublicSession,
    PublicTrajectory,
    RubricItem,
    SessionRubric,
    UserTaskBundle,
    WithdrawnFact,
    _require,
    _validate_l2_terminal_rubrics,
    _validate_public_and_user_cards,
    check_file_level,
    loads_strict,
    read_json,
    validate_rubrics_for_sessions,
)
from .tools import ToolEnvSpec, create_tool_backend
from .tools.base import PrivateToolEnvsFile
from .types import EvalConfigError, EvalLevel, Phase, TerminalSelection, validate_level

__all__ = [
    "PUBLIC_DIR",
    "RUBRICS_DIR",
    "TOOL_ENVS_DIR",
    "USER_CARDS_DIR",
    "DatasetFileLevel",
    "PrivateRubricFile",
    "PrivateUserCard",
    "PrivateUserCardsFile",
    "PublicSession",
    "PublicTrajectory",
    "RubricItem",
    "SessionRubric",
    "UserTaskBundle",
    "WithdrawnFact",
    "_validate_l2_terminal_rubrics",
    "_validate_public_and_user_cards",
    "check_file_level",
    "load_rubrics_for_users",
    "load_selected_dataset",
    "loads_strict",
    "read_json",
    "selection_sha256",
    "validate_rubrics_for_sessions",
]


def _validate_structure_envelope(dataset_dir: Path, *, level: EvalLevel) -> None:
    if not dataset_dir.is_dir():
        raise EvalConfigError(f"dataset directory does not exist: {dataset_dir}")
    root_entries = {entry.name: entry for entry in dataset_dir.iterdir()}
    unexpected_root = set(root_entries) - {"public", "private"}
    if unexpected_root:
        raise EvalConfigError(
            f"unexpected root entries in dataset directory {dataset_dir}: {sorted(unexpected_root)}"
        )
    if "public" not in root_entries or not root_entries["public"].is_dir():
        raise EvalConfigError(f"dataset directory missing public/: {dataset_dir}")
    if "private" not in root_entries or not root_entries["private"].is_dir():
        raise EvalConfigError(f"dataset directory missing private/: {dataset_dir}")
    private_entries = {entry.name: entry for entry in root_entries["private"].iterdir()}
    allowed_private = {"user_cards", "rubrics"}
    if level == 3:
        allowed_private.add("tool_envs")
        if "tool_envs" in private_entries and not private_entries["tool_envs"].is_dir():
            raise EvalConfigError(f"private/tool_envs must be a directory in {dataset_dir}")
    unexpected_private = set(private_entries) - allowed_private
    if unexpected_private:
        raise EvalConfigError(
            f"unexpected entries inside private/ of {dataset_dir}: {sorted(unexpected_private)}"
        )


def _list_json_files(directory: Path, label: str) -> dict[str, Path]:
    if not directory.is_dir():
        raise EvalConfigError(f"missing required dataset directory: {label} ({directory})")
    files: dict[str, Path] = {}
    for entry in sorted(directory.iterdir()):
        if not (entry.is_file() and entry.suffix == ".json"):
            raise EvalConfigError(f"unexpected entry in {label}: {entry.name}")
        files[entry.stem] = entry
    if not files:
        raise EvalConfigError(f"dataset directory {label} contains no JSON files")
    return files


def _load_tool_envs(
    path: Path,
    public: PublicTrajectory,
    *,
    level: EvalLevel,
    verify_tool_backends: bool = True,
) -> dict[str, ToolEnvSpec]:
    sessions = {session.session_id: session for session in public.all_sessions()}
    required = {sid for sid, session in sessions.items() if session.tools}
    if level != 3:
        _require(not required, f"session tools require level 3 (sessions={sorted(required)})")
        return {}
    if not required and not path.exists():
        return {}
    if not path.is_file():
        raise EvalConfigError(f"missing private/tool_envs/{path.name} for sessions {sorted(required)}")

    tool_file = PrivateToolEnvsFile.model_validate(read_json(path))
    _require(tool_file.user_id == public.user_id, f"{path} user_id differs from {public.user_id!r}")
    tool_envs = {entry.session_id: entry.env_spec for entry in tool_file.tool_envs}
    missing = required - tool_envs.keys()
    unknown = tool_envs.keys() - sessions.keys()
    _require(
        not missing and not unknown,
        f"{path} tool_envs session_ids (missing={sorted(missing)}, unknown={sorted(unknown)})",
    )
    if verify_tool_backends:
        for sid, spec in tool_envs.items():
            try:
                create_tool_backend(spec, allowed_tool_names=[tool.name for tool in sessions[sid].tools])
            except EvalConfigError as exc:
                raise EvalConfigError(f"invalid tool environment for session {sid!r} in {path}: {exc}") from exc
    return tool_envs


def selection_sha256(
    level: EvalLevel,
    user_id: str,
    session_order: list[tuple[Phase, str]],
    rubrics: dict[str, SessionRubric],
) -> str:
    """Bind a selected plan to the complete original rubric version, independent of file layout."""
    criteria = {sid: rubric.model_dump(mode="json") for sid, rubric in rubrics.items()}
    payload = json.dumps([level, user_id, session_order, criteria], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def load_selected_dataset(
    dataset_dir: Path,
    *,
    level: EvalLevel = 1,
    user_ids: Sequence[str] | None = None,
    terminal_session_ids: TerminalSelection | None = None,
    verify_tool_backends: bool = True,
) -> list[UserTaskBundle]:
    """Validate full user bundles, then retain all learning and requested terminals in public order."""
    validate_level(level)
    resolved_dir = Path(dataset_dir).resolve()
    _validate_structure_envelope(resolved_dir, level=level)

    public_dir = resolved_dir / PUBLIC_DIR
    cards_dir = resolved_dir / USER_CARDS_DIR
    rubrics_dir = resolved_dir / RUBRICS_DIR

    if user_ids is None:
        public_files = _list_json_files(public_dir, "public/")
        card_files = _list_json_files(cards_dir, "private/user_cards/")
        rubric_files = _list_json_files(rubrics_dir, "private/rubrics/")
        if not (set(public_files) == set(card_files) == set(rubric_files)):
            raise EvalConfigError(
                "user files in public/, private/user_cards/, and private/rubrics/ must match 1-to-1"
            )
        selected_ids = sorted(public_files)
    else:
        if not user_ids:
            raise EvalConfigError("user_ids must not be empty")
        if len(user_ids) != len(set(user_ids)):
            raise EvalConfigError("user_ids must not contain duplicates")
        selected_ids = list(user_ids)

    if terminal_session_ids is not None:
        try:
            terminal_session_ids = TypeAdapter(TerminalSelection).validate_python(terminal_session_ids, strict=True)
        except ValidationError as exc:
            raise EvalConfigError(f"invalid terminal_session_ids: {exc}") from exc
        missing = set(selected_ids) - terminal_session_ids.keys()
        extra = terminal_session_ids.keys() - set(selected_ids)
        if missing or extra:
            raise EvalConfigError(
                f"terminal_session_ids must match selected users (missing={sorted(missing)}, extra={sorted(extra)})"
            )

    bundles: list[UserTaskBundle] = []
    seen_session_ids: set[str] = set()
    for uid in selected_ids:
        pub_path = public_dir / f"{uid}.json"
        card_path = cards_dir / f"{uid}.json"
        rubric_path = rubrics_dir / f"{uid}.json"
        for label, path in (
            ("public", pub_path),
            ("private/user_cards", card_path),
            ("private/rubrics", rubric_path),
        ):
            if not path.is_file():
                raise EvalConfigError(f"selected user {uid!r} missing {label}/{uid}.json in {resolved_dir}")

        try:
            public = PublicTrajectory.model_validate(read_json(pub_path))
            check_file_level(pub_path, public.level, level)
            if public.user_id != uid:
                raise EvalConfigError(f"public/{uid}.json user_id {public.user_id!r} differs from {uid!r}")
            cards_file = PrivateUserCardsFile.model_validate(read_json(card_path))
            check_file_level(card_path, cards_file.level, level)
            if cards_file.user_id != uid:
                raise EvalConfigError(
                    f"private/user_cards/{uid}.json user_id {cards_file.user_id!r} differs from {uid!r}"
                )
            rubric_file = PrivateRubricFile.model_validate(read_json(rubric_path))
            check_file_level(rubric_path, rubric_file.level, level)
            if rubric_file.user_id != uid:
                raise EvalConfigError(
                    f"private/rubrics/{uid}.json user_id {rubric_file.user_id!r} differs from {uid!r}"
                )
            bundle = UserTaskBundle.model_validate(
                {
                    "user_id": uid,
                    "public": public,
                    "level": public.level or cards_file.level or rubric_file.level,
                    "user_cards": {c.session_id: c for c in cards_file.user_cards},
                    "rubrics": {a.session_id: a for a in rubric_file.rubrics},
                    "tool_envs": _load_tool_envs(
                        resolved_dir / TOOL_ENVS_DIR / f"{uid}.json",
                        public,
                        level=level,
                        verify_tool_backends=verify_tool_backends,
                    ),
                },
                context={"level": level},
            )
        except ValueError as exc:
            raise EvalConfigError(f"dataset validation failed for user {uid!r}: {exc}") from exc

        for session in public.all_sessions():
            if session.session_id in seen_session_ids:
                raise EvalConfigError(f"duplicate global session_id {session.session_id!r}")
            seen_session_ids.add(session.session_id)
        if terminal_session_ids is not None:
            requested = set(terminal_session_ids[uid])
            unknown = requested - {s.session_id for s in public.terminal_sessions}
            if unknown:
                raise EvalConfigError(f"unknown terminal session_ids for user {uid!r}: {sorted(unknown)}")
            bundle.public.terminal_sessions = [s for s in public.terminal_sessions if s.session_id in requested]
            order = [(s.phase, s.session_id) for s in bundle.public.all_sessions()]
            bundle.selection_sha256 = selection_sha256(level, uid, order, bundle.rubrics)
            bundle.user_cards = {sid: bundle.user_cards[sid] for _, sid in order}
            bundle.rubrics = {sid: bundle.rubrics[sid] for _, sid in order}
            bundle.tool_envs = {sid: bundle.tool_envs[sid] for _, sid in order if sid in bundle.tool_envs}
        bundles.append(bundle)

    return bundles


def load_rubrics_for_users(
    dataset_dir: Path,
    *,
    level: EvalLevel = 1,
    user_ids: Sequence[str],
) -> dict[str, dict[str, SessionRubric]]:
    """Load ONLY private/rubrics/ for selected users; does not require public/ or private/user_cards/."""
    validate_level(level)
    resolved_dir = Path(dataset_dir).resolve()
    if not resolved_dir.is_dir():
        raise EvalConfigError(f"dataset directory does not exist: {resolved_dir}")
    rubrics_dir = resolved_dir / RUBRICS_DIR
    if not rubrics_dir.is_dir():
        raise EvalConfigError(f"missing private/rubrics/ in {resolved_dir}")

    result: dict[str, dict[str, SessionRubric]] = {}
    for uid in user_ids:
        rubric_path = rubrics_dir / f"{uid}.json"
        if not rubric_path.is_file():
            raise EvalConfigError(f"missing private/rubrics/{uid}.json in {resolved_dir}")
        try:
            rubric_file = PrivateRubricFile.model_validate(read_json(rubric_path))
            check_file_level(rubric_path, rubric_file.level, level)
        except ValidationError as exc:
            raise EvalConfigError(f"invalid rubric file for user {uid!r}: {exc}") from exc
        if rubric_file.user_id != uid:
            raise EvalConfigError(
                f"private/rubrics/{uid}.json user_id {rubric_file.user_id!r} differs from {uid!r}"
            )
        result[uid] = {item.session_id: item for item in rubric_file.rubrics}
    return result
