"""Interactive dataset serialization and isolated public, simulator, and scoring inputs."""

import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal, Sequence, cast

from eval.dataset import (
    PUBLIC_DIR, RUBRICS_DIR, TOOL_ENVS_DIR, USER_CARDS_DIR,
    PrivateRubricFile, PrivateUserCard, PrivateUserCardsFile, PublicSession, PublicTrajectory,
    RubricItem, SessionRubric, UserTaskBundle as UserTrajectory, WithdrawnFact,
    check_file_level, load_selected_dataset, validate_rubrics_for_sessions,
)
from eval.tools.base import PrivateToolEnvsFile, SessionToolEnvEntry
from eval.types import (
    EvalConfigError, EvalLevel, NonEmptyText, SessionKind, TERMINAL_SESSION_KINDS, TerminalSessionKind, UserId,
)

from .data import read_json, require, write_json


BenchmarkLevel = Literal[1, 2]


def validate_benchmark_level(level: int) -> BenchmarkLevel:
    if type(level) is int and level == 3:
        raise EvalConfigError(
            "level=3 tool-sandbox datasets require EvalEnv or examples/method_runner.py; "
            "benchmark.interactive_evaluate supports levels 1 and 2"
        )
    if type(level) is not int or level not in (1, 2):
        raise EvalConfigError(f"invalid benchmark level {level!r}; supported: 1, 2")
    return cast(BenchmarkLevel, level)


def _list_user_json_files(directory: Path, label: str) -> dict[str, Path]:
    require(directory.is_dir(), f"missing required dataset directory: {label} ({directory})")
    entries = sorted(directory.iterdir())
    files: dict[str, Path] = {}
    for entry in entries:
        require(entry.is_file() and entry.suffix == ".json", f"unexpected entry in {label}: {entry.name}")
        files[entry.stem] = entry
    require(bool(files), f"dataset directory {label} contains no user JSON files")
    return files


def _validate_dataset_structure_envelope(dataset_dir: Path) -> None:
    """Validate root and private/ top-level entries without opening private/user_cards/ or private/rubrics/."""
    require(dataset_dir.is_dir(), f"expected interactive dataset directory: {dataset_dir}")
    root_entries = {entry.name: entry for entry in dataset_dir.iterdir()}
    unexpected_root = set(root_entries) - {"public", "private"}
    require(not unexpected_root, f"unexpected root entries in dataset directory (directory mixup): {sorted(unexpected_root)}")
    if "private" in root_entries:
        require(root_entries["private"].is_dir(), "dataset private entry must be a directory")
        private_entries = {entry.name: entry for entry in root_entries["private"].iterdir()}
        unexpected_private = set(private_entries) - {"user_cards", "rubrics", "tool_envs"}
        require(
            not unexpected_private,
            f"unexpected entries directly inside private/ (directory mixup): {sorted(unexpected_private)}",
        )


def load_public_trajectories(dataset_dir: Path) -> list[PublicTrajectory]:
    """Load ONLY public trajectory data under root/public (never inspects private/)."""
    require(dataset_dir.is_dir(), f"expected interactive dataset directory: {dataset_dir}")
    public_files = _list_user_json_files(dataset_dir / PUBLIC_DIR, "public/")
    trajectories: list[PublicTrajectory] = []
    seen_session_ids: set[str] = set()
    for user_id, path in sorted(public_files.items()):
        traj = PublicTrajectory.model_validate(read_json(path))
        require(traj.user_id == user_id, f"public/{path.name} user_id {traj.user_id!r} differs from filename")
        for session in traj.all_sessions():
            require(session.session_id not in seen_session_ids, f"duplicate global session_id {session.session_id!r}")
            seen_session_ids.add(session.session_id)
        trajectories.append(traj)
    return trajectories


def load_user_cards(dataset_dir: Path, user_id: str) -> dict[str, PrivateUserCard]:
    """Load ONLY one user's private user cards under root/private/user_cards (never inspects private/rubrics)."""
    require(dataset_dir.is_dir(), f"expected interactive dataset directory: {dataset_dir}")
    card_files = _list_user_json_files(dataset_dir / USER_CARDS_DIR, "private/user_cards/")
    require(user_id in card_files, f"unknown user_id {user_id!r} in private/user_cards/")
    parsed = PrivateUserCardsFile.model_validate(read_json(card_files[user_id]))
    require(parsed.user_id == user_id, f"user_cards user_id {parsed.user_id!r} differs from {user_id!r}")
    return {card.session_id: card for card in parsed.user_cards}


def load_rubrics(dataset_dir: Path, user_id: str, *, level: EvalLevel = 1) -> dict[str, SessionRubric]:
    """Load ONLY one user's private rubrics under root/private/rubrics (never inspects private/user_cards)."""
    require(dataset_dir.is_dir(), f"expected interactive dataset directory: {dataset_dir}")
    rubric_files = _list_user_json_files(dataset_dir / RUBRICS_DIR, "private/rubrics/")
    require(user_id in rubric_files, f"unknown user_id {user_id!r} in private/rubrics/")
    parsed = PrivateRubricFile.model_validate(read_json(rubric_files[user_id]))
    check_file_level(rubric_files[user_id], parsed.level, level)
    require(parsed.user_id == user_id, f"rubric user_id {parsed.user_id!r} differs from {user_id!r}")
    return {item.session_id: item for item in parsed.rubrics}


def load_run_inputs(
    dataset_dir: Path,
    *,
    level: EvalLevel = 1,
) -> list[tuple[PublicTrajectory, dict[str, PrivateUserCard], dict[str, SessionRubric]]]:
    """Load the three inputs consumed by the text-only interactive runner."""
    trajectories = load_interactive_trajectories(dataset_dir, level=validate_benchmark_level(level))
    return [(traj.public, traj.user_cards, traj.rubrics) for traj in trajectories]


def load_score_rubrics(
    dataset_dir: Path,
    trajectories: Sequence[Any],
    *,
    level: EvalLevel = 1,
) -> dict[str, dict[str, SessionRubric]]:
    """Load and cross-validate ONLY private/rubrics/ against run trajectories; never touches private/user_cards/."""
    validate_benchmark_level(level)
    _validate_dataset_structure_envelope(dataset_dir)
    rubric_files = _list_user_json_files(dataset_dir / RUBRICS_DIR, "private/rubrics/")
    expected_users = {t.user_id for t in trajectories}
    require(
        set(rubric_files) == expected_users,
        "user files in private/rubrics/ must match run trajectories 1-to-1",
    )
    rubrics_by_user: dict[str, dict[str, SessionRubric]] = {}
    for traj in trajectories:
        session_rubrics = load_rubrics(dataset_dir, traj.user_id, level=level)
        if getattr(traj, "frozen_snapshot_version", "") is None or getattr(traj, "stop_reason", None):
            require(len(session_rubrics) == traj.learning_sessions + traj.terminal_sessions,
                    "rubric count must match the planned sessions for the stopped trajectory")
            completed_ids = {session.session_id for session in traj.sessions}
            session_rubrics = {sid: rubric for sid, rubric in session_rubrics.items() if sid in completed_ids}
        validate_rubrics_for_sessions(traj.sessions, session_rubrics, level=level)
        rubrics_by_user[traj.user_id] = session_rubrics
    return rubrics_by_user


def load_interactive_trajectories(
    dataset_dir: Path,
    *,
    level: EvalLevel = 1,
) -> list[UserTrajectory]:
    """Validate and load all three strictly separated parts of an interactive dataset."""
    return load_selected_dataset(dataset_dir, level=level)


def write_interactive_dataset(
    dataset_dir: Path,
    trajectories: Sequence[UserTrajectory],
    *,
    overwrite: bool = False,
) -> None:
    """Validate and atomically serialize trajectories into a strictly separated dataset directory."""
    dataset_dir = Path(dataset_dir)
    if overwrite and dataset_dir.exists():
        _validate_dataset_structure_envelope(dataset_dir)
    else:
        require(not dataset_dir.exists(), f"interactive dataset directory already exists: {dataset_dir}")
    require(bool(trajectories), "cannot write empty interactive dataset")
    seen_users: set[str] = set()
    seen_sessions: set[str] = set()
    validated = [
        UserTrajectory.model_validate(t.model_dump() if isinstance(t, UserTrajectory) else t)
        for t in trajectories
    ]
    for traj in validated:
        require(traj.user_id not in seen_users, f"duplicate user_id {traj.user_id!r}")
        seen_users.add(traj.user_id)
        for session in traj.public.all_sessions():
            require(session.session_id not in seen_sessions, f"duplicate global session_id {session.session_id!r}")
            seen_sessions.add(session.session_id)

    dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{dataset_dir.name}.tmp-", dir=dataset_dir.parent))
    try:
        for traj in validated:
            ordered_ids = [s.session_id for s in traj.public.all_sessions()]
            level = traj.level or traj.public.level
            label = {"level": level} if level is not None else {}
            public = traj.public.model_dump(mode="json") | label
            write_json(staging_dir / PUBLIC_DIR / f"{traj.user_id}.json", public)
            cards_file = PrivateUserCardsFile(
                **label,
                user_id=traj.user_id,
                user_cards=[traj.user_cards[sid] for sid in ordered_ids],
            )
            write_json(staging_dir / USER_CARDS_DIR / f"{traj.user_id}.json", cards_file.model_dump(mode="json"))
            rubric_file = PrivateRubricFile(
                **label,
                user_id=traj.user_id,
                rubrics=[traj.rubrics[sid] for sid in ordered_ids],
            )
            write_json(staging_dir / RUBRICS_DIR / f"{traj.user_id}.json", rubric_file.model_dump(mode="json"))
            if traj.tool_envs:
                env_file = PrivateToolEnvsFile(
                    user_id=traj.user_id,
                    tool_envs=[SessionToolEnvEntry(session_id=sid, env_spec=traj.tool_envs[sid])
                               for sid in ordered_ids if sid in traj.tool_envs],
                )
                write_json(staging_dir / TOOL_ENVS_DIR / f"{traj.user_id}.json", env_file.model_dump(mode="json"))
        if overwrite and dataset_dir.exists():
            shutil.rmtree(dataset_dir)
        staging_dir.rename(dataset_dir)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
