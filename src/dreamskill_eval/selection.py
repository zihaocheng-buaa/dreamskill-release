"""Resolve requested cases against the release, preserving the public session order."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from eval import SUPPORTED_LEVELS, EvalConfigError, EvalLevel
from eval.dataset import PUBLIC_DIR, RUBRICS_DIR, TOOL_ENVS_DIR, USER_CARDS_DIR, load_selected_dataset
from eval.tools import create_tool_backend
from eval.types import FrozenModel, NonEmptyText, RunLevel, UserId

from .cases import FLASH_15, FLASH_15_DATASET


_R3_TEXT_LEVELS = {
    1: "51083e1a597ebc13af8e143ec302a6c5d9be00a1253df36910bfae822989eb8e",
    2: "c9d9f343a66ece3f29e0a4117c46cf53fb83fe6f4b87898659db2e6cec953630",
}
_RELEASE_LEVEL_SHA256 = {
    FLASH_15_DATASET: {
        1: "0fc057bb986258132c1b75075aa8b5722975f6ebee6e84501acfefe8e475037c",
        2: "31c16da1c9c95bac2358379155a720b8f6f5b9b9091ed22908e85023f99b7198",
        3: "d76525842877eaa0023c378eff808b6f790d462b2c1483f104e4d5a704a4f771",
    },
    "DreamSkill-100-r3": _R3_TEXT_LEVELS,
    "DreamSkill-150-r3": {
        **_R3_TEXT_LEVELS,
        3: "f9c362110b281ab4a9186b401e1680b24f777e400ff8d1794b1244a837b1786a",
    },
}
_INPUTS = (PUBLIC_DIR, USER_CARDS_DIR, RUBRICS_DIR)


def _missing_inputs(directory: Path, parts: tuple[Path, ...], user_id: str | None = None) -> list[str]:
    if not directory.is_dir():
        return [f"missing directory {directory}"]
    absent = [f"missing {part}/" for part in parts if not (directory / part).is_dir()]
    if absent:
        return absent
    names = {f"{user_id}.json"} if user_id else {
        path.name for part in parts for path in (directory / part).glob("*.json")
    }
    return [
        f"missing {part / name}" for name in sorted(names) for part in parts
        if not (directory / part / name).is_file()
    ]


class Selection(FrozenModel):
    level: RunLevel
    user_id: UserId
    terminal_session_ids: list[NonEmptyText] | None = Field(default=None, min_length=1)


@dataclass(frozen=True)
class CheckedCase:
    level: EvalLevel
    user_id: str
    learning_session_ids: tuple[str, ...]
    terminal_session_ids: tuple[str, ...]
    authorization_terminals: int
    subset: bool

    def run_kwargs(self, root: Path) -> dict[str, Any]:
        """Build the selection part of a per-person eval.RunConfig."""
        return {
            "dataset_dir": root / f"L{self.level}",
            "level": self.level,
            "user_ids": (self.user_id,),
            "terminal_session_ids": {self.user_id: self.terminal_session_ids} if self.subset else None,
        }


def select_cases(
    dataset: str, root: Path, cases: Literal["flash-15", "all"] | list[Selection],
) -> tuple[list[CheckedCase], list[str]]:
    if cases == "flash-15" and dataset != FLASH_15_DATASET:
        return [], [f"cases flash-15 requires dataset {FLASH_15_DATASET}"]
    if not root.is_dir():
        return [], [f"missing dataset {dataset} at {root} (set --dataset-dir or DREAMSKILL_EVAL_DATASET_DIR)"]

    expected = _RELEASE_LEVEL_SHA256.get(dataset, {})
    if cases == "all":
        requests = [
            (level, None, None) for level in sorted(SUPPORTED_LEVELS)
            if level in expected or (root / f"L{level}").exists()
        ]
        if not requests:
            return [], [f"missing dataset levels (L1, L2 or L3) at {root}"]
    else:
        groups = FLASH_15 if cases == "flash-15" else cases
        requests = [(group.level, group.user_id, group.terminal_session_ids) for group in groups]

    errors = []
    backend_errors = []
    selected = []
    seen = set()
    if expected:
        for level in sorted({level for level, _, _ in requests}):
            if level not in expected:
                errors.append(f"{dataset} does not include L{level}")
                continue
            directory = root / f"L{level}"
            digest = sha256()
            try:
                parts = (*_INPUTS, TOOL_ENVS_DIR) if level == 3 else _INPUTS
                for path in sorted(p for part in parts for p in (directory / part).glob("*.json")):
                    digest.update(path.relative_to(directory).as_posix().encode() + b"\0")
                    digest.update(sha256(path.read_bytes()).digest())
            except OSError:
                errors.append(f"cannot read {dataset} L{level} inputs at {directory}")
                continue
            if digest.hexdigest() != expected[level]:
                errors.append(f"{dataset} L{level} release mismatch or incomplete inputs at {directory}")
                errors.extend(f"L{level}: {issue}" for issue in _missing_inputs(directory, parts))
        if errors:
            return [], errors

    for level, user_id, terminals in requests:
        label = f"L{level}" if user_id is None else f"L{level}/{user_id}"
        if (level, user_id) in seen:
            errors.append(f"{label}: duplicate user selection")
            continue
        seen.add((level, user_id))
        if terminals is not None and len(set(terminals)) != len(terminals):
            errors.append(f"{label}: duplicate terminal_session_ids")
            continue
        args = dict(
            dataset_dir=root / f"L{level}", level=level,
            user_ids=(user_id,) if user_id is not None else None,
            terminal_session_ids={user_id: terminals} if terminals is not None else None,
        )
        backend_failure = None
        try:
            try:
                bundles = load_selected_dataset(**args)
            except (EvalConfigError, OSError, ImportError) as exc:
                if level != 3:
                    raise
                bundles = load_selected_dataset(**args, verify_tool_backends=False)
                backend_failure = type(exc).__name__
        except (EvalConfigError, OSError, ImportError) as exc:
            problems = _missing_inputs(args["dataset_dir"], _INPUTS, user_id)
            if level == 3 and f"missing {TOOL_ENVS_DIR}/" in str(exc):
                for path in (args["dataset_dir"] / PUBLIC_DIR).glob("*.json"):
                    if f"missing {TOOL_ENVS_DIR / path.name} for sessions " in str(exc):
                        problems.append(f"missing {TOOL_ENVS_DIR / path.name}")
            if not problems:
                reason = "unknown terminal_session_ids" if str(exc).startswith("unknown terminal") else "invalid dataset"
                problems.append(f"{reason} in {args['dataset_dir']}")
            errors.extend(f"{label}: {issue}" for issue in problems)
            continue
        if backend_failure:
            failures = {}
            for bundle in bundles:
                for session in bundle.public.all_sessions():
                    spec = bundle.tool_envs.get(session.session_id)
                    if spec is None or spec.backend in failures:
                        continue
                    try:
                        create_tool_backend(spec, allowed_tool_names=[tool.name for tool in session.tools])
                    except (EvalConfigError, OSError, ImportError) as error:
                        cause = error
                        while cause.__cause__ is not None:
                            cause = cause.__cause__
                        detail = f"missing {cause.name}" if isinstance(cause, ImportError) else type(cause).__name__
                        failures[spec.backend] = (
                            f"L3/{bundle.user_id}: tool backend check failed ({spec.backend}, {detail})"
                        )
            if failures:
                backend_errors.extend(failures.values())
            else:
                backend_errors.append(f"{label}: full tool environment validation failed ({backend_failure})")
        for bundle in bundles:
            terminal_ids = tuple(session.session_id for session in bundle.public.terminal_sessions)
            selected.append(CheckedCase(
                level=level,
                user_id=bundle.user_id,
                learning_session_ids=tuple(session.session_id for session in bundle.public.learning_sessions),
                terminal_session_ids=terminal_ids,
                authorization_terminals=sum(
                    any(item.gated_tool_names for item in bundle.rubrics[sid].rubric_items)
                    for sid in terminal_ids
                ),
                subset=terminals is not None,
            ))
    return ([] if errors else selected), errors + backend_errors
