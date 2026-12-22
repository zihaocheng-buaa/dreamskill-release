"""Atomic 4-part Level 3 dataset staging, transfer & provenance verification, and publication."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterator

from benchmark.data import require, write_json
from benchmark.l1_synthesis.blueprint.b4_publish import install_approved, install_staged_dataset
from benchmark.l1_synthesis.blueprint.common import normalized
from benchmark.l3_synthesis import seeds
from eval.dataset import (
    PrivateRubricFile,
    PrivateUserCardsFile,
    PublicTrajectory,
    load_selected_dataset,
)
from eval.tools.base import PrivateToolEnvsFile

_REAL_MUTATING_TOOLS = seeds.MUTATING_TOOLS - frozenset({"get_unread_emails", "get_webpage"})


def _session_write_signature(row: dict[str, Any]) -> str | None:
    traj = row.get("trajectories") or {}
    calls = traj.get("preferred_tool_calls") or ()
    muts = [
        (
            c["name"],
            {
                k: v
                for k, v in c["arguments"].items()
                if k not in {"user_id"} and not (isinstance(v, dict) and "$ref_call" in v)
            },
        )
        for c in calls
        if c.get("name") in _REAL_MUTATING_TOOLS
    ]
    return json.dumps(muts, sort_keys=True, ensure_ascii=False) if muts else None


def validate_l3_terminal_dual_support(uid: str, compiled_sessions: list[dict[str, Any]]) -> None:
    learning_rows = [row for row in compiled_sessions if row["phase"] == "learning"]
    terminals = [row for row in compiled_sessions if row["phase"] == "terminal"]
    learning_ids = {row["public_session_id"] for row in learning_rows}
    require(len(learning_rows) >= 1 and bool(terminals), f"{uid}: expected >= 1 learning and >= 1 terminal sessions")

    ordered = [*learning_rows, *terminals]
    seen_prompts: set[str] = set()
    prev_clock: datetime | None = None
    for row in ordered:
        sid = row["public_session_id"]
        p_norm = normalized(row["public"]["initial_prompt"])
        require(p_norm not in seen_prompts, f"{uid} {sid}: duplicate initial_prompt across sessions")
        seen_prompts.add(p_norm)
        if "scenario_clock" in row:
            dt = datetime.fromisoformat(row["scenario_clock"])
            if prev_clock is not None:
                require(dt > prev_clock, f"{uid} {sid}: scenario_clock {row['scenario_clock']} is not strictly monotonic")
            prev_clock = dt

    learning_sigs_by_wf: dict[str, set[str]] = {}
    for row in learning_rows:
        sig = _session_write_signature(row)
        if sig is not None:
            learning_sigs_by_wf.setdefault(row.get("workflow_id", ""), set()).add(sig)

    term_sigs_by_wf: dict[str, set[str]] = {}
    for row in terminals:
        sid = row["public_session_id"]
        wf_id = row.get("workflow_id", "")
        sig = _session_write_signature(row)
        if sig is not None:
            require(
                sig not in learning_sigs_by_wf.get(wf_id, set()),
                f"{uid} {sid}: Terminal mutating write target duplicates a Learning session in {wf_id}",
            )
            require(
                sig not in term_sigs_by_wf.get(wf_id, set()),
                f"{uid} {sid}: Terminal mutating write target duplicates another Terminal session in {wf_id}",
            )
            term_sigs_by_wf.setdefault(wf_id, set()).add(sig)

        p_items = [item for item in row["rubric"]["rubric_items"] if item["category"] == "personalization"]
        require(bool(p_items), f"{uid} {sid}: terminal session requires >= 1 personalization item")
        for item in p_items:
            sources = item["source_session_ids"]
            require(
                len(sources) >= 1 and len(sources) == len(set(sources)) and set(sources) <= learning_ids,
                f"{uid} {sid} {item['item_id']}: requires >= 1 supporting Learning source_session_ids, got {sources}",
            )


def build_l3_user_files(uid: str, compiled_sessions: list[dict[str, Any]]) -> dict[Path, dict[str, Any]]:
    validate_l3_terminal_dual_support(uid, compiled_sessions)
    learning_pub = [row["public"] for row in compiled_sessions if row["phase"] == "learning"]
    terminal_pub = [row["public"] for row in compiled_sessions if row["phase"] == "terminal"]
    cards = [row["user_card"] for row in compiled_sessions]
    rubrics = [row["rubric"] for row in compiled_sessions]
    tool_envs = [row["tool_env"] for row in compiled_sessions]

    pub_model = PublicTrajectory.model_validate(dict(
        user_id=uid,
        level=3,
        learning_sessions=learning_pub,
        terminal_sessions=terminal_pub,
    ))
    cards_model = PrivateUserCardsFile.model_validate(dict(
        user_id=uid,
        level=3,
        user_cards=cards,
    ))
    rubrics_model = PrivateRubricFile.model_validate(dict(
        user_id=uid,
        level=3,
        rubrics=rubrics,
    ))
    envs_model = PrivateToolEnvsFile.model_validate(dict(
        user_id=uid,
        tool_envs=tool_envs,
    ))
    return {
        Path("public") / f"{uid}.json": pub_model.model_dump(mode="json"),
        Path("private/user_cards") / f"{uid}.json": cards_model.model_dump(mode="json"),
        Path("private/rubrics") / f"{uid}.json": rubrics_model.model_dump(mode="json"),
        Path("private/tool_envs") / f"{uid}.json": envs_model.model_dump(mode="json"),
    }


@contextmanager
def staged_l3_user_dataset(
    uid: str,
    compiled_sessions: list[dict[str, Any]],
    parent_dir: Path,
) -> Iterator[tuple[Path, list[Path], dict[str, Any]]]:
    files = build_l3_user_files(uid, compiled_sessions)
    parent_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".l3-publish-{uid}-", dir=parent_dir) as directory:
        staging = Path(directory)
        for rel_path, payload in files.items():
            write_json(staging / rel_path, payload)
        bundles = load_selected_dataset(staging, level=3, user_ids=[uid], verify_tool_backends=True)
        require(len(bundles) == 1, f"{uid}: expected one validated Level 3 bundle")
        bundle = bundles[0]
        summary = dict(
            user_id=uid,
            level=3,
            learning_sessions=len(bundle.public.learning_sessions),
            terminal_sessions=len(bundle.public.terminal_sessions),
            total_rubric_items=sum(len(r.rubric_items) for r in bundle.rubrics.values()),
        )
        yield staging, list(files.keys()), summary


def write_l3_preview_dataset(
    uid: str,
    compiled_sessions: list[dict[str, Any]],
    preview_dir: Path,
) -> dict[str, Any]:
    preview_dir.parent.mkdir(parents=True, exist_ok=True)
    with staged_l3_user_dataset(uid, compiled_sessions, preview_dir.parent) as (staging, rel_paths, summary):
        install_staged_dataset(staging, preview_dir, rel_paths)
        return dict(**summary, published=False, preview_only=True, preview_dir=str(preview_dir))


def publish_l3_user_dataset(
    uid: str,
    compiled_sessions: list[dict[str, Any]],
    dataset_dir: Path,
    *,
    candidate: Path,
    live: Path,
    inputs: dict,
    b1: dict,
    b2_list: list,
    blueprint: dict,
    specs: list,
    counts: dict,
) -> dict[str, Any]:
    from .b3_compile import check_l3_workflow_approvals
    from .b4_sessions import check_l3_session_approvals

    check_l3_workflow_approvals(candidate, b1, b2_list, blueprint)
    expected = [*blueprint["learning_sessions"], *blueprint["terminal_sessions"]]
    require([s["session_id"] for s in expected] == [s["session_id"] for s in specs],
            f"{uid}: expected all approved learning and terminal sessions in order")
    check_l3_session_approvals(candidate, specs, compiled_sessions)
    dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    with staged_l3_user_dataset(uid, compiled_sessions, dataset_dir.parent) as (staging, rel_paths, summary):
        result = dict(summary, **counts, published=True, checkpoint_dir=str(live))
        return install_approved(candidate, live, dataset_dir, staging, rel_paths, inputs, result)
