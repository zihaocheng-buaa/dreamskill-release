"""Static L1/L2/L3 dataset loading and essential-vs-shell view projection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from eval.dataset import (
    PUBLIC_DIR,
    RUBRICS_DIR,
    TOOL_ENVS_DIR,
    USER_CARDS_DIR,
    UserTaskBundle,
    load_selected_dataset,
    read_json,
)
from eval.types import EvalConfigError, EvalLevel

from .models import (
    DatasetSessionSummary,
    DatasetSessionView,
    DatasetSummary,
    DatasetUserSummary,
    DatasetUserView,
    EssentialRubricItem,
    EssentialSessionInfo,
    MatchingRunRef,
    SecondarySessionShells,
    SourceSessionLink,
    TeachingNoteView,
    ToolSpecView,
    ViewerError,
    WithdrawnFactView,
)
from .paths import PathGuard

LevelSource = Literal["explicit", "declared", "preset", "tool_envs", "inferred"]


@dataclass(frozen=True)
class LoadedDataset:
    """Validated read-only static dataset keyed by user_id."""

    path: Path
    resolved_level: EvalLevel
    level_source: LevelSource
    bundles: dict[str, UserTaskBundle]
    user_order: tuple[str, ...]


def _prompt_preview(text: str, limit: int = 110) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "…"


def _inspect_declared_levels_and_tools(dataset_dir: Path) -> tuple[set[int], bool]:
    declared: set[int] = set()
    has_tools = (dataset_dir / TOOL_ENVS_DIR).is_dir()
    for rel in (PUBLIC_DIR, USER_CARDS_DIR, RUBRICS_DIR):
        part_dir = dataset_dir / rel
        if not part_dir.is_dir():
            continue
        for json_file in sorted(part_dir.glob("*.json")):
            try:
                raw = read_json(json_file)
            except EvalConfigError as exc:
                raise ViewerError("invalid_dataset", str(exc), status_code=400) from exc
            if isinstance(raw, dict):
                lvl = raw.get("level")
                if lvl is not None:
                    if type(lvl) is not int or lvl not in {1, 2, 3}:
                        raise ViewerError(
                            "invalid_dataset",
                            f"Invalid declared level {lvl!r} in {json_file.name}",
                            status_code=400,
                        )
                    declared.add(lvl)
                if rel == PUBLIC_DIR and not has_tools:
                    for key in ("learning_sessions", "terminal_sessions"):
                        entries = raw.get(key)
                        if isinstance(entries, list) and any(
                            isinstance(item, dict) and bool(item.get("tools")) for item in entries
                        ):
                            has_tools = True
    return declared, has_tools


def _resolve_level_and_load(
    dataset_dir: Path,
    *,
    explicit_level: int | None,
    preset_levels: Mapping[Path, int] | None,
) -> tuple[EvalLevel, LevelSource, list[UserTaskBundle]]:
    if explicit_level is not None:
        if explicit_level not in {1, 2, 3}:
            raise ViewerError("invalid_level", f"Unsupported level: {explicit_level}", status_code=400)
        try:
            bundles = load_selected_dataset(dataset_dir, level=explicit_level, verify_tool_backends=False)
        except EvalConfigError as exc:
            raise ViewerError("invalid_dataset", str(exc), status_code=400) from exc
        return explicit_level, "explicit", bundles

    declared, has_tools = _inspect_declared_levels_and_tools(dataset_dir)
    if len(declared) > 1:
        raise ViewerError(
            "invalid_dataset",
            f"Conflicting declared levels in dataset files: {sorted(declared)}",
            status_code=400,
        )
    if len(declared) == 1:
        level = next(iter(declared))
        try:
            bundles = load_selected_dataset(dataset_dir, level=level, verify_tool_backends=False)
        except EvalConfigError as exc:
            raise ViewerError("invalid_dataset", str(exc), status_code=400) from exc
        return level, "declared", bundles

    if has_tools:
        try:
            bundles = load_selected_dataset(dataset_dir, level=3, verify_tool_backends=False)
        except EvalConfigError as exc:
            raise ViewerError("invalid_dataset", str(exc), status_code=400) from exc
        return 3, "tool_envs", bundles

    if preset_levels and dataset_dir in preset_levels:
        preset_level = preset_levels[dataset_dir]
        if preset_level in {1, 2, 3}:
            try:
                bundles = load_selected_dataset(dataset_dir, level=preset_level, verify_tool_backends=False)
            except EvalConfigError as exc:
                raise ViewerError("invalid_dataset", str(exc), status_code=400) from exc
            return preset_level, "preset", bundles

    valid: list[tuple[EvalLevel, list[UserTaskBundle]]] = []
    errors: dict[int, str] = {}
    for candidate in (1, 2):
        try:
            loaded = load_selected_dataset(dataset_dir, level=candidate, verify_tool_backends=False)
            valid.append((candidate, loaded))
        except EvalConfigError as exc:
            errors[candidate] = str(exc)

    if len(valid) == 1:
        return valid[0][0], "inferred", valid[0][1]
    if len(valid) > 1:
        raise ViewerError(
            "ambiguous_level",
            "Dataset files omit level and satisfy both Level 1 and Level 2 schemas; choose a level explicitly.",
            status_code=409,
            details={"candidate_levels": [lvl for lvl, _ in valid], "path": str(dataset_dir)},
        )
    raise ViewerError(
        "invalid_dataset",
        errors.get(1) or errors.get(2) or "Dataset failed validation.",
        status_code=400,
    )


def open_dataset(
    guard: PathGuard,
    path: str | Path,
    *,
    level: int | None = None,
    preset_levels: Mapping[Path, int] | None = None,
) -> LoadedDataset:
    resolved = guard.resolve_dir(path)
    guard.assert_tree_within_bounds(resolved, ("public", "private"))
    resolved_level, level_source, bundles = _resolve_level_and_load(
        resolved,
        explicit_level=level,
        preset_levels=preset_levels,
    )
    bundle_map = {b.user_id: b for b in bundles}
    return LoadedDataset(
        path=resolved,
        resolved_level=resolved_level,
        level_source=level_source,
        bundles=bundle_map,
        user_order=tuple(b.user_id for b in bundles),
    )


def build_dataset_summary(loaded: LoadedDataset, *, source_id: str) -> DatasetSummary:
    users: list[DatasetUserSummary] = []
    total_learning = 0
    total_terminal = 0
    any_tools = False
    for uid in loaded.user_order:
        bundle = loaded.bundles[uid]
        n_learn = len(bundle.public.learning_sessions)
        n_term = len(bundle.public.terminal_sessions)
        has_tools = bool(bundle.tool_envs) or any(bool(s.tools) for s in bundle.public.all_sessions())
        total_learning += n_learn
        total_terminal += n_term
        any_tools = any_tools or has_tools
        users.append(
            DatasetUserSummary(
                user_id=uid,
                learning_count=n_learn,
                terminal_count=n_term,
                has_tools=has_tools,
            )
        )
    return DatasetSummary(
        source_id=source_id,
        path=str(loaded.path),
        resolved_level=loaded.resolved_level,
        level_source=loaded.level_source,
        user_count=len(users),
        learning_session_count=total_learning,
        terminal_session_count=total_terminal,
        has_tool_envs=any_tools,
        users=users,
    )


def _get_bundle(loaded: LoadedDataset, user_id: str) -> UserTaskBundle:
    bundle = loaded.bundles.get(user_id)
    if bundle is None:
        raise ViewerError("user_not_found", f"User {user_id!r} not found in dataset.", status_code=404)
    return bundle


def build_user_view(
    loaded: LoadedDataset,
    user_id: str,
    *,
    source_id: str = "",
    matching_runs: Sequence[MatchingRunRef] = (),
    session_runs: Mapping[str, Sequence[MatchingRunRef]] | None = None,
) -> DatasetUserView:
    bundle = _get_bundle(loaded, user_id)

    def _summarize(session) -> DatasetSessionSummary:
        rubric = bundle.rubrics[session.session_id]
        pers_count = sum(1 for item in rubric.rubric_items if item.category == "personalization")
        runs_for_sess = list(session_runs.get(session.session_id, ())) if session_runs else []
        return DatasetSessionSummary(
            session_id=session.session_id,
            phase=session.phase,
            session_kind=rubric.session_kind,
            prompt_preview=_prompt_preview(session.initial_prompt),
            rubric_count=len(rubric.rubric_items),
            personalization_count=pers_count,
            tool_count=len(session.tools),
            matching_runs=runs_for_sess,
        )

    return DatasetUserView(
        source_id=source_id,
        user_id=user_id,
        resolved_level=loaded.resolved_level,
        learning_sessions=[_summarize(s) for s in bundle.public.learning_sessions],
        terminal_sessions=[_summarize(s) for s in bundle.public.terminal_sessions],
        matching_runs=list(matching_runs),
    )


def build_session_view(
    loaded: LoadedDataset,
    user_id: str,
    session_id: str,
    *,
    source_id: str = "",
    matching_runs: Sequence[MatchingRunRef] = (),
) -> DatasetSessionView:
    bundle = _get_bundle(loaded, user_id)
    sessions_by_id = {s.session_id: s for s in bundle.public.all_sessions()}
    session = sessions_by_id.get(session_id)
    if session is None:
        raise ViewerError("session_not_found", f"Session {session_id!r} not found for user {user_id!r}.", status_code=404)

    card = bundle.user_cards[session_id]
    rubric = bundle.rubrics[session_id]
    tool_env = bundle.tool_envs.get(session_id)

    essential_items: list[EssentialRubricItem] = []
    teaching_notes: list[TeachingNoteView] = []
    for item in rubric.rubric_items:
        source_links = [
            SourceSessionLink(
                session_id=src_id,
                phase=sessions_by_id[src_id].phase,
                session_kind=bundle.rubrics[src_id].session_kind,
                prompt_preview=_prompt_preview(sessions_by_id[src_id].initial_prompt, limit=84),
            )
            for src_id in item.source_session_ids
        ]
        essential_items.append(
            EssentialRubricItem(
                item_id=item.item_id,
                category=item.category,
                requirement=item.requirement,
                mode=item.mode,
                applies_when=item.applies_when,
                source_sessions=source_links,
            )
        )
        if item.teaching_note:
            teaching_notes.append(
                TeachingNoteView(
                    item_id=item.item_id,
                    requirement=item.requirement,
                    teaching_note=item.teaching_note,
                )
            )

    essential = EssentialSessionInfo(
        session_id=session.session_id,
        user_id=user_id,
        phase=session.phase,
        session_kind=rubric.session_kind,
        initial_prompt=session.initial_prompt,
        task_goal=card.task_goal,
        rubric_items=essential_items,
        tool_backend=tool_env.backend if tool_env is not None else None,
        tool_names=[tool.name for tool in session.tools],
    )
    shells = SecondarySessionShells(
        raw_user_utterances=list(card.raw_user_utterances),
        on_demand_facts=list(card.on_demand_facts),
        withdrawn_facts=[WithdrawnFactView(fact=w.fact, rule=w.rule) for w in card.withdrawn_facts],
        active_facts=list(rubric.active_facts),
        teaching_notes=teaching_notes,
        tool_specs=[
            ToolSpecView(name=t.name, description=t.description, parameters=dict(t.parameters))
            for t in session.tools
        ],
        tool_env=tool_env.model_dump(mode="json") if tool_env is not None else None,
    )
    return DatasetSessionView(
        source_id=source_id,
        user_id=user_id,
        resolved_level=loaded.resolved_level,
        essential=essential,
        secondary_shells=shells,
        matching_runs=list(matching_runs),
    )
