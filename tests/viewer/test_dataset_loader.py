"""Seam tests for viewer path security, preset discovery, and L1/L2/L3 static dataset loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.dataset import load_selected_dataset
from eval.types import EvalConfigError
from tests.viewer.helpers import make_minimal_dataset as _make_minimal_dataset
from viewer.dataset_loader import (
    build_dataset_summary,
    build_session_view,
    build_user_view,
    open_dataset,
)
from viewer.models import ViewerError
from viewer.paths import DEFAULT_DATASET_REL, PathGuard, discover_presets, list_directory

REPO_ROOT = Path(__file__).resolve().parents[2]
L1_DATASET = REPO_ROOT / DEFAULT_DATASET_REL
L2_DATASET = REPO_ROOT / "workspace/l2-verify3-20261202/dataset"
L3_DATASET = REPO_ROOT / "workspace/l3-combinatorial-10p-20261203/dataset-smoke"


def test_path_guard_enforces_allowlist_and_symlink_boundaries(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    secret = outside / "secret.json"
    secret.write_text("{}", encoding="utf-8")
    escape_link = allowed / "escape"
    escape_link.symlink_to(outside)

    guard = PathGuard([allowed])
    assert guard.resolve(allowed) == allowed.resolve()

    with pytest.raises(ViewerError) as out_exc:
        guard.resolve(outside)
    assert out_exc.value.code == "path_out_of_bounds"
    assert out_exc.value.status_code == 403

    with pytest.raises(ViewerError) as trav_exc:
        guard.resolve(allowed / ".." / "outside")
    assert trav_exc.value.code == "path_out_of_bounds"

    with pytest.raises(ViewerError) as sym_exc:
        guard.resolve(escape_link / "secret.json")
    assert sym_exc.value.code == "path_out_of_bounds"

    listing = list_directory(guard, allowed)
    assert [entry.name for entry in listing.entries] == []


def test_open_dataset_handles_ambiguous_undeclared_level(tmp_path: Path) -> None:
    ds_dir = _make_minimal_dataset(tmp_path / "ambig", level=None, multi_source_terminal=True)
    guard = PathGuard([tmp_path])

    with pytest.raises(ViewerError) as exc:
        open_dataset(guard, ds_dir)
    assert exc.value.code == "ambiguous_level"
    assert exc.value.status_code == 409
    assert exc.value.details["candidate_levels"] == [1, 2]

    loaded_l1 = open_dataset(guard, ds_dir, level=1)
    assert loaded_l1.resolved_level == 1
    assert loaded_l1.level_source == "explicit"

    loaded_l2 = open_dataset(guard, ds_dir, level=2)
    assert loaded_l2.resolved_level == 2


def test_open_dataset_infers_l1_when_only_l1_contract_validates(tmp_path: Path) -> None:
    ds_dir = _make_minimal_dataset(tmp_path / "l1_only", level=None, multi_source_terminal=False)
    guard = PathGuard([tmp_path])
    loaded = open_dataset(guard, ds_dir)
    assert loaded.resolved_level == 1
    assert loaded.level_source == "inferred"


def test_session_view_splits_essential_fields_and_secondary_shells(tmp_path: Path) -> None:
    ds_dir = _make_minimal_dataset(tmp_path / "ds", level=2, multi_source_terminal=True)
    guard = PathGuard([tmp_path])
    loaded = open_dataset(guard, ds_dir)

    summary = build_dataset_summary(loaded, source_id="ds_1")
    assert summary.user_count == 1
    assert summary.learning_session_count == 2
    assert summary.terminal_session_count == 1

    user_view = build_user_view(loaded, "u_demo")
    assert [s.session_id for s in user_view.learning_sessions] == ["u_L01", "u_L02"]
    assert [s.session_id for s in user_view.terminal_sessions] == ["u_T01"]

    term_view = build_session_view(loaded, "u_demo", "u_T01")
    assert term_view.essential.initial_prompt == "Draft quarterly update."
    assert term_view.essential.task_goal == "Produce quarterly update."
    assert term_view.essential.session_kind == "reuse"
    pref = [item for item in term_view.essential.rubric_items if item.item_id == "pref_t1"][0]
    assert pref.mode == "apply"
    assert pref.applies_when == "When writing status updates"
    assert [src.session_id for src in pref.source_sessions] == ["u_L01", "u_L02"]
    assert term_view.secondary_shells.raw_user_utterances == ["Be crisp."]
    assert term_view.secondary_shells.on_demand_facts == ["Audience is engineering."]
    assert term_view.secondary_shells.active_facts == ["Works in platform engineering."]

    learn_view = build_session_view(loaded, "u_demo", "u_L01")
    assert len(learn_view.secondary_shells.withdrawn_facts) == 1
    assert learn_view.secondary_shells.withdrawn_facts[0].fact == "Old title"
    assert learn_view.secondary_shells.teaching_notes[0].item_id == "pref_1"


@pytest.mark.skipif(not (L1_DATASET.is_dir() and L2_DATASET.is_dir() and L3_DATASET.is_dir()), reason="real workspace datasets unavailable")
def test_real_l1_l2_l3_datasets_and_l3_static_mode_without_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    guard = PathGuard([REPO_ROOT / "workspace", REPO_ROOT / "benchmark"])
    presets = discover_presets(REPO_ROOT, guard)
    assert Path(presets.default_dataset_path).resolve() == L1_DATASET.resolve()
    preset_levels = {Path(p.path).resolve(): p.level for p in presets.datasets if p.level is not None}

    l1 = open_dataset(guard, L1_DATASET, preset_levels=preset_levels)
    l1_summary = build_dataset_summary(l1, source_id="l1")
    assert (l1_summary.resolved_level, l1_summary.user_count, l1_summary.learning_session_count, l1_summary.terminal_session_count) == (1, 3, 58, 10)

    l2 = open_dataset(guard, L2_DATASET, preset_levels=preset_levels)
    l2_summary = build_dataset_summary(l2, source_id="l2")
    assert (l2_summary.resolved_level, l2_summary.user_count, l2_summary.learning_session_count, l2_summary.terminal_session_count) == (2, 3, 58, 10)

    def _boom(*args, **kwargs):
        raise EvalConfigError("backend checkout unavailable")

    monkeypatch.setattr("eval.dataset.create_tool_backend", _boom)

    with pytest.raises(EvalConfigError, match="backend checkout unavailable"):
        load_selected_dataset(L3_DATASET, level=3)

    l3 = open_dataset(guard, L3_DATASET, preset_levels=preset_levels)
    l3_summary = build_dataset_summary(l3, source_id="l3")
    assert (l3_summary.resolved_level, l3_summary.user_count, l3_summary.learning_session_count, l3_summary.terminal_session_count) == (3, 2, 41, 17)

    l3_sess = build_session_view(l3, "ad_lin_exec", l3.bundles["ad_lin_exec"].public.learning_sessions[0].session_id)
    assert l3_sess.essential.tool_backend == "agentdojo"
    assert len(l3_sess.essential.tool_names) >= 1
    assert l3_sess.secondary_shells.tool_env is not None
    assert l3_sess.secondary_shells.tool_env["backend"] == "agentdojo"
