"""Pytest fixtures for the source checkouts used by the external methods."""

from pathlib import Path

import pytest


@pytest.fixture
def autoskill_repo() -> Path:
    from benchmark.interactive_external import DEFAULT_AUTOSKILL_REPO, _resolve_repo_path
    from dreamskill.config import DataError

    try:
        return _resolve_repo_path(
            None,
            env_var="AUTOSKILL_REPO",
            sibling_dirname="AutoSkill",
            fallback=DEFAULT_AUTOSKILL_REPO,
            package_name="autoskill",
        )
    except DataError as exc:
        pytest.skip(f"AutoSkill repository not available: {exc}")
