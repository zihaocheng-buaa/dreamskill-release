"""Read-only local web viewer for DreamSkill datasets and eval-run-v3 replays."""

from .models import ViewerError
from .paths import DEFAULT_DATASET_REL, PathGuard

__all__ = ["DEFAULT_DATASET_REL", "PathGuard", "ViewerError"]
