"""Text checks shared by staged and direct writers."""

import re

from dreamskill.config import DataError
from dreamskill.contracts.library import SkillVersion
from dreamskill.contracts.types import CandidateDraft


def validate_text(
    proposal: CandidateDraft, prior: SkillVersion | None, previous: SkillVersion | None = None,
) -> None:
    for label, skill in (("prior_skill", prior), ("previous_draft", previous)):
        if (
            skill is not None
            and proposal.description.strip() == skill.description.strip()
            and proposal.content.strip() == skill.content.strip()
        ):
            raise DataError(f"candidate skill fields are identical to {label}")

    has_bullet: bool | None = None
    for line in proposal.content.strip().splitlines():
        if not line.strip():
            continue
        if re.match(r" {0,3}##[ \t]+\S", line):
            if has_bullet is False:
                raise DataError("each ## heading needs at least one - bullet")
            has_bullet = False
        elif has_bullet is None:
            raise DataError("content must begin with a ## heading and omit front matter")
        elif re.match(r" {0,3}-[ \t]+\S", line):
            has_bullet = True
        elif not has_bullet:
            raise DataError("start each section with a - bullet")
    if not has_bullet:
        raise DataError("each ## heading needs at least one - bullet")
