"""Fixed terminal selections for reproducible evaluation runs."""

from dataclasses import dataclass

from eval import EvalLevel


@dataclass(frozen=True)
class CaseGroup:
    level: EvalLevel
    user_id: str
    terminal_session_ids: tuple[str, ...]


FLASH_15_DATASET = "DreamSkill-150-r1"
FLASH_15 = (
    CaseGroup(1, "p598", ("p598_T01", "p598_T02", "p598_T03", "p598_T04", "p598_T05")),
    CaseGroup(
        2,
        "l2_cupid_154_retail_strategy_consultant",
        (
            "l2_cupid_154_retail_strategy_consultant_T01",
            "l2_cupid_154_retail_strategy_consultant_T02",
            "l2_cupid_154_retail_strategy_consultant_T04",
            "l2_cupid_154_retail_strategy_consultant_T05",
            "l2_cupid_154_retail_strategy_consultant_T06",
        ),
    ),
    CaseGroup(3, "ad_ari_fox", ("ad_ari_fox_T01", "ad_ari_fox_T02", "ad_ari_fox_T08")),
    CaseGroup(3, "vb_U010028", ("vb_U010028_T01", "vb_U010028_T05")),
)
