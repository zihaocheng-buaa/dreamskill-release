"""Domain raw-source normalizers producing UnifiedSourceUser records."""

from importlib import import_module

from .office_retro import build_user as build_office_retro_user
from .rebuttal_research import build_user as build_rebuttal_research_user
from .shop_repair import build_user as build_shop_repair_user
from .tutor_exam import build_user as build_tutor_exam_user

__all__ = [
    "cross_domain",
    "build_cross_domain_users",
    "build_office_retro_user",
    "build_rebuttal_research_user",
    "build_shop_repair_user",
    "build_tutor_exam_user",
]


def __getattr__(name):
    if name in {"cross_domain", "build_cross_domain_users"}:
        module = import_module(".cross_domain", __name__)
        return module if name == "cross_domain" else module.build_cross_domain_users
    raise AttributeError(name)
