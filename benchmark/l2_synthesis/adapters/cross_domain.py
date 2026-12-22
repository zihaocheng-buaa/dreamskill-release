"""Compose L2 source histories from intact recurring activities."""

import argparse
from pathlib import Path
from typing import NamedTuple

from benchmark.data import require

from ..unified_source import UnifiedSourceUser, save_unified_user
from . import office_retro, rebuttal_research, shop_repair, tutor_exam


class Activity(NamedTuple):
    domain: str
    episodes: tuple[int, ...]
    datasets: tuple[str, ...]
    context: str
    requests: tuple[str, ...]


ACTIVITIES = {
    "rebuttal": Activity(
        "rebuttal", (1, 2, 3, 4, 9), ("shwu22/RMR-75K", "allenai/aries", "deepscholar-bench/DeepScholarBench"),
        "Responds to peer reviews of machine learning papers.",
        ("The reviewer asked about our baseline. Can you draft a reply using the new ablation table?",
         "Here are the manuscript changes. Help me prepare our response to the second reviewer."),
    ),
    "scheduling": Activity(
        "office", (1, 2, 3), ("olly-styles/WorkBench", "kixlab/CUPID"),
        "Arranges meetings with external partners and internal teams.",
        ("Who can make Thursday's lab review on the partner side? I have our engineers' calendars here.",
         "Our partner lead has to leave early. Can you rework the meeting invitation around her availability?"),
    ),
    "correspondence": Activity(
        "office", (7, 8, 10), ("olly-styles/WorkBench", "kixlab/CUPID", "sangyon/BenchPreS"),
        "Prepares formal updates for bank and legal contacts.",
        ("The loan officer needs an update on the lab expansion. Can you draft the letter from these figures?",
         "Please turn the October training records into a formal status notice for outside counsel."),
    ),
    "papers": Activity(
        "rebuttal", (5, 6, 7, 8, 10), ("deepscholar-bench/DeepScholarBench", "shwu22/RMR-75K"),
        "Compares research papers for a lab reading group.",
        ("Can you compare how these papers evaluate retrieval before Friday's reading group?",
         "I have five abstracts and the citation notes. Help me draft the lab's related-work brief."),
    ),
    "math": Activity(
        "tutor", (1, 2, 3, 4, 9), ("eth-nlped/mathdial", "rose-e-wang/bridge"),
        "Tutors students who bring in written math solutions.",
        ("Maya's total looks off. Where did her reasoning first go astray in these steps?",
         "Here is where my algebra student stopped. What question could I ask her next?"),
    ),
    "retrospectives": Activity(
        "office", (4, 5, 6, 9), ("olly-styles/WorkBench", "kixlab/CUPID", "kixlab/CUPID-Raw"),
        "Reviews delivery and traffic metrics for weekly team retrospectives.",
        ("Here are this week's sprint board and blocker emails. Can you draft the Friday retrospective?",
         "What changed in the channel numbers since last month's review? I need a note for the team."),
    ),
    "shopping": Activity(
        "shop", (4, 5, 6), ("huaixiao/ShoppingComp",),
        "Compares desk equipment and household appliances.",
        ("Which of these monitors will work with both my laptop and the existing desk arm?",
         "I have five dehumidifier spec sheets. Can you narrow them down for a room without a drain?"),
    ),
    "returns": Activity(
        "shop", (7, 8, 9), ("sierra-research/tau-bench:retail",),
        "Handles exchanges and refunds for faulty orders.",
        ("The keyboard arrived with a sticking spacebar. Which exchanges does the store allow?",
         "Can you check the refund amount if I swap the faulty charger for the one in stock?"),
    ),
    "writing": Activity(
        "tutor", (5, 6, 7, 8, 10), ("EducationalTestingService/LEAF",),
        "Coaches students on IELTS Task 2 drafts and practice exercises.",
        ("Can you mark where this Task 2 essay stops supporting its claim?",
         "I'd like a follow-up exercise for tomorrow's lesson based on this student's draft."),
    ),
    "repair": Activity(
        "shop", (1, 2, 3, 10), ("rub-ksv/MyFixit-Dataset", "amazon-science/Wizard-of-Tasks:diy", "huaixiao/ShoppingComp"),
        "Troubleshoots household appliances and electronics.",
        ("The washer stopped mid-cycle. What can I check before ordering anything?",
         "Here are the symptoms and the service guide. Is it worth repairing this device?"),
    ),
}


REBUTTAL_OFFICE_CONTEXT = (
    "Leads authors through peer review, schedules joint engineering reviews with industry partners, and "
    "prepares the program's formal correspondence with its bank and outside counsel."
)
RESEARCH_TUTOR_CONTEXT = (
    "Prepares paper comparison briefs for the lab's reading group. After school, works through middle- and "
    "high-school students' written solutions and helps each student take the next step."
)
OFFICE_SHOP_CONTEXT = (
    "Uses sprint boards and traffic reports for weekly engineering retrospectives. At home, compares desk "
    "equipment and appliances against spec sheets and handles exchanges or refunds for faulty orders."
)
TUTOR_REPAIR_CONTEXT = (
    "Reviews IELTS Task 2 drafts and prepares practice exercises from students' mistakes. At home, checks "
    "equipment faults before deciding whether to buy a spare part or replace the unit."
)


TWO_DOMAINS = (
    ("u_rebuttal_office", "academic_rebuttal_and_office_operations",
     "AI lab director responsible for research and external program operations",
     REBUTTAL_OFFICE_CONTEXT, ("rebuttal", "scheduling", "correspondence")),
    ("u_research_tutor", "ml_literature_research_and_math_tutoring",
     "Machine learning researcher and after-school math tutor",
     RESEARCH_TUTOR_CONTEXT, ("papers", "math")),
    ("u_office_shop", "engineering_retrospectives_and_home_shopping",
     "Engineering program lead who manages the household's equipment purchases",
     OFFICE_SHOP_CONTEXT, ("retrospectives", "shopping", "returns")),
    ("u_tutor_repair", "writing_tutoring_and_home_equipment_repair",
     "Academic writing tutor who maintains the family's appliances and electronics",
     TUTOR_REPAIR_CONTEXT, ("writing", "repair")),
)


COMBINATIONS = (
    ("u_lab_director", "AI lab director who tutors academic writing and maintains the family's equipment",
     ("rebuttal", "scheduling", "correspondence", "writing", "repair"),
     "research_operations_writing_and_home_repair", REBUTTAL_OFFICE_CONTEXT + " " + TUTOR_REPAIR_CONTEXT),
    ("u_engineering_lead", "Engineering lead who runs a research reading group, tutors math and manages household purchases",
     ("papers", "math", "retrospectives", "shopping", "returns"),
     "engineering_research_math_and_home_shopping", RESEARCH_TUTOR_CONTEXT + " " + OFFICE_SHOP_CONTEXT),
    ("u_research_editor", "ML project editor who coaches exam writers and equips a home office",
     ("rebuttal", "writing", "papers", "retrospectives", "shopping")),
    ("u_program_manager", "Outreach program manager who teaches weekend math and maintains equipment at home",
     ("scheduling", "correspondence", "repair", "math", "returns")),
    ("u_lab_partner", "Research lab partner responsible for publications, finance and home equipment",
     ("rebuttal", "correspondence", "repair", "papers", "shopping")),
    ("u_tutoring_coordinator", "Coordinator of a technical tutoring program who handles returns at home",
     ("scheduling", "writing", "math", "retrospectives", "returns")),
    ("u_research_founder", "Applied ML startup founder handling partnerships, delivery and equipment purchases",
     ("rebuttal", "scheduling", "correspondence", "retrospectives", "shopping")),
    ("u_study_coach", "Graduate student who coaches exam candidates and maintains the household's devices",
     ("writing", "repair", "papers", "math", "returns")),
    ("u_research_manager", "Research program manager who helps students revise essays and handles home returns",
     ("rebuttal", "correspondence", "writing", "retrospectives", "returns")),
    ("u_seminar_host", "Research seminar organizer who tutors math and looks after household equipment",
     ("scheduling", "repair", "papers", "math", "shopping")),
    ("u_principal_investigator", "ML group leader who mentors young math students and fixes appliances at home",
     ("rebuttal", "correspondence", "repair", "math", "retrospectives")),
    ("u_writing_fellow", "Writing fellow who coordinates a research seminar and manages household orders",
     ("scheduling", "writing", "papers", "shopping", "returns")),
    ("u_ml_collaborator", "ML researcher coordinating multi-team studies and dealing with faulty devices at home",
     ("rebuttal", "scheduling", "repair", "papers", "returns")),
    ("u_school_director", "Exam preparation school director who manages the learning platform and household purchases",
     ("correspondence", "writing", "math", "retrospectives", "shopping")),
    ("u_prototype_lead", "Applied research team lead responsible for maintaining and replacing home equipment",
     ("rebuttal", "repair", "retrospectives", "shopping", "returns")),
    ("u_education_director", "Director of a research partnership who also teaches exam preparation classes",
     ("scheduling", "correspondence", "writing", "papers", "math")),
    ("u_lab_treasurer", "ML researcher handling lab funding correspondence who volunteers in a math club",
     ("rebuttal", "correspondence", "papers", "math", "returns")),
    ("u_delivery_manager", "Engineering delivery manager who tutors writers and maintains home appliances",
     ("scheduling", "writing", "repair", "retrospectives", "shopping")),
    ("u_exam_tutor", "ML doctoral candidate tutoring writing and math who buys and repairs home electronics",
     ("rebuttal", "writing", "repair", "math", "shopping")),
    ("u_consortium_manager", "Technical consortium manager coordinating partners, research reviews and project delivery",
     ("scheduling", "correspondence", "papers", "retrospectives", "returns")),
    ("u_research_mentor", "Research engineering mentor who coordinates collaborations and volunteers as a math tutor",
     ("rebuttal", "scheduling", "papers", "math", "retrospectives")),
    ("u_writing_center_owner", "Writing center owner handling business correspondence and managing equipment at home",
     ("correspondence", "writing", "repair", "shopping", "returns")),
    ("u_outreach_scientist", "ML scientist coordinating outreach meetings who teaches math and buys home equipment",
     ("rebuttal", "scheduling", "math", "shopping", "returns")),
    ("u_technical_editor", "Technical editor who manages research projects, tutors writers and repairs home appliances",
     ("correspondence", "writing", "repair", "papers", "retrospectives")),
)


def _load_activities(raw_sources_dir):
    bases = {
        "rebuttal": rebuttal_research.build_user(raw_sources_dir / "rebuttal_research"),
        "office": office_retro.build_user(raw_sources_dir / "office_retro"),
        "tutor": tutor_exam.build_user(raw_sources_dir / "tutor_exam"),
        "shop": shop_repair.build_user(raw_sources_dir / "shop_repair"),
    }
    remaining = {f"{domain}__{e.ref}": e for domain, base in bases.items() for e in base.episodes}
    histories = {}
    for name, activity in ACTIVITIES.items():
        episodes = []
        for index in activity.episodes:
            ref = f"{activity.domain}__ep_{index:02d}"
            require(ref in remaining, f"{name}: missing or previously assigned episode {ref}")
            episodes.append(remaining.pop(ref).model_copy(update={"ref": ref}))
        histories[name] = activity, episodes
    require(not remaining, f"unassigned source episodes: {', '.join(remaining)}")
    return histories, bases["office"].profile["reference_roles"]


def _compose(histories, reference_roles, uid, role, names, domain=None, context=None):
    activities = [histories[name] for name in names]
    datasets = [d for a, _ in activities for d in a.datasets]
    episodes = [e for _, group in activities for e in group]
    profile = {"role": role, "context": context or " ".join(a.context for a, _ in activities if a.context)}
    if "retrospectives" in names and reference_roles is not None:
        profile["reference_roles"] = reference_roles
    return UnifiedSourceUser(
        schema_version="unified-source-v1", user_id=uid, primary_domain=domain or "_".join(names),
        source_datasets=list(dict.fromkeys(datasets)),
        profile=profile,
        episodes=sorted(episodes, key=lambda e: e.is_noise),
        utterance_pool=[q for a, _ in activities for q in a.requests],
    )


def build_cross_domain_users(raw_sources_dir: Path, *, recombine: bool = False) -> list[UnifiedSourceUser]:
    histories, roles = _load_activities(raw_sources_dir)
    if not recombine:
        return [_compose(histories, roles, uid, role, names, domain, context)
                for uid, domain, role, context, names in TWO_DOMAINS]
    return [_compose(histories, roles, *parts) for parts in COMBINATIONS]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-sources-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--recombine", action="store_true",
                        help="Reuse intact activities across distinct five-activity synthetic profiles")
    args = parser.parse_args(argv)
    for user in build_cross_domain_users(args.raw_sources_dir, recombine=args.recombine):
        save_unified_user(user, args.output_dir / f"{user.user_id}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
