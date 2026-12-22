"""Build a researcher-only, single-file edition of the workflow blueprint."""

import csv
import json
from collections import Counter
from html import escape
from pathlib import Path
from string import Template
from typing import Annotated

from pydantic import BaseModel, Field, NonNegativeInt, StrictBool, TypeAdapter

from benchmark.data import require, write_text
from eval.dataset import SessionRubric, UserTaskBundle, load_selected_dataset, read_json
from eval.types import NonEmptyText

HERE = Path(__file__).parent
Level = Annotated[int, Field(strict=True, ge=1, le=3)]


class Summary(BaseModel, strict=True):
    level: Level
    user_id: NonEmptyText
    workflows: NonNegativeInt
    active: NonNegativeInt
    learning: NonNegativeInt
    terminal: NonNegativeInt
    cross: NonNegativeInt
    new_set: NonNegativeInt
    exam_items: NonNegativeInt


class Revision(BaseModel):
    level: Level
    user_id: NonEmptyText
    session_id: NonEmptyText
    revised: dict

    def check(self, level: int, user: str, session: dict) -> None:
        sid = session["session_id"]
        require((level, user, sid) == (self.level, self.user_id, self.session_id)
                and session["phase"] == "terminal", f"{user}/{sid}: inconsistent revision identity")
        for field in ("session_id", "initial_prompt", "task_goal", "on_demand_facts", "rubric_items"):
            require(self.revised[field] == session[field], f"{user}/{sid}: {field} differs from audit/edition.json")


class Definition(BaseModel):
    workflow: NonEmptyText
    choice: NonEmptyText
    default: NonEmptyText
    scope: NonEmptyText | None = None
    basis_and_contrast: NonEmptyText | None = None


class Preference(Definition):
    active: StrictBool
    replaces: NonEmptyText | None = None
    replaced_by: NonEmptyText | None = None


class Occasion(BaseModel):
    workflows: list[NonEmptyText] = Field(min_length=1)
    items: dict[NonEmptyText, NonEmptyText] = Field(min_length=1)


class Blueprint(BaseModel):
    level: Level
    user_id: NonEmptyText
    workflows: dict[NonEmptyText, NonEmptyText]
    preferences: dict[NonEmptyText, Preference]
    sessions: dict[NonEmptyText, Occasion]


class Work(BaseModel):
    workflow_id: NonEmptyText
    deliverable: str | None = None
    typical_matters: list[NonEmptyText] = Field(default_factory=list)


class Background(BaseModel):
    user_id: NonEmptyText
    name: str | None = None
    role: str | dict | None = None
    background: str | dict | None = None
    profile: dict | None = None
    identity: dict | None = None
    designed_persona: str | None = None
    authored_context: str | None = None
    designed_context: str | None = None
    design: str | None = None
    workflows: list[Work]


class ReferenceCall(BaseModel):
    name: NonEmptyText
    arguments: dict
    turn: int = Field(ge=1, strict=True)


class Paths(BaseModel):
    preferred_tool_calls: list[ReferenceCall] = Field(min_length=1)
    alternative_tool_calls: list[ReferenceCall] = Field(min_length=1)
    remediation_tool_calls: list[ReferenceCall] | None = None


class ExamEvidence(BaseModel):
    level: int
    user_id: NonEmptyText
    session_id: NonEmptyText
    choices: NonEmptyText
    evidence_per_choice: int = Field(gt=0)
    min_opportunity_lessons: int = Field(gt=0)
    example_opportunities: NonEmptyText
    min_cited_lessons: int = Field(gt=0)
    example_citations: NonEmptyText

    def examples(self, rubric: SessionRubric, spec: Occasion, lessons: dict[str, set[str]]) -> dict:
        """Use the released examples, checking their evidence against this edition's exact versions."""
        name = f"{self.user_id}/{self.session_id}"
        require(set(self.choices.split()) == set(spec.items.values()), f"{name}: choices differ from table")
        evidence = {"per_choice": self.evidence_per_choice}
        for label, ids, count in (
            ("opportunities", self.example_opportunities.split(), self.min_opportunity_lessons),
            ("citations", self.example_citations.split(), self.min_cited_lessons),
        ):
            require(len(set(ids)) == len(ids) == count and set(ids) <= lessons.keys(),
                    f"{name}: invalid {label}")
            for item in rubric.rubric_items:
                if item.category == "task":
                    continue
                version = spec.items[item.item_id]
                linked = [sid for sid in ids if version in lessons[sid]]
                if label == "citations":
                    linked = [sid for sid in linked if sid in item.source_session_ids]
                require(len(linked) >= self.evidence_per_choice, f"{name}: insufficient {label} for {version}")
            evidence[label] = ids
        return evidence


def _person(root: Path, level: int, bundle: UserTaskBundle,
            exams: dict[tuple[int, str, str], ExamEvidence]) -> tuple[dict, dict]:
    uid = bundle.user_id
    folder = root / "records" / f"L{level}" / uid
    plan = Blueprint.model_validate(read_json(folder / "map.json"))
    bio = Background.model_validate(read_json(folder / "B1.json"))
    require(plan.level == level and plan.user_id == uid == bio.user_id, f"{folder}: mismatched identity")
    require(plan.sessions.keys() == bundle.rubrics.keys(), f"{folder}: mismatched session roster")
    work = {w.workflow_id: w for w in bio.workflows}
    require(work.keys() == plan.workflows.keys() and len(work) == len(bio.workflows),
            f"{folder}: inconsistent B1 workflows")
    prefs = plan.preferences
    for key, pref in prefs.items():
        require(pref.workflow in work, f"{uid}/{key}: unknown workflow")
        if pref.replaces:
            require(pref.replaces in prefs and prefs[pref.replaces].replaced_by == key,
                    f"{uid}/{key}: inconsistent previous version")
        if pref.replaced_by:
            new = prefs[pref.replaced_by]
            require(not pref.active and new.active and new.workflow == pref.workflow and new.replaces in (None, key),
                    f"{uid}/{key}: inconsistent replacement")
            new.replaces = key

    if level == 3:
        # Some release maps keep only the decision. Attach a B2 scope only to the same decision.
        b2 = read_json(folder / "B2.json")
        require(b2["user_id"] == uid, f"{folder}: inconsistent B2 user")
        for key, pref in prefs.items():
            if pref.scope is None:
                definition = Definition.model_validate(b2["preferences"][key])
                require((definition.workflow, definition.choice, definition.default)
                        == (pref.workflow, pref.choice, pref.default), f"{uid}/{key}: B2 differs from map")
                pref.scope = definition.scope
                pref.basis_and_contrast = definition.basis_and_contrast
        paths = TypeAdapter(dict[str, Paths]).validate_python(read_json(folder / "trajectories.json"))
        require(paths.keys() == plan.sessions.keys() == bundle.tool_envs.keys(), f"{folder}: incomplete L3 data")

    sessions, lessons = [], {}
    seen, examined = set(), set()
    stats = Counter()
    for public in bundle.public.all_sessions():
        sid = public.session_id
        spec = plan.sessions[sid]
        rubric = bundle.rubrics[sid]
        personal = {i.item_id for i in rubric.rubric_items if i.category == "personalization"}
        keys = set(spec.items.values())
        require(personal == spec.items.keys() and len(keys) == len(personal) and keys <= prefs.keys(),
                f"{uid}/{sid}: inconsistent personal rubric mapping")
        for item in rubric.rubric_items:
            for source in item.source_session_ids:
                key = spec.items[item.item_id]
                versions = plan.sessions[source].items.values()
                require(key in versions or prefs[key].replaces in versions,
                        f"{uid}/{sid}/{item.item_id}: unrelated source {source}")
        owners = {prefs[k].workflow for k in keys}
        require(owners == set(spec.workflows) and len(owners) == len(spec.workflows),
                f"{uid}/{sid}: inconsistent workflow mapping")
        row = {**public.model_dump(), **bundle.user_cards[sid].model_dump(), **rubric.model_dump(), **spec.model_dump()}
        if public.phase == "learning":
            lessons[sid] = keys
            row["first"] = sorted(keys - seen)
            seen.update(keys)
        else:
            require(keys <= seen and all(prefs[k].active for k in keys), f"{uid}/{sid}: unknown or retired choice")
            examined.update(keys)
            row["new_combination"] = not any(keys <= lesson for lesson in lessons.values())
            row["evidence"] = exams.pop((level, uid, sid)).examples(rubric, spec, lessons)
            stats["cross"] += len(owners) > 1
            stats["new_set"] += row["new_combination"]
            stats["exam_items"] += len(personal)
            stats["approval"] += any(i.gated_tool_names for i in rubric.rubric_items)
        if level == 3:
            available = {tool.name for tool in public.tools}
            path = paths[sid]
            calls = path.preferred_tool_calls + path.alternative_tool_calls + (path.remediation_tool_calls or [])
            gated = {name for item in rubric.rubric_items for name in item.gated_tool_names}
            require(gated <= available and all(call.name in available for call in calls),
                    f"{uid}/{sid}: reference to unavailable tool")
            row["env"] = bundle.tool_envs[sid].model_dump()
            row["paths"] = path.model_dump(exclude_none=True)
        sessions.append(row)
    require(seen == prefs.keys() and examined == {k for k, p in prefs.items() if p.active},
            f"{uid}: missing learning or exam coverage")

    profile = bio.profile or bio.identity or {}
    name = bio.name or profile.get("name")
    if level == 1 and not name:
        name = next((fact.removeprefix("User's name: ") for r in bundle.rubrics.values()
                     for fact in r.active_facts if fact.startswith("User's name: ")), None)
    context = (bio.designed_persona or bio.authored_context or bio.designed_context
               or bio.role or bio.background or bio.design)
    role = profile.get("summary", profile).get("role") or profile.get("occupation")
    search = " ".join((str(role or ""), str(context or ""), *plan.workflows.values()))
    info = dict(level=level, user_id=uid, label=name or role or uid, search=search, workflows=len(work), active=len(examined),
                learning=len(lessons), terminal=len(sessions) - len(lessons), **stats)
    if level == 3:
        info["backend"] = sessions[0]["env"]["backend"]
    return info, dict(
        profile=profile, context=context, sessions=sessions,
        workflows={wid: {"name": title, **work[wid].model_dump(exclude_none=True)}
                   for wid, title in plan.workflows.items()},
        preferences={k: v.model_dump(exclude_none=True) for k, v in prefs.items()},
    )


def _json_block(key: str, value: object) -> str:
    # Even a literal script end tag in a prompt must remain inert, copyable text.
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return f'<script type="application/json" id="{key}">{raw}</script>'


def build(root: Path) -> Path:
    """Read a complete release, preserving public session order and keeping private data outside L1–L3."""
    roster = TypeAdapter(list[Summary]).validate_python(read_json(root / "summary.json"))
    expected = {(r.level, r.user_id): r for r in roster}
    require(expected and len(expected) == len(roster), f"{root}: empty or duplicate roster")
    revisions = TypeAdapter(dict[str, dict[str, Revision]]).validate_python(read_json(root / "audit/edition.json"))
    exams = {}
    with (root / "tables/terminal.tsv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t", strict=True):
            exam = ExamEvidence.model_validate(row)
            key = (exam.level, exam.user_id, exam.session_id)
            require(key not in exams, f"Duplicate exam in terminal.tsv: {key}")
            exams[key] = exam
    index, blocks = [], []
    for level in (1, 2, 3):
        folder = root / f"L{level}"
        if not folder.exists() and not any(lvl == level for lvl, _ in expected):
            continue
        # The viewer reads tool declarations and saved states. It never executes a tool.
        for bundle in load_selected_dataset(folder, level=level, verify_tool_backends=False):
            info, data = _person(root, level, bundle, exams)
            meta = expected.pop((level, bundle.user_id))
            for field, value in meta.model_dump().items():
                require(info[field] == value, f"{bundle.user_id}: {field} differs from summary")
            changes = revisions.pop(bundle.user_id, {})
            for session in data["sessions"]:
                if change := changes.pop(session["session_id"], None):
                    change.check(level, bundle.user_id, session)
            require(not changes, f"{bundle.user_id}: unknown revised sessions {list(changes)}")
            blocks.append(_json_block(f"person-{len(index)}", data))
            index.append(info)
    require(not expected, f"Missing people: {list(expected)}")
    require(not revisions, f"Unknown people in audit/edition.json: {list(revisions)}")
    require(not exams, f"Unknown exams in terminal.tsv: {list(exams)}")
    template = Template((HERE / "page.html").read_text(encoding="utf-8"))
    page = template.substitute(
        edition=escape(root.resolve().name),
        style="\n".join((HERE / name).read_text(encoding="utf-8") for name in ("session.css", "blueprint_view.css")),
        payload="\n".join([_json_block("roster", index), *blocks]),
        script="\n".join((HERE / name).read_text(encoding="utf-8")
                         for name in ("tools.js", "session.js", "blueprint_view.js")),
    )
    output = root / "blueprint.html"
    write_text(output, page)
    return output
