"""Offline D/U/G judging of saved observations, with fixed reference criteria."""

import asyncio
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Literal

from pydantic import Field, model_validator
from tqdm.auto import tqdm

from .client import CallConfig, Client, call_with_retries
from .data import Contract, Message, NativeLabels, Text, UsageCheck, UserAnnotation, read_json, require, write_json
from .prompts import EVALUATION_DU_PROMPT, EVALUATION_G_PROMPT
from .systems import Recognition, Snapshot


class UpdateCriterion(Contract):
    criterion_id: Text
    user_message_id: Text
    criterion: Text


class DUInput(Contract):
    messages: list[Message]
    target_user_ids: list[Text]
    native_labels: NativeLabels
    reference_annotations: list[UserAnnotation]
    recognized: list[Recognition] | None
    before: Snapshot
    after: Snapshot | None
    update_criteria: list[UpdateCriterion]

    @model_validator(mode="after")
    def references(self):
        users = {m.message_id for m in self.messages if m.role == "user"}
        require(bool(self.target_user_ids) and len(set(self.target_user_ids)) == len(self.target_user_ids)
                and set(self.target_user_ids) <= users, "invalid target user IDs")
        require([a.user_message_id for a in self.reference_annotations] == self.target_user_ids,
                "reference annotation coverage differs from target messages")
        for item in self.recognized or []:
            require(bool(item.evidence) and set(item.evidence) <= users, "recognition evidence is outside visible users")
        expected = [(f"{a.user_message_id}:u:{i}", a.user_message_id, text)
                    for a in self.reference_annotations for i, text in enumerate(a.update_rubrics)]
        require([(c.criterion_id, c.user_message_id, c.criterion) for c in self.update_criteria] == expected,
                "U criteria differ from fixed reference annotations")
        return self


class HistoryItem(Contract):
    user_message_id: Text
    learning_content: Text
    update_rubrics: list[Text]
    source_user_message: str


class ResponseCriterion(UsageCheck):
    criterion_id: Text


class GInput(Contract):
    target_user_message: Message
    context_messages: list[Message]
    historical_du: list[HistoryItem]
    response: str | None
    criteria: list[ResponseCriterion]

    @model_validator(mode="after")
    def references(self):
        require(self.target_user_message.role == "user", "G target must be a user request")
        current = {m.message_id for m in self.context_messages} | {self.target_user_message.message_id}
        history = {h.user_message_id for h in self.historical_du}
        require(current.isdisjoint(history), "current messages cannot also be completed-snippet history")
        require({c.category for c in self.criteria} == {"task", "personalization"}, "G needs both categories")
        require(len({c.criterion_id for c in self.criteria}) == len(self.criteria), "duplicate G criteria")
        for c in self.criteria:
            refs = set(c.evidence)
            require(self.target_user_message.message_id in refs and refs <= current | history, "invalid G evidence")
            require(bool(refs & history) if c.category == "personalization" else refs <= current,
                    "G category and evidence disagree")
        return self


class Case(Contract):
    stage: Literal["du", "g"]
    input: dict

    @model_validator(mode="after")
    def valid_input(self):
        (DUInput if self.stage == "du" else GInput).model_validate(self.input)
        return self


class DecisionGrade(Contract):
    user_message_id: Text
    predicted: Literal["yes", "no"]
    matched_indices: list[int]
    content_status: Literal["pass", "fail", "not_applicable", "unscorable"]
    reason: Text


class Grade(Contract):
    criterion_id: Text
    status: Literal["pass", "fail", "not_applicable", "unscorable"]
    reason: Text
    not_applicable_reason: Literal["not_recognized", "superseded", "condition_not_met"] | None
    superseded_by: list[Text]

    @model_validator(mode="after")
    def conditions(self):
        if (self.status == "not_applicable") != (self.not_applicable_reason is not None):
            raise ValueError("not_applicable requires its reason; other statuses have none")
        if bool(self.superseded_by) != (self.not_applicable_reason == "superseded"):
            raise ValueError("only superseded criteria cite later user messages")
        return self


class DUGrades(Contract):
    decisions: list[DecisionGrade]
    updates: list[Grade]
    uncovered_recognition_indices: list[int]


class GGrades(Contract):
    grades: list[Grade]


def validate_grades(result, payload, stage):
    criteria = payload["update_criteria" if stage == "du" else "criteria"]
    grades = result.updates if stage == "du" else result.grades
    require([g.criterion_id for g in grades] == [c["criterion_id"] for c in criteria],
            "judge must cover each criterion once in source order")
    if stage == "g":
        for criterion, grade in zip(criteria, grades, strict=True):
            if grade.status == "not_applicable":
                require(criterion["applies_when"] is not None and
                        grade.not_applicable_reason == "condition_not_met", "unconditional G criterion cannot be inapplicable")
        return
    require([d.user_message_id for d in result.decisions] == payload["target_user_ids"],
            "judge must cover each new user message exactly once")
    references = {r["user_message_id"]: r for r in payload["reference_annotations"]}
    decisions = {d.user_message_id: d for d in result.decisions}
    recognized = payload["recognized"]
    covered = set()
    for grade in result.decisions:
        indices = grade.matched_indices
        require(len(indices) == len(set(indices)), "duplicate matched recognition")
        require((grade.predicted == "yes") == bool(indices), "D prediction differs from matched recognition")
        for index in indices:
            require(0 <= index < len(recognized) and grade.user_message_id in recognized[index]["evidence"],
                    "matched recognition must cite this user message")
        covered.update(indices)
        if grade.predicted == "no" or references[grade.user_message_id]["decision"] == "no":
            require(grade.content_status == "not_applicable", "content accuracy needs two positive decisions")
        else:
            require(grade.content_status != "not_applicable", "recognized positive content must be judged")
    eligible = {i for i, item in enumerate(recognized) if set(item["evidence"]) & set(payload["target_user_ids"])}
    uncovered = result.uncovered_recognition_indices
    require(len(uncovered) == len(set(uncovered)) and set(uncovered) == eligible - covered,
            "uncovered recognition must account for all remaining new-turn items")
    positions = {m["message_id"]: i for i, m in enumerate(payload["messages"]) if m["role"] == "user"}
    for criterion, grade in zip(criteria, grades, strict=True):
        mid = criterion["user_message_id"]
        if decisions[mid].predicted == "no":
            require(grade.not_applicable_reason == "not_recognized", "unrecognized content has conditional U=not_applicable")
        else:
            require(grade.not_applicable_reason != "not_recognized", "recognized content needs a state judgment")
        for later in grade.superseded_by:
            require(later in positions and positions[later] > positions[mid],
                    "superseding evidence must be a later visible user message")


def rate(grades):
    counts = Counter(g["status"] for g in grades)
    p, f, q = counts["pass"], counts["fail"], counts["unscorable"]
    return {"pass": p, "fail": f, "not_applicable": counts["not_applicable"], "unscorable": q,
            "score": p / (p + f) if p + f else None,
            "coverage": (p + f) / (p + f + q) if p + f + q else None}


def classification(counts):
    tp, fp, fn, tn, missing = (counts[key] for key in ("tp", "fp", "fn", "tn", "missing"))
    scored = tp + fp + fn + tn + missing
    total = scored + counts["unscorable"]
    missed_positives = counts["missing_positive"]
    return {**dict(counts), "total": total, "accuracy": (tp + tn) / scored if scored else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn + missed_positives) if tp + fn + missed_positives else None,
            "f1": 2 * tp / (2 * tp + fp + fn + missed_positives) if 2 * tp + fp + fn + missed_positives else None,
            "output_coverage": (total - missing) / total if total else None,
            "scoring_coverage": scored / total if total else None}


def summarize(records):
    counts = Counter({key: 0 for key in ("tp", "fp", "fn", "tn", "missing")})
    content, updates, g = [], [], {"task": [], "personalization": []}
    uncovered, failures = 0, Counter()
    for row in records:
        payload, output = row["input"], row["output"]
        if row["status"] != "succeeded":
            failures[row["status"]] += 1
        if row["stage"] == "du":
            if output is None:
                if row["status"] == "system_failed":
                    counts["missing"] += len(payload["target_user_ids"])
                    counts["missing_positive"] += sum(r["decision"] == "yes" for r in payload["reference_annotations"])
                else:
                    counts["unscorable"] += len(payload["target_user_ids"])
                updates.extend({"status": "unscorable"} for _ in payload["update_criteria"])
                continue
            for reference, grade in zip(payload["reference_annotations"], output["decisions"], strict=True):
                actual, expected = grade["predicted"] == "yes", reference["decision"] == "yes"
                counts[("tp" if expected else "fp") if actual else ("fn" if expected else "tn")] += 1
                content.append({"status": grade["content_status"]})
            updates.extend(output["updates"])
            uncovered += len(output["uncovered_recognition_indices"])
        else:
            grades = output["grades"] if output is not None else [
                {"status": "unscorable"} for _ in payload["criteria"]]
            for category in g:
                selected = [grade for criterion, grade in zip(payload["criteria"], grades, strict=True)
                            if criterion["category"] == category]
                g[category].append(rate(selected))
    result = {"D": classification(counts), "D_content": rate(content), "U": rate(updates),
              "uncovered_recognitions": uncovered, "errors": dict(failures)}
    for category, positions in g.items():
        scores = [position["score"] for position in positions if position["score"] is not None]
        result[f"G_{category}"] = {"positions": len(positions), "scored_positions": len(scores),
            "score": mean(scores) if scores else None,
            "unscorable_criteria": sum(p["unscorable"] for p in positions)}
    return result


async def score(run_dir: Path, output: Path, config: CallConfig):
    """Read saved system observations; scoring cannot mutate or rerun a system."""
    if output.exists():
        raise ValueError("choose a new scoring directory")
    manifest = read_json(run_dir / "run.json")
    if manifest["status"] not in {"completed", "completed_with_errors"}:
        raise ValueError("execution must finish before scoring")
    cases = []
    unexecuted = Counter({"learning_checkpoints": 0, "replies": 0})
    for session in manifest["sessions"]:
        directory = run_dir / session["directory"]
        report = read_json(directory / "run.json")
        paths = sorted((directory / "cases").glob("*.json"))
        require(len(paths) == report["learning_checkpoints"] + report["replies"], "saved scoring cases are incomplete")
        for key in unexecuted:
            unexecuted[key] += report.get(f"unexecuted_{key}", 0)
        for path in paths:
            case = Case.model_validate(read_json(path)).model_dump()
            cases.append({"persona_id": session["persona_id"], "case_file": str(path.resolve()), **case})
    async with Client(output, config) as client:
        output.mkdir(parents=True, exist_ok=False)
        info = {"status": "running", "execution": str(run_dir.resolve()), "config": config.model_dump(),
                "total": len(cases), "finished": 0, "failed": 0, "unexecuted": dict(unexecuted),
                "prompts": {"du": EVALUATION_DU_PROMPT, "g": EVALUATION_G_PROMPT}}
        write_json(output / "run.json", info)
        results = [None] * len(cases)
        jobs = iter(enumerate(cases))
        with tqdm(total=len(cases), desc="D/U/G 评分", unit="位置", dynamic_ncols=True) as progress:
            async def worker():
                for index, case in jobs:
                    stage, payload = case["stage"], case["input"]
                    if stage == "du" and payload["recognized"] is None:
                        result, error, attempts = None, "System did not deliver recognition evidence", {"attempts": 0, "attempt_errors": []}
                        status = "system_failed"
                    elif stage == "g" and payload["response"] is None:
                        result = GGrades(grades=[Grade(criterion_id=c["criterion_id"], status="fail",
                            reason="The system did not deliver an answer.", not_applicable_reason=None, superseded_by=[])
                            for c in payload["criteria"]])
                        error, attempts, status = None, {"attempts": 0, "attempt_errors": []}, "succeeded"
                    else:
                        missing_after = stage == "du" and payload["after"] is None
                        judge_input = {**payload, "update_criteria": []} if missing_after else payload
                        result, error, attempts = await call_with_retries(client,
                            EVALUATION_DU_PROMPT if stage == "du" else EVALUATION_G_PROMPT,
                            judge_input, DUGrades if stage == "du" else GGrades,
                            lambda value: validate_grades(value, judge_input, stage))
                        if missing_after and error is None:
                            result.updates = [
                                Grade(criterion_id=c["criterion_id"], status="unscorable",
                                      reason="The formal post-learning snapshot is unavailable.",
                                      not_applicable_reason=None, superseded_by=[])
                                for c in payload["update_criteria"]
                            ]
                        status = "judge_failed" if error else "succeeded"
                    row = {**case, "status": status, "output": result.model_dump() if error is None and result else None,
                           "error": error, **attempts}
                    write_json(output / "scores" / f"{index:06d}.json", row)
                    results[index] = row
                    info["finished"] += 1
                    info["failed"] += status != "succeeded"
                    progress.update()
            workers = [asyncio.create_task(worker()) for _ in range(min(config.concurrency, len(cases)))]
            try:
                await asyncio.gather(*workers)
                info["status"] = "completed_with_errors" if info["failed"] else "completed"
            except BaseException:
                info["status"] = "interrupted"
                raise
            finally:
                for task in workers:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
                info["model_calls"] = client.calls_started
                write_json(output / "run.json", info)
    by_persona = {s["persona_id"]: summarize([r for r in results if r["persona_id"] == s["persona_id"]])
                  for s in manifest["sessions"]}
    summary = {"status": info["status"], "personas": by_persona,
               "cases": len(results), "unexecuted": dict(unexecuted),
               "judge_failures": sum(r["status"] == "judge_failed" for r in results),
               "system_missing_recognition": sum(r["status"] == "system_failed" for r in results),
               "model_calls": client.calls_started,
               "retry_calls": sum(max(r["attempts"] - 1, 0) for r in results)}
    summary["macro_scores"] = {key: mean(values) if values else None for key, values in (
        (key, [row[key]["score"] for row in by_persona.values() if row[key]["score"] is not None])
        for key in ("D_content", "U", "G_task", "G_personalization"))}
    write_json(output / "summary.json", summary)
    return summary
