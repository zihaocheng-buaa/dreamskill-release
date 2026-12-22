"""One isolated, synchronous SkillOpt-Sleep night with model calls delegated over stdio."""

from dataclasses import asdict
from hashlib import sha256
import json
import sys

import json_repair
from skillopt_sleep import __version__
from skillopt_sleep.backend import CliBackend, _extract_json
from skillopt_sleep.dream import dream_consolidate
from skillopt_sleep.judges import validate_checks
from skillopt_sleep.llm_miner import _mk_task, make_llm_miner
from skillopt_sleep.mine import assign_splits, dedup_tasks
from skillopt_sleep.types import SessionDigest, TaskRecord


def send(kind: str, **data) -> None:
    """Frame large tool transcripts and replay results independently of line limits."""
    payload = json.dumps([kind, data], allow_nan=False).encode()
    sys.stdout.buffer.write(str(len(payload)).encode() + b"\n" + payload)
    sys.stdout.buffer.flush()


class InvalidEvidence(ValueError):
    """An unusable generation prevents adopting this night's documents."""


class Backend(CliBackend):
    """Keep SDK prompts, caching, replay, grading and optimization under one managed model."""

    name = "dreamskill_eval"

    def __init__(self, model: str) -> None:
        super().__init__(model=model)
        self.evidence = self
        self.evidence_phase = "mine"
        self.role = "sleep_miner"
        self.transcript = ""
        self.source = ""
        self.task_id = ""
        self.response = ""
        self.versions = {}
        self.cache_hits = {}

    def _call(self, prompt: str, *, max_tokens: int = 1024) -> str:
        if self.role == "sleep_miner":
            prompt += "\n# Full public interaction in order, including tool events\n" + self.transcript
        send("request", role=self.role, prompt=prompt)
        raw = None
        while (text := json.loads(sys.stdin.buffer.readline())) is not None:
            raw = text
            try:
                parsed = self._parse(raw)
            except InvalidEvidence as exc:
                print(json.dumps({"rejection": str(exc)}), flush=True)
                continue
            print(json.dumps({"rejection": None}), flush=True)
            self._thread_local.charged_in_call = True
            return parsed
        if self.role == "sleep_miner":
            send("sleep_mine", source=self.source, parse_ok=False, raw_reply=raw)
            raise InvalidEvidence("miner_parse_failed")
        if self.role == "sleep_judge":
            send(
                "sleep_replay", phase=self.evidence_phase, task_id=self.task_id,
                documents=self.versions, response=self.response, valid=False, raw_judge=raw,
                cache_hits=self.cache_hits, hard=None, soft=None,
            )
            raise InvalidEvidence(f"invalid_judge:{self.evidence_phase}:{self.task_id}")
        raise InvalidEvidence("reflection_parse_failed" if self.role == "sleep_reflect" else "invalid_attempt")

    def _parse(self, raw):
        if self.role == "sleep_miner":
            items = json_repair.loads(raw)
            if not isinstance(items, list) or not all(_valid_item(item) for item in items):
                raise InvalidEvidence("miner_parse_failed")
            for index, item in enumerate(items[:3]):
                task = _mk_task(self.digest, item, index)
                if task is not None and task.reference_kind == "rule":
                    errors, _ = validate_checks(task.judge)
                    if errors:
                        raise InvalidEvidence(f"invalid_rule:{task.id}:{errors}")
            return json.dumps(items, ensure_ascii=False)
        if self.role == "sleep_judge":
            parsed = _extract_json(raw, "object")
            score = parsed.get("score") if isinstance(parsed, dict) else None
            if (type(score) not in (float, int) or not 0 <= score <= 1
                    or not isinstance(json_repair.loads(raw), dict)):
                raise InvalidEvidence("invalid_judge")
        if self.role == "sleep_reflect" and not isinstance(_extract_json(raw, "array"), list):
            raise InvalidEvidence("reflection_parse_failed")
        return raw

    def _cached_call(self, key: str, prompt: str, *, max_tokens: int = 1024) -> str:
        self.role = "sleep_" + key.partition(":")[0]
        return super()._cached_call(key, prompt, max_tokens=max_tokens)

    def attempt(self, task: TaskRecord, skill: str, memory: str, sample_id: int = 0) -> str:
        self.task_id = task.id
        self.cache_hits = {}
        self.versions = {
            "skill": sha256(skill.encode()).hexdigest(),
            "memory": sha256(memory.encode()).hexdigest(),
        }
        self.response = super().attempt(task, skill, memory, sample_id=sample_id)
        return self.response

    def reflect(self, failures, successes, skill, memory, **options):
        self.role = "sleep_reflect"
        return super().reflect(failures, successes, skill, memory, **options)

    def log(self, stage: str, event: str, **data) -> None:
        """Project SDK evidence into the runner's journal without SDK cost estimates."""
        if event == "model_call":
            self.cache_hits[data["kind"]] = data["cache_hit"]
        elif event == "result":
            send(
                "sleep_replay", phase=data["phase"], task_id=data["task_id"], split=data["split"],
                documents=self.versions, response=self.response, cache_hits=self.cache_hits,
                valid=True, hard=data["hard"], soft=data["soft"], why=data["why"],
            )
        elif event == "exchange":
            send(
                "sleep_reflect", target=data["target"], attempt=data["attempt"],
                prompt=data["prompt"], raw_reply=data["raw_reply"],
            )
        elif event == "trial":
            send("sleep_trial", **data)


def _valid_item(item: object) -> bool:
    return (
        isinstance(item, dict)
        and isinstance(item.get("intent"), str) and bool(item["intent"].strip())
        and isinstance(item.get("satisfied", False), bool)
        and isinstance(item.get("rubric"), (str, type(None)))
        and isinstance(item.get("checks"), (list, type(None)))
        and all(isinstance(c, dict) and isinstance(c.get("op"), str) for c in item.get("checks") or [])
    )


def mine_sessions(backend: Backend, sessions: list[dict]) -> list[TaskRecord]:
    """Mine one digest per public conversation, retaining every SDK source reference."""
    miner = make_llm_miner(backend)
    tasks = []
    failed = 0
    for row in sessions:
        events = row["events"]
        users = [e["content"] for e in events if e["kind"] == "user"]
        answers = [e["content"] for e in events if e["kind"] == "assistant"]
        backend.source = row["source"]
        backend.transcript = json.dumps(events, ensure_ascii=False)
        backend.digest = SessionDigest(
            session_id=backend.source, project="personal", user_prompts=users, assistant_finals=answers,
            tools_used=[e["name"] for e in events if e["kind"] == "tool_call"],
            n_user_turns=len(users), n_assistant_turns=len(answers),
        )
        try:
            mined = miner([backend.digest])
        except InvalidEvidence:
            failed += 1
            continue
        send("sleep_mine", source=backend.source, parse_ok=True, tasks=[t.to_dict() for t in mined])
        tasks.extend(mined)
    if failed == len(sessions):
        raise InvalidEvidence("miner_parse_failed")
    return dedup_tasks(tasks)


def cycle(sessions: list[dict], model: str, edit_budget: int, max_tasks: int) -> dict:
    """Run paired selection once, before the first independent conversation."""
    backend = Backend(model)
    pool = mine_sessions(backend, sessions)
    excluded = set()
    for task in pool:
        if task.reference_kind == "rule":
            if any(check["op"] == "tool_called" for check in task.judge["checks"]):
                excluded.add(task.id)
    eligible = [task for task in pool if task.id not in excluded]
    tasks = assign_splits(eligible[:max_tasks])
    send(
        "sleep_split", max_tasks=max_tasks, eligible=len(eligible), tasks=[task.to_dict() for task in tasks],
        requires_tool_execution=sorted(excluded),
    )
    if not tasks:
        return {"accepted": False, "reason": "no_tasks_mined" if not pool else "no_text_replay"}
    if {task.split for task in tasks} != {"train", "val"}:
        return {"accepted": False, "reason": "insufficient_tasks"}
    result = dream_consolidate(
        backend, tasks, "", "", edit_budget=edit_budget, gate_mode="on",
        gate_metric="mixed", gate_mixed_weight=0.5, evolve_skill=True, evolve_memory=True,
    )
    return {
        "accepted": result.accepted,
        "reason": result.gate_action if result.accepted or result.holdout_leaked else "no_improvement",
        "skill": result.new_skill, "memory": result.new_memory,
        "baseline_score": result.baseline_score, "candidate_score": result.candidate_score,
        "gate_action": result.gate_action, "gate_trials": result.gate_trials,
        "holdout_leaked": result.holdout_leaked,
        "applied_edits": [asdict(edit) for edit in result.applied_edits],
        "rejected_edits": [asdict(edit) for edit in result.rejected_edits],
        "unmatched_edits": [asdict(edit) for edit in result.unmatched_edits],
    }


if __name__ == "__main__":
    if __version__ != "0.2.0":
        raise RuntimeError("SkillOpt-Sleep 0.2.0 is required")
    try:
        outcome = cycle(**json.loads(sys.stdin.buffer.readline()))
    except InvalidEvidence as exc:
        outcome = {"accepted": False, "reason": str(exc)}
    send("result", **outcome)
