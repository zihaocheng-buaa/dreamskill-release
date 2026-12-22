"""Read a relocated experiment and pool its sealed online judgments without regrading."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from eval.dataset import loads_strict, read_json
from eval.recorder import load_saved_run, safe_filename_component
from eval.scoring import SessionScoreRecord
from eval.scoring_report import _aggregate_phase

from .experiment import RunResult
from .models import summarize_calls

Row = dict[str, Any]


@dataclass(frozen=True)
class Report:
    """Offline summary and local session evidence for a scheduled experiment."""

    run_dir: Path
    status: str
    ok: bool
    _summary: Row

    def to_dict(self) -> Row:
        """Return the JSON summary, including denominators, coverage, costs and session locations."""
        return deepcopy(self._summary)

    @classmethod
    def open(cls, run: str | Path | RunResult) -> Self:
        """Read a runner directory or RunResult, including failed and cancelled runs."""
        root = (run.run_dir if isinstance(run, RunResult) else Path(run)).resolve()
        manifest = read_json(root / "run.json")
        if not isinstance(manifest, dict) or manifest.get("format_version") != "dreamskill-experiment-v1":
            raise ValueError(f"expected a dreamskill-experiment-v1 run in {root}")
        cases = {(c["level"], c["user_id"]): c for c in manifest["plan"]["cases"]}
        rows = []
        by_method: dict[str, list[_Trajectory]] = {}
        for source in manifest["trajectories"]:
            case = cases[source["level"], source["user_id"]]
            trajectory = _Trajectory.read(root, source, case)
            rows.append(trajectory)
            by_method.setdefault(source["method"], []).append(trajectory)

        totals = _breakdown(rows)
        status = manifest["status"]
        ok = status == "completed" and all(r.summary["status"] == "completed" for r in rows)
        for phase in ("learning", "terminal"):
            counts = totals["overall"][phase]
            ok = ok and counts["planned"] == counts["completed"] == counts["turn1_scored"] == counts["final_scored"]
        summary = {
            "run_id": manifest["run_id"], "run_dir": str(root), "status": status, "ok": ok,
            "first": manifest["first"], "inspection": manifest["inspection"],
            "methods": {name: _breakdown(group) for name, group in by_method.items()},
            "trajectories": [r.summary for r in rows], **totals,
        }
        return cls(root, status, ok, summary)

    def session(self, method: str, level: int, user: str, session: str, repeat: int = 1) -> Row:
        """Return one scheduled session's private evidence, or raise ValueError if unscheduled."""
        for row in self._summary["trajectories"]:
            if (row["method"], row["level"], row["user_id"], row["repeat"]) != (method, level, user, repeat):
                continue
            for item in row["sessions"]:
                if item["session_id"] != session:
                    continue
                paths = {**row["paths"], "record": item["record_path"], "score": item["score_path"]}
                record = read_json(self.run_dir / paths["record"]) if paths["record"] else None
                if item["status"] == "interrupted":
                    record = next(r for r in record["incomplete_sessions"] if r["session_id"] == session)
                evidence = {}
                for name in ("calls", "decisions", "events", "versions"):
                    evidence[name] = [
                        entry for entry in _journal(self.run_dir / paths[name]) if entry["session_id"] == session
                    ] if paths[name] else []
                return {
                    "run_id": self._summary["run_id"], "run_status": self.status, "ok": self.ok,
                    "method": method, "level": level, "user_id": user, "repeat": repeat,
                    "trajectory_status": row["status"], "errors": deepcopy(row["errors"]),
                    **item, "paths": paths, "record": record,
                    "score": read_json(self.run_dir / paths["score"]) if paths["score"] else None,
                    **evidence, "costs": summarize_calls(evidence["calls"]),
                    "embeddings": _embeddings(_encoding_events(evidence["decisions"])),
                }
        raise ValueError(f"session not scheduled: {method} L{level} {user} {session} repeat {repeat}")


def _journal(path: Path) -> Iterator[Row]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield loads_strict(line)


def _costs(calls: list[Row]) -> Row:
    environment = [call for call in calls if call["bucket"] == "environment"]
    return {
        "costs": summarize_calls(calls),
        "environment_by_phase": {
            phase: summarize_calls(call for call in environment if call["phase"] == phase)["environment"]
            for phase in ("learning", "terminal")
        },
    }


def _encoding_events(decisions: Iterable[Row]) -> list[Row]:
    events = []
    for entry in decisions:
        decision = entry["data"]
        kind = decision["kind"]
        if kind not in ("a_mem_embedding", "mem0_embedding", "autoskill_embedding"):
            continue
        data = decision["data"]
        events.append({
            "phase": entry["phase"], "inputs": data["inputs"] if kind == "autoskill_embedding" else 1,
            "latency_ms": data.get("latency_ms"), "input_tokens": data.get("input_tokens"),
        })
    return events


def _embeddings(events: list[Row]) -> Row:
    result = {}
    for phase in ("learning", "terminal", "total"):
        rows = events if phase == "total" else [e for e in events if e["phase"] == phase]
        latency = [e["latency_ms"] for e in rows if e["latency_ms"] is not None]
        tokens = [e["input_tokens"] for e in rows if e["input_tokens"] is not None]
        result[phase] = {
            "events": len(rows), "inputs": sum(e["inputs"] for e in rows),
            "latency_ms": sum(latency) if latency else None, "missing_latency_events": len(rows) - len(latency),
            "input_tokens": sum(tokens) if tokens else None, "missing_token_events": len(rows) - len(tokens),
        }
    return result


@dataclass
class _Trajectory:
    summary: Row
    scores: list[SessionScoreRecord]
    calls: list[Row]
    encodings: list[Row]

    @classmethod
    def read(cls, root: Path, row: Row, case: Row) -> Self:
        directory = Path(row["directory"])
        environment = directory / "environment"
        if not (root / environment / "run.json").is_file() and (root / directory / "learning/run.json").is_file():
            environment = directory / "learning"
        files = {name: directory / f"{name}.jsonl" for name in ("calls", "events", "decisions", "versions")}
        files.update(manifest=Path("run.json"), environment=environment / "run.json",
                     report=environment / "report/report.json")
        paths = {key: str(path) if (root / path).is_file() else None for key, path in files.items()}
        calls = []
        if paths["calls"]:
            for call in _journal(root / files["calls"]):
                del call["request"], call["response"]
                calls.append(call)
        elif paths["environment"]:
            raise ValueError(f"missing call journal in {directory}")

        records = {}
        interrupted = {}
        scores = {}
        user = row["user_id"]
        if paths["environment"] and read_json(root / paths["environment"])["closed_at"] is not None:
            archive, saved = load_saved_run(root / environment)
            if archive.judge_config is not None or (paths["report"] and read_json(root / paths["report"])["judge_config"]):
                raise ValueError(f"expected online scoring in {environment}")
            if archive.level != row["level"] or archive.user_ids != [user]:
                raise ValueError(f"environment does not match scheduled trajectory in {directory}")
            plan = archive.plan[user]
            if (plan.learning_session_ids != case["learning_session_ids"]
                    or plan.terminal_session_ids != case["terminal_session_ids"]):
                raise ValueError(f"environment does not match scheduled sessions in {directory}")
            interrupted = {r.session_id: r for r in archive.incomplete_sessions}
            for index, record in enumerate(saved[user]):
                if row.get("reused_learning") and record.phase == "learning":
                    continue
                sid = record.session_id
                filename = f"{index:04d}_{safe_filename_component(sid)}.json"
                records[sid] = str(environment / plan.directory / "sessions" / filename)
                path = environment / "report/scores" / filename
                if not (root / path).is_file():
                    continue
                score = SessionScoreRecord.model_validate(read_json(root / path))
                if (score.user_id, score.session_id, score.phase) != (user, sid, record.phase):
                    raise ValueError(f"score does not match recorded session in {path}")
                scores[sid] = (score, str(path))

        completed, unopened = set(row["completed"]), set(row["unexecuted"])
        sessions = []
        for phase in ("learning", "terminal"):
            if phase == "learning" and row.get("reused_learning"):
                continue
            for sid in case[f"{phase}_session_ids"]:
                if sid in unopened:
                    status = "unexecuted"
                elif sid in interrupted:
                    status = "interrupted"
                elif sid in completed:
                    status = "completed"
                else:
                    status = row["status"]
                score, score_path = scores.get(sid, (None, None))
                reason = interrupted[sid].reason if sid in interrupted else None
                if score:
                    reason = score.unscorable_reason or score.turn1_unscorable_reason or score.final_unscorable_reason
                sessions.append({
                    "session_id": sid, "phase": phase, "status": status,
                    "record_path": paths["environment"] if sid in interrupted else records.get(sid),
                    "score_path": score_path, "outcome": score.outcome if score else None,
                    "turn1_score_status": score.turn1_score_status if score else None,
                    "final_score_status": score.final_score_status if score else None,
                    "penalized_turns": score.penalized_turns if score else None,
                    "reason": reason,
                })
        encodings = _encoding_events(_journal(root / files["decisions"])) if paths["decisions"] else []
        summary = {**row, "sessions": sessions, "paths": paths, **_costs(calls), "embeddings": _embeddings(encodings)}
        return cls(summary, [s for s, _ in scores.values()], calls, encodings)


def _breakdown(rows: list[_Trajectory]) -> Row:
    levels = sorted({r.summary["level"] for r in rows})
    return {
        "overall": _pool(rows),
        "levels": {f"L{level}": _pool([r for r in rows if r.summary["level"] == level]) for level in levels},
    }


def _pool(rows: list[_Trajectory]) -> Row:
    result = {
        "trajectories": len(rows),
        "frozen": sum(r.summary["frozen_version"] is not None for r in rows),
        "failed_trajectories": sum(r.summary["status"] == "failed" for r in rows),
        "cancelled_trajectories": sum(r.summary["status"] == "cancelled" for r in rows),
        **_costs([call for r in rows for call in r.calls]),
        "embeddings": _embeddings([event for r in rows for event in r.encodings]),
    }
    for phase in ("learning", "terminal"):
        sessions = [s for r in rows for s in r.summary["sessions"] if s["phase"] == phase]
        scores = [s for r in rows for s in r.scores if s.phase == phase]
        metrics = _aggregate_phase(scores, planned=len(sessions))
        unopened = sum(s["status"] == "unexecuted" for s in sessions)
        result[phase] = {
            **metrics.model_dump(mode="json"),
            "executed": len(sessions) - unopened,
            "unexecuted": unopened,
            "completed": sum(s["status"] == "completed" for s in sessions),
            "interrupted": sum(s["status"] == "interrupted" for s in sessions),
            "missing_scores": sum(s["score_path"] is None and s["status"] not in ("interrupted", "unexecuted")
                                  for s in sessions),
            "final_scored": sum(s.final_score_status == "scored" for s in scores),
            "failed": metrics.scored - metrics.passed,
            "fsr": metrics.turn1_personalization_micro_rate,
            "penalized_turns": sum(s.penalized_turns for s in scores if s.penalized_turns is not None),
            "completion_rate": metrics.passed / metrics.scored if metrics.scored else None,
        }
    return result
