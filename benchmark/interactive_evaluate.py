"""Interactive evaluation runner (`run`), offline dual-slice Judge scorer (`score`), and artifact loader (`load`)."""

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Callable, Literal

from tqdm.auto import tqdm

from eval.scoring import RubricItemGrade, SessionJudgeOutput, validate_session_grades
from eval.simulator import (
    ReplyGenerationOutput, RubricCheckDecision, RubricItemCheck, validate_rubric_check as _validate_rubric_check,
)

from dreamskill import load_config

from .client import CallConfig, UsageTrackingClient, _call_with_retries_and_usage, _redact_error
from .data import read_json, require, write_json
from .interactive_data import BenchmarkLevel, load_run_inputs, load_score_rubrics, validate_benchmark_level
from .interactive_run import (
    LoadedInteractiveRun, RunTokenSummary, SessionRunRecord, TrajectoryRunReport, UserAgentTurnRecord,
    _combine_run_tokens, _run_session, _run_trajectory,
)
from .interactive_score import BUNDLE_TIERS, SessionScoreRecord, _score_one_session, summarize_scores
from .interactive_systems import InteractiveSystem, create_system, list_systems

DEFAULT_INTERACTIVE_MODEL = "deepseek-v4.1-flash-1017"
DEFAULT_USER_REASONING_EFFORT: Literal["none", "minimal", "low", "medium", "high"] = "minimal"
DEFAULT_USER_TIMEOUT_SECONDS = 90.0
DEFAULT_JUDGE_TIMEOUT_SECONDS = 120.0
REASONING_EFFORT_CHOICES = ("none", "minimal", "low", "medium", "high")
INTERACTIVE_RUN_FORMAT_VERSION = "interactive-run-v3"
INTERACTIVE_SCORE_FORMAT_VERSION = "interactive-score-v3"


Client = UsageTrackingClient


async def run(
    dataset_dir: Path,
    output_dir: Path,
    *,
    system_factory: Callable[[], InteractiveSystem],
    system_name: str,
    user_agent_config: CallConfig,
    max_turns: int = 5,
    concurrency: int = 1,
    level: int = 1,
) -> dict[str, Any]:
    """Execute interactive multi-turn trajectories across personas."""
    require(type(max_turns) is int and max_turns >= 1, "max_turns must be a positive integer")
    require(type(concurrency) is int and concurrency >= 1, "concurrency must be a positive integer")
    require(not output_dir.exists(), f"choose a new execution directory: {output_dir}")

    execution_items = load_run_inputs(dataset_dir, level=level)
    client_instance = Client(output_dir, user_agent_config)
    probe_system = system_factory()

    output_dir.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = {
        "kind": "interactive_run",
        "level": level,
        "format_version": INTERACTIVE_RUN_FORMAT_VERSION,
        "status": "running",
        "system": system_name,
        "dataset_dir": str(dataset_dir.resolve()),
        "max_turns": max_turns,
        "persona_concurrency": concurrency,
        "user_agent_config": user_agent_config.model_dump(),
        "trajectories": [
            {"user_id": pub.user_id, "directory": f"trajectories/{i:04d}"}
            for i, (pub, _, _) in enumerate(execution_items)
        ],
    }
    write_json(output_dir / "run.json", manifest)

    reports: list[TrajectoryRunReport | None] = [None] * len(execution_items)
    jobs = iter(enumerate(execution_items))
    try:
        async with client_instance as user_client:
            with tqdm(total=len(execution_items), desc=f"交互评测 ({system_name})", unit="人物", dynamic_ncols=True) as bar:
                async def worker():
                    for idx, (pub, cards, rubrics) in jobs:
                        rel_dir = manifest["trajectories"][idx]["directory"]
                        system = probe_system if idx == 0 else system_factory()
                        reports[idx] = await _run_trajectory(
                            pub,
                            cards,
                            rubrics,
                            traj_dir=output_dir / rel_dir,
                            relative_dir=rel_dir,
                            system=system,
                            user_client=user_client,
                            max_turns=max_turns,
                            level=level,
                        )
                        bar.update()

                workers = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(execution_items)))]
                try:
                    await asyncio.gather(*workers)
                finally:
                    for task in workers:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*workers, return_exceptions=True)

        completed = [r for r in reports if r is not None]
        total_tokens = _combine_run_tokens([r.tokens for r in completed])
        manifest.update(
            status="completed_with_errors" if any(r.status != "completed" for r in completed) else "completed",
            tokens=total_tokens.model_dump(mode="json"),
            results=[r.model_dump(mode="json", exclude={"sessions"}) for r in completed],
        )
        write_json(output_dir / "run.json", manifest)
        return manifest
    except BaseException as exc:
        manifest["status"] = "interrupted" if isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError)) else "failed"
        manifest["error"] = _redact_error(exc, getattr(client_instance, "key", None))
        write_json(output_dir / "run.json", manifest)
        raise


async def score(
    run_dir: Path,
    output_dir: Path,
    judge_config: CallConfig | None = None,
    *,
    dataset_dir: Path | None = None,
) -> dict[str, Any]:
    """Score all sessions in a saved interactive run using physically isolated Turn-1 & final slices."""
    require(not output_dir.exists(), f"choose a new scoring directory: {output_dir}")
    effective_config = judge_config or CallConfig(
        model=DEFAULT_INTERACTIVE_MODEL,
        reasoning_effort="medium",
        concurrency=10,
        timeout_seconds=DEFAULT_JUDGE_TIMEOUT_SECONDS,
        max_retries=2,
    )

    loaded_run = load_run(run_dir)
    resolved_dataset = Path(dataset_dir).resolve() if dataset_dir is not None else Path(loaded_run.dataset_dir).resolve()
    rubrics_by_user = load_score_rubrics(
        resolved_dataset,
        loaded_run.trajectories,
        level=loaded_run.level,
    )
    target_sessions = [
        (session, rubrics_by_user[traj.user_id][session.session_id])
        for traj in loaded_run.trajectories
        for session in traj.sessions
    ]

    client_instance = Client(output_dir, effective_config)
    user_ids = [t.user_id for t in loaded_run.trajectories]
    output_dir.mkdir(parents=True, exist_ok=False)
    info: dict[str, Any] = {
        "kind": "interactive_score",
        "level": loaded_run.level,
        "format_version": INTERACTIVE_SCORE_FORMAT_VERSION,
        "status": "running",
        "execution": str(Path(run_dir).resolve()),
        "dataset_dir": str(resolved_dataset),
        "user_ids": user_ids,
        "run_tokens": loaded_run.tokens.model_dump(mode="json"),
        "config": effective_config.model_dump(),
        "total": len(target_sessions),
        "sessions_unexecuted": sum(
            t.learning_sessions + t.terminal_sessions - len(t.sessions) for t in loaded_run.trajectories
        ),
    }
    write_json(output_dir / "run.json", info)

    results: list[SessionScoreRecord | None] = [None] * len(target_sessions)
    jobs = iter(enumerate(target_sessions))
    try:
        async with client_instance as judge_client:
            with tqdm(total=len(target_sessions), desc="交互终审评分", unit="会话", dynamic_ncols=True) as bar:
                async def worker():
                    for index, (session, rubric) in jobs:
                        row = await _score_one_session(session, rubric, judge_client)
                        write_json(output_dir / "scores" / f"{index:06d}.json", row.model_dump(mode="json"))
                        results[index] = row
                        bar.update()

                workers = [asyncio.create_task(worker()) for _ in range(min(effective_config.concurrency, max(len(target_sessions), 1)))]
                try:
                    await asyncio.gather(*workers)
                finally:
                    for task in workers:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*workers, return_exceptions=True)

        completed_scores = [r for r in results if r is not None]
        has_failed = any(r.outcome == "unscorable" or r.error is not None for r in completed_scores)
        final_status = "completed_with_errors" if has_failed else "completed"
        summary = {
            "kind": "interactive_score_summary",
            "level": loaded_run.level,
            "status": final_status,
            "system": loaded_run.system,
            "execution": str(Path(run_dir).resolve()),
            "dataset_dir": str(resolved_dataset),
            "max_turns": loaded_run.max_turns,
            "sessions_scored": len(completed_scores),
            "sessions_unexecuted": info["sessions_unexecuted"],
            "judge_calls": sum(r.judge_usage.calls for r in completed_scores),
            **summarize_scores(completed_scores, user_ids=user_ids, run_tokens=loaded_run.tokens),
        }
        write_json(output_dir / "summary.json", summary)
        info["status"] = final_status
        write_json(output_dir / "run.json", info)
        return summary
    except BaseException as exc:
        info["status"] = "interrupted" if isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError)) else "failed"
        info["error"] = _redact_error(exc, getattr(client_instance, "key", None))
        write_json(output_dir / "run.json", info)
        raise


def _artifact_level(data: dict, path: Path) -> BenchmarkLevel:
    require("level" in data, f"missing level in {path}")
    return validate_benchmark_level(data["level"])


def load_run(run_dir: Path) -> LoadedInteractiveRun:
    """Read a finished interactive run directory via Pydantic models."""
    root = Path(run_dir).resolve()
    manifest = read_json(root / "run.json")
    require(manifest.get("kind") == "interactive_run", f"not an interactive run directory: {root}")
    fmt = manifest.get("format_version")
    if fmt in ("interactive-run-v1", "interactive-run-v2"):
        raise ValueError(f"legacy {fmt} manifest in {root}; load_run requires {INTERACTIVE_RUN_FORMAT_VERSION}")
    require(
        fmt == INTERACTIVE_RUN_FORMAT_VERSION,
        f"expected {INTERACTIVE_RUN_FORMAT_VERSION}, got format_version {fmt!r} in {root}",
    )
    level = _artifact_level(manifest, root / "run.json")
    require(manifest["status"] in {"completed", "completed_with_errors"}, f"run did not finish: {manifest['status']}")

    trajectories: list[TrajectoryRunReport] = []
    for entry in manifest["trajectories"]:
        traj_dir = root / entry["directory"]
        traj_meta = read_json(traj_dir / "run.json")
        sessions = [
            SessionRunRecord.model_validate(read_json(traj_dir / rel))
            for rel in traj_meta["session_files"]
        ]
        trajectories.append(
            TrajectoryRunReport.model_validate(
                {k: v for k, v in traj_meta.items() if k not in {"max_turns", "session_files"}} | {"sessions": sessions}
            )
        )
    return LoadedInteractiveRun(
        run_dir=str(root),
        dataset_dir=manifest["dataset_dir"],
        level=level,
        system=manifest["system"],
        max_turns=manifest["max_turns"],
        status=manifest["status"],
        tokens=RunTokenSummary.model_validate(manifest["tokens"]),
        trajectories=trajectories,
    )


def load_score(score_dir: Path) -> dict[str, Any]:
    """Read a finished interactive score directory via Pydantic models."""
    root = Path(score_dir).resolve()
    info = read_json(root / "run.json")
    require(info.get("kind") == "interactive_score", f"not an interactive score directory: {root}")
    require(
        info.get("format_version") == INTERACTIVE_SCORE_FORMAT_VERSION,
        f"expected {INTERACTIVE_SCORE_FORMAT_VERSION}, got format_version {info.get('format_version')!r} in {root}",
    )
    require(info["status"] in {"completed", "completed_with_errors"}, f"scoring did not finish: {info['status']}")
    level = _artifact_level(info, root / "run.json")
    summary = read_json(root / "summary.json")
    summary_level = _artifact_level(summary, root / "summary.json")
    require(summary_level == level, f"summary level {summary_level} differs from manifest level {level} in {root}")
    records = [
        SessionScoreRecord.model_validate(read_json(path), by_alias=False, by_name=True)
        for path in sorted((root / "scores").glob("*.json"))
    ]
    return {"run": info, "summary": summary, "scores": [r.model_dump(mode="json") for r in records]}


def load(path: Path) -> dict[str, Any]:
    root = Path(path).resolve()
    info = read_json(root / "run.json")
    kind = info.get("kind")
    if kind == "interactive_run":
        return load_run(root).model_dump(mode="json")
    if kind == "interactive_score":
        return load_score(root)
    raise ValueError(f"unsupported interactive artifact kind {kind!r} in {root}")


def _parse_benchmark_level(raw: str) -> BenchmarkLevel:
    try:
        return validate_benchmark_level(int(raw))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    execute = commands.add_parser("run", help="运行模拟用户多轮交互评测")
    execute.add_argument("--dataset", "--input", dest="dataset", type=Path, required=True)
    execute.add_argument("--level", type=_parse_benchmark_level, default=1)
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--system", choices=list_systems(), default="dreamskill")
    execute.add_argument("--system-config", type=Path, required=True)
    execute.add_argument("--fixed-skills", type=Path, default=None)
    execute.add_argument("--autoskill-repo", type=Path, default=None)
    execute.add_argument("--skillopt-repo", type=Path, default=None)
    execute.add_argument("--user-model", default=DEFAULT_INTERACTIVE_MODEL)
    execute.add_argument("--user-reasoning-effort", choices=list(REASONING_EFFORT_CHOICES), default=DEFAULT_USER_REASONING_EFFORT)
    execute.add_argument("--user-timeout-seconds", type=float, default=DEFAULT_USER_TIMEOUT_SECONDS)
    execute.add_argument("--user-max-retries", type=int, choices=range(4), default=3)
    execute.add_argument("--no-stream", action="store_true", default=False)
    execute.add_argument("--max-turns", type=int, default=5)
    execute.add_argument("--concurrency", type=int, default=1)

    grading = commands.add_parser("score", help="对已完成运行执行双切片离线评分")
    grading.add_argument("--run", type=Path, required=True)
    grading.add_argument("--output", type=Path, required=True)
    grading.add_argument("--dataset", type=Path, default=None)
    grading.add_argument("--model", default=DEFAULT_INTERACTIVE_MODEL)
    grading.add_argument("--reasoning-effort", choices=list(REASONING_EFFORT_CHOICES), default="medium")
    grading.add_argument("--timeout-seconds", type=float, default=DEFAULT_JUDGE_TIMEOUT_SECONDS)
    grading.add_argument("--no-stream", action="store_true", default=False)
    grading.add_argument("--concurrency", type=int, default=10)
    grading.add_argument("--max-retries", type=int, choices=range(4), default=2)

    loader = commands.add_parser("load", help="离线读取已保存的交互运行或评分目录")
    loader.add_argument("--path", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "run":
        config = load_config(args.system_config)
        options: dict[str, Any] = {"level": args.level}
        if args.fixed_skills is not None:
            options["fixed_skills"] = args.fixed_skills
        if args.autoskill_repo is not None:
            options["autoskill_repo"] = args.autoskill_repo
        if args.skillopt_repo is not None:
            options["skillopt_repo"] = args.skillopt_repo
        result = asyncio.run(
            run(
                args.dataset,
                args.output,
                system_factory=lambda: create_system(args.system, config, **options),
                system_name=args.system,
                user_agent_config=CallConfig(
                    model=args.user_model,
                    reasoning_effort=args.user_reasoning_effort,
                    concurrency=max(args.concurrency, 1),
                    timeout_seconds=args.user_timeout_seconds,
                    max_retries=args.user_max_retries,
                    stream=not args.no_stream,
                ),
                max_turns=args.max_turns,
                level=args.level,
                concurrency=args.concurrency,
            )
        )
        print(json.dumps(result, ensure_ascii=False))
        return int(result["status"] != "completed")
    if args.command == "score":
        result = asyncio.run(
            score(
                args.run,
                args.output,
                CallConfig(
                    model=args.model,
                    reasoning_effort=args.reasoning_effort,
                    concurrency=args.concurrency,
                    timeout_seconds=args.timeout_seconds,
                    max_retries=args.max_retries,
                    stream=not args.no_stream,
                ),
                dataset_dir=args.dataset,
            )
        )
        print(json.dumps(result, ensure_ascii=False))
        return int(result["status"] != "completed")

    loaded = load(args.path)
    print(json.dumps(loaded, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
