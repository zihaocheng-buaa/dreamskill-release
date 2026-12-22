"""DreamSkill evaluation commands."""

import argparse
import asyncio
import json
from pathlib import Path
import signal
import sys

from eval.types import DEFAULT_MAX_TURNS

from .experiment import Experiment, RunResult
from .report import Report


def add_commands(parser: argparse.ArgumentParser) -> None:
    """Register the shared offline and execution entry points."""
    commands = parser.add_subparsers(dest="eval_command", required=True)
    check = commands.add_parser("check", help="Check data, methods and planned counts offline")
    run = commands.add_parser("run", help="Check inputs and run independent evaluation trajectories")
    for command in (check, run):
        command.add_argument("experiment", type=Path, help="Experiment YAML file")
        command.add_argument("--dataset-dir", type=Path,
                             help="Release root (YAML, DREAMSKILL_EVAL_DATASET_DIR or benchmark/data/<dataset>)")
        command.add_argument("--output-dir", type=Path, help="Parent for fresh run directories")
        command.add_argument("--max-turns", type=int,
                             help=f"PA replies per session (YAML default or {DEFAULT_MAX_TURNS})")
        command.set_defaults(handler=_execute)
    run.add_argument("--concurrency", type=int, help="Parallel trajectories (default from YAML or 1)")
    run.add_argument("--resume", type=Path, help="Continue a previous compatible run directory")
    run.add_argument("--auto-recover", action="store_true",
                     help="Resume known transient failures and supervise the worker (up to three restarts)")
    run.add_argument("--progress", choices=("auto", "bar", "json", "off"), default="auto",
                     help="Show a session progress bar on terminals, JSON events in logs")
    run.add_argument("--first", action="store_true", help="Run only the first trajectory after the full check")
    show = commands.add_parser("show", help="Read scores and costs offline, optionally inspect one session")
    show.add_argument("run", type=Path, help="Experiment run directory")
    show.add_argument("--json", action="store_true", help="Print the full summary or selected evidence as JSON")
    show.add_argument("--method", help="Scheduled method name")
    show.add_argument("--level", type=int, choices=(1, 2, 3))
    show.add_argument("--user", help="User ID")
    show.add_argument("--session", help="Full session ID (includes private evidence)")
    show.add_argument("--repeat", type=int, help="Repetition number starting at 1 (default 1)")
    show.set_defaults(handler=_show, parser=show)


def _show(args: argparse.Namespace) -> int:
    selector = (args.method, args.level, args.user, args.session)
    selected = any(value is not None for value in (*selector, args.repeat))
    if selected and None in selector:
        args.parser.error("provide --method, --level, --user and --session together")
    try:
        report = Report.open(args.run)
        if selected:
            data = report.session(*selector, repeat=1 if args.repeat is None else args.repeat)
        else:
            data = report.to_dict()
    except (ValueError, OSError) as exc:
        print(json.dumps({"ok": False, "errors": [str(exc)]}, ensure_ascii=False), file=sys.stderr)
        return 1
    if args.json or selected:
        print(json.dumps(data, ensure_ascii=False, indent=None if args.json else 2))
    else:
        _print_report(data)
    return 0 if report.ok else 1


def _ratio(numerator: int, denominator: int) -> str:
    if not denominator:
        return "N/A (0/0)"
    return f"{numerator / denominator:.4f} ({numerator}/{denominator})"


def _print_report(data: dict) -> None:
    scope = "first trajectory only" if data["first"] else "scheduled trajectories"
    print(f'{data["run_id"]}  {data["status"]}  {scope}  ok={data["ok"]}')
    print(data["run_dir"])
    batch = data["overall"]
    print(f'{len(data["methods"])} methods, {batch["trajectories"]} trajectories, '
          f'{batch["learning"]["executed"]}/{batch["learning"]["planned"]} learning and '
          f'{batch["terminal"]["executed"]}/{batch["terminal"]["planned"]} terminal sessions opened')
    if data["inspection"]:
        print("First trajectory inspection", data["inspection"])
    for method, groups in data["methods"].items():
        total = groups["overall"]
        print(f'\n{method}  trajectories={total["trajectories"]}  frozen={total["frozen"]}  '
              f'failed={total["failed_trajectories"]}  cancelled={total["cancelled_trajectories"]}')
        print(f'{"Terminal":<10}{"FSR":<21}{"Turns":<21}{"First task":<21}Completion')
        for level, group in [*groups["levels"].items(), ("Overall", total)]:
            t = group["terminal"]
            fsr = _ratio(t["turn1_personalization_passed_items"], t["turn1_personalization_applicable_items"])
            turns = _ratio(t["penalized_turns"], t["scored"])
            task = _ratio(t["turn1_task_passed_items"], t["turn1_task_applicable_items"])
            print(f'{level:<10}{fsr:<21}{turns:<21}{task:<21}{_ratio(t["passed"], t["scored"])}')
        print("Coverage   Planned  Opened  Completed  Unopened  Interrupted  Missing scores")
        for phase in ("learning", "terminal"):
            counts = total[phase]
            print(f'{phase:<10}{counts["planned"]:>8}{counts["executed"]:>8}{counts["completed"]:>11}'
                  f'{counts["unexecuted"]:>10}{counts["interrupted"]:>13}{counts["missing_scores"]:>16}')
        print("Scoring      First   Final   Scored   Failed  System errors  Unscorable")
        for phase in ("learning", "terminal"):
            counts = total[phase]
            print(f'{phase:<10}{counts["turn1_scored"]:>8}{counts["final_scored"]:>8}{counts["scored"]:>9}'
                  f'{counts["failed"]:>9}{counts["system_error"]:>15}{counts["unscorable"]:>12}')
        print("Model calls       Sent Retry Failed Cancel Unsent  Total ms    Input   Output  Reasoning Missing Usage")
        phase_rows = [(f"  env {phase}", cost) for phase, cost in total["environment_by_phase"].items()]
        for bucket, cost in [*total["costs"].items(), *phase_rows]:
            print(f'{bucket:<16}{cost["calls"]:>6}{cost["retries"]:>6}{cost["failures"]:>7}'
                  f'{cost["cancelled"]:>7}{cost["unsent"]:>7}{cost["latency_ms"]:>10.1f}'
                  f'{cost["input_tokens"]!s:>9}{cost["output_tokens"]!s:>9}{cost["reasoning_tokens"]!s:>11}'
                  f'{cost["missing_usage_calls"]:>8} {cost["status"]}')
        if total["embeddings"]["total"]["events"]:
            print("Local encodings   Events   Inputs   Known ms  Missing time   Known tokens  Missing tokens")
            for phase, usage in total["embeddings"].items():
                latency = "unknown" if usage["latency_ms"] is None else f'{usage["latency_ms"]:.2f}'
                tokens = "unknown" if usage["input_tokens"] is None else str(usage["input_tokens"])
                print(f'{phase:<16}{usage["events"]:>8}{usage["inputs"]:>9}{latency:>11}'
                      f'{usage["missing_latency_events"]:>14}{tokens:>15}{usage["missing_token_events"]:>16}')
    print("\nSession lookup with --method NAME --level N --user ID --session ID --repeat N")
    for row in data["trajectories"]:
        print(f'{row["method"]} L{row["level"]} {row["user_id"]} repeat={row["repeat"]}  '
              f'{row["status"]}  {row["directory"]}')
        for error in row["errors"]:
            print("  error", json.dumps(error, ensure_ascii=False))
        if row.get("recovery"):
            print("  recovery", json.dumps(row["recovery"], ensure_ascii=False))
        for item in row["sessions"]:
            if item["phase"] == "learning" and item["status"] == "completed" and item["outcome"] == "passed":
                continue
            outcome = item["outcome"] or ("missing score" if item["status"] == "completed" else item["status"])
            print(f'  {item["session_id"]}  {outcome}  {item["reason"] or ""}'.rstrip())


async def _run(experiment: Experiment, args: argparse.Namespace) -> RunResult:
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()

    def cancel(signum, frame):
        loop.call_soon_threadsafe(task.cancel)

    bar = None
    mode = args.progress if args.progress != "auto" else ("bar" if sys.stderr.isatty() else "json")

    def progress(event):
        nonlocal bar
        if getattr(args, "worker_channel", None) is not None:
            args.worker_channel.send(("root", event["run_dir"]))
            args.worker_channel = None
        if event["stage"] == "recovery_paused" and mode != "json":
            print(json.dumps(event, ensure_ascii=False), file=sys.stderr, flush=True)
        if mode == "json":
            print(json.dumps(event, ensure_ascii=False), file=sys.stderr, flush=True)
        elif mode == "bar":
            from tqdm import tqdm

            if bar is None:
                print(event["run_dir"], file=sys.stderr, flush=True)
                bar = tqdm(total=event["total_sessions"], unit="session", file=sys.stderr, dynamic_ncols=True)
            bar.set_description_str(f'{event["method"]} L{event["level"]} {event["user_id"]} '
                                    f'#{event["repeat"]} {event["status"]}', refresh=False)
            bar.update(event["completed_sessions"] - bar.n)

    previous = signal.signal(signal.SIGTERM, cancel)
    try:
        return await experiment.run(
            concurrency=args.concurrency, first=args.first, progress=progress, resume=args.resume,
            auto_recover=args.auto_recover,
        )
    finally:
        if bar is not None:
            bar.close()
        signal.signal(signal.SIGTERM, previous)


def _execute(args: argparse.Namespace) -> int:
    try:
        if getattr(args, "auto_recover", False) and not hasattr(args, "worker_channel"):
            from .supervisor import supervise

            return supervise(args)
        experiment = Experiment.load(
            args.experiment, dataset_dir=args.dataset_dir, output_dir=args.output_dir, max_turns=args.max_turns,
        )
        if args.eval_command == "check":
            result = experiment.check()
        else:
            result = asyncio.run(_run(experiment, args))
    except (KeyboardInterrupt, asyncio.CancelledError):
        print(json.dumps({"ok": False, "status": "cancelled"}), file=sys.stderr)
        return 130
    except (ValueError, OSError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        print(json.dumps({"ok": False, "errors": [reason]}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0 if result.ok else 1
