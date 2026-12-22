"""Command-line entry points for named skill libraries."""

import argparse
import asyncio
import json
import signal
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from dreamskill import (
    AppConfig, DataError, LearnErrorDetails, LearnRun, LearningCancelledError, LearningRunError,
    UseRunError, UseRequest, init, learn, load_config, use,
)
from dreamskill.json_input import read_json
from dreamskill.storage.library import DEFAULT_LIBRARY_ID
from dreamskill_eval.cli import add_commands as add_eval_commands


def _read_input(path: Path) -> Any:
    try:
        return read_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DataError(f"input {path}: {exc}") from exc


def _learn_summary(run: LearnRun | LearnErrorDetails, status: str) -> dict[str, Any]:
    return {
        "status": status,
        "run_id": run.run_id,
        "run_dir": str(run.run_dir) if run.run_dir is not None else None,
        "library_id": run.library_id,
        "batch_id": run.batch_id,
        "stage": run.stage,
        "initial_snapshot_id": run.initial_snapshot_id,
        "final_snapshot_id": run.final_snapshot_id,
        "published": run.published,
        "decision_count": len(run.items),
        "item_count": len(run.items),
        "completed_count": run.completed_count,
        "adopted_count": run.adopted_count,
        "kept_count": run.kept_count,
        "skipped_count": run.skipped_count,
        "failed_count": run.failed_count,
        "error": run.error.model_dump(mode="json") if run.error else None,
    }


async def _learn(config: AppConfig, args: argparse.Namespace) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    reading_input = True

    def cancel(signum, frame):
        if reading_input:
            raise asyncio.CancelledError()
        task.cancel()
        loop.call_soon_threadsafe(lambda: None)

    previous = signal.signal(signal.SIGTERM, cancel)
    try:
        try:
            conversations = _read_input(args.input)
            reading_input = False
        except asyncio.CancelledError:
            return {"status": "cancelled", "library_id": args.library_id, "batch_id": args.batch_id,
                    "run_id": None, "run_dir": None, "published": False}
        run = await learn(
            config, conversations=conversations, library_id=args.library_id, batch_id=args.batch_id,
        )
        return _learn_summary(run, run.status)
    except LearningCancelledError as exc:
        return _learn_summary(exc.details, "cancelled") | {"archive_error": exc.archive_error}
    finally:
        signal.signal(signal.SIGTERM, previous)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dreamskill")
    commands = parser.add_subparsers(dest="command", required=True)
    initializer = commands.add_parser("init", help="Initialize an empty or seeded skill library")
    initializer.add_argument("--skill", action="append", default=[], metavar="ID=PATH")
    learning = commands.add_parser("learn", help="Learn from conversations and publish skill updates")
    learning.add_argument("--input", required=True, type=Path, help="JSON conversation object or array")
    learning.add_argument("--batch-id")
    usage = commands.add_parser("use", help="Answer a request using skills from the current snapshot")
    add_eval_commands(commands.add_parser("eval", help="Evaluate personal agents"))
    usage.add_argument("--input", required=True, type=Path, help="JSON object with request and optional context")
    for command in (initializer, learning, usage):
        command.add_argument("--config", required=True, help="Path to the YAML configuration")
        command.add_argument("--library-id", default=DEFAULT_LIBRARY_ID, help="Library ID (default: personal)")
    args = parser.parse_args(argv)
    if args.command == "eval":
        return args.handler(args)

    try:
        config = load_config(args.config)
        if args.command == "init":
            skill_files = {}
            for entry in args.skill:
                skill_id, separator, filename = entry.partition("=")
                if not separator or not skill_id or not filename or skill_id in skill_files:
                    raise DataError("--skill must be a unique ID=path/to/SKILL.md")
                skill_files[skill_id] = Path(filename)
            library = init(config, library_id=args.library_id, skill_files=skill_files)
            result = {
                "status": "completed", "library_id": args.library_id,
                "snapshot_id": library.snapshot.snapshot_id, "skill_count": len(library.skills),
            }
        elif args.command == "learn":
            result = asyncio.run(_learn(config, args))
        else:
            submitted = UseRequest.model_validate(_read_input(args.input))
            run = asyncio.run(use(
                config, request=submitted.request, context=submitted.context, library_id=args.library_id,
            ))
            selection = run.selection
            result = {
                "status": run.status, "run_id": run.run_id, "run_dir": str(run.run_dir),
                "library_id": run.library_id, "snapshot_id": run.snapshot_id,
                "selected_skills": [
                    {"skill_id": skill.skill_id, "version": skill.version} for skill in selection.skills
                ],
                "selection_status": selection.status, "response": run.response,
                "error": run.error.model_dump(mode="json") if run.error else None,
            }
    except (DataError, OSError, UnicodeError, ValidationError) as exc:
        error = {"status": "failed", "error": str(exc)}
        if isinstance(exc, LearningRunError):
            error = _learn_summary(exc.details, "failed") | {
                "error": str(exc), "archive_error": exc.archive_error,
            }
        elif isinstance(exc, UseRunError):
            error.update(exc.details.model_dump(
                mode="json", include={"run_id", "run_dir", "library_id", "snapshot_id", "archive_error"},
            ))
        print(json.dumps(error, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "completed" else 1
