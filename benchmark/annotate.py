"""Batch annotation: D/U per snippet, then G per reply using completed D/U."""

import argparse
import asyncio
import json
import sys
import time
from itertools import islice
from pathlib import Path

from tqdm.auto import tqdm

from .client import CallConfig, CallFailure, Client, call_with_retries
from .data import (
    SnippetAnnotation, UsageAnnotation, annotation_ok, load_annotated_sessions,
    load_snippets, response_inputs, usage_ok, write_json,
)
from .prompts import DECISION_UPDATING_PROMPT, USAGE_PROMPT


async def run_du(input_path: Path, output: Path, config: CallConfig, *, limit: int | None = None):
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    if output.exists():
        raise ValueError(f"output already exists; choose a new directory: {output}")
    snippets, files = load_snippets(input_path)
    if limit is not None:
        snippets = snippets[:limit]
    prompt = DECISION_UPDATING_PROMPT
    async with Client(output, config) as client:
        output.mkdir(parents=True, exist_ok=False)
        manifest = {
            "status": "running", "input_files": [str(path.resolve()) for path in files],
            "model": config.model, "reasoning_effort": config.reasoning_effort,
            "concurrency": config.concurrency, "timeout_seconds": config.timeout_seconds,
            "max_completion_tokens": config.max_completion_tokens,
            "max_retries": config.max_retries, "model_calls": 0,
            "total_snippets": len(snippets), "succeeded": 0, "failed": 0,
            "label_scope": "user-turn localization of supplied native labels",
            "result_order": "completion order; input_index records the original position",
            "prompt": prompt, "output_schema": SnippetAnnotation.model_json_schema(),
        }
        write_json(output / "run.json", manifest)
        jobs = iter(enumerate(snippets))
        workers = []
        try:
            with (output / "annotations.jsonl").open("x", encoding="utf-8") as stream, \
                    tqdm(total=len(snippets), desc="D/U 标注", unit="片段", dynamic_ncols=True) as progress:

                async def worker():
                    for position, snippet in jobs:
                        result, error, attempts = await call_with_retries(
                            client, prompt, snippet.model_input(), SnippetAnnotation,
                            lambda result: annotation_ok(result, snippet))
                        if error is None:
                            record = {"input_index": position, "persona_id": snippet.persona_id,
                                      "status": "succeeded", **result.model_dump(), "error": None}
                        else:
                            record = {"input_index": position, "persona_id": snippet.persona_id,
                                      "snippet_id": snippet.snippet_id, "status": "failed",
                                      "annotations": [], "error": error}
                        record.update(attempts)
                        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                        stream.flush()
                        manifest["succeeded" if record["status"] == "succeeded" else "failed"] += 1
                        manifest["model_calls"] = client.calls_started
                        progress.set_postfix(ok=manifest["succeeded"], failed=manifest["failed"], refresh=False)
                        progress.update()

                workers = [asyncio.create_task(worker()) for _ in range(min(config.concurrency, len(snippets)))]
                try:
                    await asyncio.gather(*workers)
                finally:
                    for task in workers:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*workers, return_exceptions=True)
            manifest["status"] = "completed_with_errors" if manifest["failed"] else "completed"
        except asyncio.CancelledError:
            manifest["status"] = "interrupted"
            raise
        except Exception:
            manifest["status"] = "failed"
            raise
        finally:
            manifest["model_calls"] = client.calls_started
            manifest["unfinished"] = len(snippets) - manifest["succeeded"] - manifest["failed"]
            write_json(output / "run.json", manifest)
    return {key: manifest[key] for key in ("status", "total_snippets", "succeeded", "failed", "unfinished")}


async def run_g(input_path: Path, output: Path, config: CallConfig, *,
                    limit: int | None = None, before_message_ids: list[str] | None = None):
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    if output.exists():
        raise ValueError(f"output already exists; choose a new directory: {output}")
    sessions, files = load_annotated_sessions(input_path)
    targets = [m.message_id for s in sessions for snippet in s.snippets
               for m in snippet.messages if m.role == "assistant"]
    selected = set(before_message_ids) if before_message_ids is not None else None
    if selected is not None and selected - set(targets):
        raise ValueError(f"unknown target response IDs: {sorted(selected - set(targets))}")
    total = sum(selected is None or mid in selected for mid in targets)
    if limit is not None:
        total = min(limit, total)
    if not total:
        raise ValueError("input selection contains no assistant replies")
    jobs = iter(enumerate(islice(
        ((session, payload) for session in sessions for payload in response_inputs(session)
         if selected is None or payload["before_message_id"] in selected), total)))
    async with Client(output, config) as client:
        output.mkdir(parents=True, exist_ok=False)
        manifest = {
            "status": "running", "input_files": [str(p.resolve()) for p in files],
            "model": config.model, "reasoning_effort": config.reasoning_effort,
            "concurrency": config.concurrency, "timeout_seconds": config.timeout_seconds,
            "max_completion_tokens": config.max_completion_tokens,
            "max_retries": config.max_retries, "model_calls": 0,
            "total_positions": total, "succeeded": 0, "failed": 0,
            "before_message_ids": before_message_ids, "limit": limit,
            "prompt": USAGE_PROMPT, "output_schema": UsageAnnotation.model_json_schema(),
            "result_order": "completion order; input_index matches inputs.jsonl",
        }
        write_json(output / "run.json", manifest)
        started = time.monotonic()
        try:
            with (output / "inputs.jsonl").open("x", encoding="utf-8") as inputs, \
                    (output / "annotations.jsonl").open("x", encoding="utf-8") as results, \
                    tqdm(total=total, desc="G 标注", unit="回复", dynamic_ncols=True) as progress:
                async def worker():
                    for index, (session, payload) in jobs:
                        metadata = {"input_index": index, "session_id": session.session_id,
                                    "persona_id": session.persona_id}
                        inputs.write(json.dumps({**metadata, "input": payload}, ensure_ascii=False, allow_nan=False) + "\n")
                        inputs.flush()
                        result, error, attempts = await call_with_retries(
                            client, USAGE_PROMPT, payload, UsageAnnotation,
                            lambda result: usage_ok(result, payload))
                        status = "succeeded" if error is None else "failed"
                        record = {**metadata, "snippet_id": payload["snippet_id"],
                                  "before_message_id": payload["before_message_id"],
                                  "status": status, "output": result.model_dump() if result else None,
                                  "error": error, **attempts}
                        results.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                        results.flush()
                        manifest["succeeded" if status == "succeeded" else "failed"] += 1
                        manifest["model_calls"] = client.calls_started
                        progress.set_postfix(ok=manifest["succeeded"], failed=manifest["failed"], refresh=False)
                        progress.update()

                workers = [asyncio.create_task(worker()) for _ in range(min(config.concurrency, total))]
                try:
                    await asyncio.gather(*workers)
                finally:
                    for task in workers:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*workers, return_exceptions=True)
            manifest["status"] = "completed_with_errors" if manifest["failed"] else "completed"
        except asyncio.CancelledError:
            manifest["status"] = "interrupted"
            raise
        except Exception:
            manifest["status"] = "failed"
            raise
        finally:
            manifest["model_calls"] = client.calls_started
            manifest["unfinished"] = total - manifest["succeeded"] - manifest["failed"]
            manifest["elapsed_seconds"] = round(time.monotonic() - started, 2)
            write_json(output / "run.json", manifest)
    return {key: manifest[key] for key in ("status", "total_positions", "succeeded", "failed", "unfinished")}


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage, description, effort, tokens in (
        ("du", "按片段标注决策 D 和更新 U", "low", 4096),
        ("g", "根据已排序的 D/U Session 选择并标注使用 G", "medium", 6000),
    ):
        command = stages.add_parser(stage, help=description, description=description,
                                    epilog="结果保存到新目录；调用、解析和标注校验失败最多重试 3 次。")
        command.add_argument("--input", required=True, type=Path,
                             help="JSON、JSONL 或批量目录；du 接收片段，g 接收已排序且完成 D/U 的 Session")
        command.add_argument("--output", required=True, type=Path, help="尚不存在的结果目录")
        command.add_argument("--model", default="gpt-6.1-sol")
        command.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default=effort,
                             help=f"思考强度（默认 {effort}）")
        command.add_argument("--concurrency", type=positive_int, default=4,
                             help="同时进行的模型请求数（默认 4）")
        command.add_argument("--timeout", type=positive_int, default=240, help="单次调用超时秒数（默认 240）")
        command.add_argument("--max-retries", type=int, choices=range(4), default=3,
                             help="首次失败后的重试次数，0 表示关闭（默认 3，最多调用 4 次）")
        command.add_argument("--max-completion-tokens", type=positive_int, default=tokens,
                             help=f"单次输出 token 上限（默认 {tokens}）")
        command.add_argument("--limit", type=positive_int,
                             help="仅处理前 N 个片段" if stage == "du" else "仅处理前 N 个选中回复，保留完整历史")
        if stage == "g":
            command.add_argument("--before-message-id", action="append",
                                 help="仅标注指定回复；可以重复传入")
    args = parser.parse_args(argv)
    try:
        config = CallConfig(model=args.model, reasoning_effort=args.reasoning_effort,
                            concurrency=args.concurrency, timeout_seconds=float(args.timeout),
                            max_completion_tokens=args.max_completion_tokens, max_retries=args.max_retries)
        if args.stage == "du":
            summary = asyncio.run(run_du(args.input, args.output, config, limit=args.limit))
        else:
            summary = asyncio.run(run_g(args.input, args.output, config, limit=args.limit,
                                        before_message_ids=args.before_message_id))
    except KeyboardInterrupt:
        print("标注已中断，已完成结果保留在输出目录。", file=sys.stderr)
        return 130
    except (OSError, ValueError) as exc:
        print(f"标注失败：{exc}", file=sys.stderr)
        return 1
    print(json.dumps({**summary, "output": str(args.output.resolve())}, ensure_ascii=False))
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
