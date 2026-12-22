"""Replay annotated persona sessions through one event interface, then score offline."""

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Callable

from pydantic import Field, model_validator
from tqdm.auto import tqdm

from dreamskill.config import load_config

from .client import CallConfig
from .data import (AnnotatedSession, AnnotatedSnippet, UsageAnnotation, load_annotated_sessions,
                   read_json, require, response_inputs, usage_ok, write_json)
from .judge import score
from .systems import DreamSkill, Event, LearningRecord, ReplyRecord, Snapshot, StepResult, System


class EvaluationSnippet(AnnotatedSnippet):
    g_annotations: list[UsageAnnotation]
    g_failures: list[dict]

    @model_validator(mode="after")
    def runnable(self):
        if self.g_failures:
            raise ValueError("resolve failed G annotation before evaluation")
        roles = [m.role for m in self.messages]
        if len(roles) % 2 or roles != ["user", "assistant"] * (len(roles) // 2):
            raise ValueError("evaluation requires complete alternating user/assistant turns")
        ids = [a.before_message_id for a in self.g_annotations]
        if len(ids) != len(set(ids)) or any(not a.needs_personalization for a in self.g_annotations):
            raise ValueError("g_annotations must contain unique selected positions")
        return self


class EvaluationSession(AnnotatedSession):
    snippets: list[EvaluationSnippet] = Field(min_length=1)


def learning_case(record: LearningRecord, snippet: EvaluationSnippet):
    references = [a.model_dump() for a in snippet.annotations if a.user_message_id in record.target_user_ids]
    require([a["user_message_id"] for a in references] == record.target_user_ids,
            "learning observation contains unknown or out-of-order new user IDs")
    criteria = [{"criterion_id": f"{a['user_message_id']}:u:{i}",
                 "user_message_id": a["user_message_id"], "criterion": text}
                for a in references for i, text in enumerate(a["update_rubrics"])]
    return {"stage": "du", "input": {
        "messages": [m.model_dump() for m in record.messages], "target_user_ids": record.target_user_ids,
        "native_labels": snippet.native_labels.model_dump(exclude_unset=True),
        "reference_annotations": references,
        "recognized": [r.model_dump() for r in record.recognized] if record.recognized is not None else None,
        "before": record.before.model_dump(), "after": record.after.model_dump() if record.after is not None else None,
        "update_criteria": criteria,
    }}


def reply_case(record: ReplyRecord, annotation: UsageAnnotation, reference_input: dict):
    return {"stage": "g", "input": {
        "target_user_message": reference_input["target_user_message"],
        "context_messages": reference_input["context_messages"],
        "historical_du": reference_input["historical_du"], "response": record.response,
        "criteria": [{"criterion_id": f"{record.before_message_id}:g:{i}", **c.model_dump()}
                     for i, c in enumerate(annotation.checks)],
    }}


def validate_observation(result, *, event, prefix, expected_ids, current_state):
    result = StepResult.model_validate(result.model_dump() if isinstance(result, StepResult) else result)
    if result.reply:
        reply = result.reply
        require(event.kind == "probe" and reply.before_message_id == event.before_message_id and
                reply.snippet_id == event.snippet_id and reply.messages == prefix,
                "answer observation differs from the requested visible prefix")
        require(reply.snapshot == current_state, "answer used an unexpected persistent state")
        require((reply.status == "completed") == (reply.response is not None), "answer status differs from output")
    elif event.kind == "probe":
        raise ValueError("a probe must return an answer or an explicit failed answer record")
    if result.learning:
        item = result.learning
        require(bool(expected_ids) and item.target_user_ids == expected_ids and item.messages == prefix and
                item.snippet_id == event.snippet_id, "learning observation differs from its checkpoint")
        require(item.before == current_state, "learning baseline differs from previous effective state")
        user_ids = {m.message_id for m in prefix if m.role == "user"}
        for recognition in item.recognized or []:
            require(bool(recognition.evidence) and len(set(recognition.evidence)) == len(recognition.evidence)
                    and set(recognition.evidence) <= user_ids, "recognition must cite visible user evidence")
    elif expected_ids:
        raise ValueError("a learning checkpoint must record current recognition/state, including a skipped update")
    return result


async def replay_session(session, directory, system, *, learn_unit):
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "reference.json", session.model_dump())
    selected = {a.before_message_id: a for s in session.snippets for a in s.g_annotations}
    references = {p["before_message_id"]: p for p in response_inputs(session) if p["before_message_id"] in selected}
    require(set(references) == set(selected), "G positions must belong to the source history")
    for mid, annotation in selected.items():
        usage_ok(annotation, references[mid])
    state = Snapshot.model_validate(await system.start_session(session.session_id, directory / "system"))
    write_json(directory / "initial.json", state.model_dump())
    info = {"status": "running", "session_id": session.session_id, "persona_id": session.persona_id,
            "learn_unit": learn_unit, "completed_snippets": 0, "learning_checkpoints": 0, "replies": 0,
            "system_errors": 0, "expected_replies": len(selected),
            "expected_learning_checkpoints": len(session.snippets) if learn_unit == "snippet" else
                sum(len(s.messages) // 2 for s in session.snippets)}
    write_json(directory / "run.json", info)
    case_index = 0
    started = time.monotonic()
    with (directory / "events.jsonl").open("x", encoding="utf-8") as events, \
            tqdm(total=len(session.snippets), desc=f"人物 {session.persona_id}", unit="片段", dynamic_ncols=True) as progress:
        async def dispatch(event, prefix, expected_ids, snippet):
            nonlocal state, case_index
            events.write(event.model_dump_json() + "\n")
            events.flush()
            result = validate_observation(await system.step(event), event=event, prefix=prefix,
                                          expected_ids=expected_ids, current_state=state)
            stop_reason = None
            if result.reply or result.learning:
                write_json(directory / "observations" / f"{case_index:06d}.json", result.model_dump())
                if result.learning:
                    case = learning_case(result.learning, snippet)
                    learning = result.learning
                    stop_reason = learning.publication.state_error if learning.publication else None
                    if learning.after is None:
                        stop_reason = stop_reason or "post-learning snapshot unavailable"
                    else:
                        state = learning.after
                    info["learning_checkpoints"] += 1
                    info["system_errors"] += learning.status != "completed" or stop_reason is not None
                else:
                    case = reply_case(result.reply, selected[event.before_message_id], references[event.before_message_id])
                    stop_reason = result.reply.state_error
                    info["replies"] += 1
                    info["system_errors"] += result.reply.status != "completed" or stop_reason is not None
                write_json(directory / "cases" / f"{case_index:06d}.json", case)
                case_index += 1
            if stop_reason:
                info["stop_reason"] = stop_reason
            write_json(directory / "run.json", info)
            return stop_reason

        try:
            for snippet in session.snippets:
                prefix = []
                for message in snippet.messages:
                    if message.role == "assistant" and message.message_id in selected:
                        if await dispatch(Event(kind="probe", snippet_id=snippet.snippet_id,
                                                before_message_id=message.message_id), prefix, [], snippet):
                            break
                    prefix.append(message)
                    ids = [prefix[-2].message_id] if learn_unit == "turn" and message.role == "assistant" else []
                    if await dispatch(Event(kind="message", snippet_id=snippet.snippet_id, message=message),
                                      prefix, ids, snippet):
                        break
                if "stop_reason" in info:
                    break
                ids = [m.message_id for m in prefix if m.role == "user"] if learn_unit == "snippet" else []
                if await dispatch(Event(kind="snippet_end", snippet_id=snippet.snippet_id), prefix, ids, snippet):
                    break
                info["completed_snippets"] += 1
                progress.update()
            else:
                final = Snapshot.model_validate(await system.finish_session())
                require(final == state, "finish_session must not retroactively change scored state")
                write_json(directory / "final.json", final.model_dump())
            for key in ("replies", "learning_checkpoints"):
                info[f"unexecuted_{key}"] = info[f"expected_{key}"] - info[key]
            if "stop_reason" not in info:
                require(info["unexecuted_replies"] == info["unexecuted_learning_checkpoints"] == 0,
                        "incomplete checkpoint coverage")
            info["status"] = "completed_with_errors" if info["system_errors"] else "completed"
        except BaseException:
            info["status"] = "interrupted"
            raise
        finally:
            info["elapsed_seconds"] = round(time.monotonic() - started, 2)
            write_json(directory / "run.json", info)
    return info


async def run(input_path: Path, output: Path, *, system_factory: Callable[[], System],
              system_name: str, learn_unit="snippet", concurrency=1):
    if learn_unit not in {"snippet", "turn"} or type(concurrency) is not int or concurrency < 1:
        raise ValueError("invalid learning unit or persona concurrency")
    if output.exists():
        raise ValueError("choose a new execution directory")
    sessions, files = load_annotated_sessions(input_path, session_type=EvaluationSession)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "running", "system": system_name, "learn_unit": learn_unit,
                "persona_concurrency": concurrency, "input_files": [str(p.resolve()) for p in files],
                "sessions": [{"persona_id": s.persona_id, "session_id": s.session_id, "directory": f"sessions/{i:04d}"}
                             for i, s in enumerate(sessions)]}
    write_json(output / "run.json", manifest)
    jobs, reports = iter(enumerate(sessions)), [None] * len(sessions)
    async def worker():
        for i, session in jobs:
            reports[i] = await replay_session(session, output / manifest["sessions"][i]["directory"],
                                             system_factory(), learn_unit=learn_unit)
    workers = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(sessions)))]
    try:
        await asyncio.gather(*workers)
        manifest["status"] = "completed_with_errors" if any(r["system_errors"] for r in reports) else "completed"
        manifest["results"] = reports
    except BaseException:
        manifest["status"] = "interrupted"
        raise
    finally:
        for task in workers:
            if not task.done():
                task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        write_json(output / "run.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run", help="通过 DreamSkill 运行原始历史，保存真实 D/U/G 记录")
    execute.add_argument("--input", type=Path, required=True)
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--system-config", type=Path, required=True)
    execute.add_argument("--learn-unit", choices=["snippet", "turn"], default="snippet")
    execute.add_argument("--concurrency", type=int, default=1, help="并行人物数量；同一人物严格按顺序")
    grading = commands.add_parser("score", help="使用固定标注离线评分，不重新运行系统")
    grading.add_argument("--run", type=Path, required=True)
    grading.add_argument("--output", type=Path, required=True)
    grading.add_argument("--model", default="gpt-6.1-sol")
    grading.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="medium")
    grading.add_argument("--concurrency", type=int, default=10)
    grading.add_argument("--max-retries", type=int, choices=range(4), default=3)
    args = parser.parse_args(argv)
    if args.command == "run":
        config = load_config(args.system_config)
        config.resolve_roles(("learner", "responder"))
        result = asyncio.run(run(args.input, args.output,
            system_factory=lambda: DreamSkill(config, learn_unit=args.learn_unit), system_name="dreamskill",
            learn_unit=args.learn_unit, concurrency=args.concurrency))
    else:
        result = asyncio.run(score(args.run, args.output, CallConfig(model=args.model,
            reasoning_effort=args.reasoning_effort, concurrency=args.concurrency, max_retries=args.max_retries)))
    print(json.dumps(result, ensure_ascii=False))
    return int(result["status"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
