"""Seed skills and controlled loopback deliveries for Evolution integration checks."""

import asyncio
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from dreamskill import (
    AppConfig, Candidate, DecisionRecord, LibraryState, SkillVersion, build_learning_batch, init,
)
from dreamskill.contracts.library import SkillHistoryEntry
from dreamskill.drafting import DraftInput
from dreamskill.runtime import ModelRuntime
from dreamskill.storage.runs import RunArchive
from dreamskill.verification import verify_round
from tests.integration.learning_cases import diagnosis, edit, grade, review, selection, task
from tests.runtime.local_openai import JsonResponse, RecordedHTTPRequest, chat_completion
from tests.runtime.material import model_input


def seed_library(
    tmp_path: Path,
    config: AppConfig,
    *,
    reports_body: str = "PRIOR_RULE: Always open with an executive takeaway.",
) -> LibraryState:
    seed_dir = tmp_path / "seeds"
    seed_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    for sid, (name, desc, body) in {
        "reports": (
            "Weekly Reports",
            "Use when writing supervisor status updates.",
            reports_body,
        ),
        "notes": (
            "Meeting Notes",
            "Use for product meeting notes.",
            "List owner and deadline.",
        ),
    }.items():
        p = seed_dir / f"{sid}.md"
        p.write_text(f"---\nname: {name}\ndescription: {desc}\n---\n{body}\n", encoding="utf-8")
        files[sid] = p
    return init(config, library_id="work", skill_files=files)


def config_with_urls(
    tmp_path: Path,
    url: str,
    *,
    stream: bool = False,
    concurrency: int = 2,
    repeats: int = 1,
    max_repair_attempts: int = 1,
) -> AppConfig:
    return AppConfig.model_validate(
        {
            "workspace": tmp_path / "ws",
            "defaults": {
                "base_url": url,
                "api_key_env": "VERIFY_KEY",
                "model": "model-default",
                "output_mode": "native",
                "timeout_seconds": 15,
                "max_retries": 0,
                "max_repair_attempts": max_repair_attempts,
            },
            "roles": {
                "learner": {"model": "model-learner"},
                "skill_selector": {"model": "model-selector"},
                "responder": {"model": "model-responder", "temperature": 0.2, "stream": stream},
                "response_judge": {"model": "model-judge", "reasoning_effort": "medium"},
            },
            "verification": {
                "concurrency": concurrency,
                "repeats": repeats,
                "max_candidate_rounds": 2,
            },
        }
    )


def trial_inputs(tmp_path: Path, config: AppConfig) -> tuple[DraftInput, Candidate, LibraryState]:
    library = seed_library(tmp_path, config)
    prior, notes = library.skills
    batch = build_learning_batch([
        {
            "conversation_id": "original-user-evidence",
            "messages": [
                {"message_id": "u0", "role": "user", "content": "PUBLIC_REQUEST: Report on uptime."},
                {"message_id": "a0", "role": "assistant", "content": "PUBLIC_REPLY: Detailed timeline."},
            ],
            "feedback": [{"feedback_id": "fb0", "content": "PUBLIC_FEEDBACK: Lead with metrics."}],
            "task_results": [{"content": "PUBLIC_RESULT: Delivered to supervisor."}],
        },
        {"messages": [{"message_id": "u1", "role": "user", "content": "UNRELATED_SESSION"}]},
    ])
    decision = DecisionRecord(
        **(edit(prior.name, "fb0") | {"requirements": ["Lead with key metrics."]}),
        decision_id="d0", target_skill_id=prior.skill_id, target_skill_version=prior.version,
    )
    history = SkillHistoryEntry(
        run_id="previous-run", reason="OLD_CHOICE: Include the takeaway.", evidence_refs=["earlier-ref"],
    )
    inputs = DraftInput(
        decision=decision, training_batch=batch, target_skill_id=prior.skill_id, prior_skill=prior,
        history=[history],
    )
    skill = SkillVersion(
        skill_id=prior.skill_id, version="candidate-1", name=prior.name,
        description="Use for supervisor status reports.",
        content="## Executive briefing\n- CANDIDATE_ONLY: Open with the takeaway and key metrics.",
    )
    candidate = Candidate(
        decision_id=decision.decision_id, round_number=1, call_id="draft-r1",
        skill=skill, parent_version=prior.version, change_summary="DIFF_ONLY: +lead with metrics.",
    )
    snapshot = library.snapshot.model_copy(update={
        "skills": library.snapshot.skills | {skill.skill_id: skill.version},
        "history": {prior.skill_id: [history]},
    })
    return inputs, candidate, LibraryState(snapshot=snapshot, skills=[skill, notes])


def run_round(tmp_path: Path, config: AppConfig):
    inputs, candidate, library = trial_inputs(tmp_path, config)
    archive = RunArchive.create(config.runs_dir, run_id="learn-evolution")

    async def run():
        async with ModelRuntime(config, archive=archive) as runtime:
            record = await verify_round(inputs, candidate, library, runtime, config.verification)
            return record, archive, runtime.usage

    return asyncio.run(run())


class TrialService:
    def __init__(self, *, reasoning_content: str | None = "PROVIDER_REASONING", **replies: list[Any]):
        self.reasoning_content = reasoning_content
        self.replies = {kind: deque(values) for kind, values in replies.items()}
        self.payloads: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.defaults = {
            "SkillReview": review(),
            "ValidationTaskOutput": task(),
            "SelectionReview": selection(["reports"]),
            "text": "ANSWER: Uptime was 99.9%.",
            "JudgeOutput": grade(),
            "TrialDiagnosis": diagnosis(),
        }

    def __call__(self, request: RecordedHTTPRequest) -> JsonResponse:
        body = request.body
        kind = body.get("response_format", {}).get("json_schema", {}).get("name", "text")
        self.payloads[kind].append(model_input(body))
        queue = self.replies.get(kind)
        output = queue.popleft() if queue else self.defaults[kind]
        if isinstance(output, JsonResponse):
            return output
        return JsonResponse(chat_completion(output, model=body["model"], reasoning_content=self.reasoning_content))
