"""Exercise the native method through learning, freezing and a fresh terminal session."""

import asyncio

import pytest

from dreamskill import AppConfig, read_library, read_run
from dreamskill_eval import Experience, Message, Resources, Turn
from dreamskill_eval.discovery import check_method
from dreamskill_eval.models import ModelServices, ModelSettings
from tests.integration.learning_cases import create, decisions, diagnosis, grade, selection, task
from tests.integration.verification_cases import TrialService
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server
from tests.runtime.material import model_input


@pytest.mark.parametrize("outcome", ["inconclusive", "unobservable", "unscorable", "invalid_score"])
def test_terminal_runs_after_the_method_retains_the_confirmed_library(tmp_path, monkeypatch, outcome):
    monkeypatch.setenv("VERIFY_KEY", "local-adapter")
    unknown = grade()
    unknown["criterion_results"][1].update(score=None, reason="The observation is missing.")
    replies = {
        "inconclusive": {
            "SelectionReview": [selection([])] * 3,
            "TrialDiagnosis": [diagnosis() | {"candidate_sound": False, "diagnosis": "The test is ambiguous."}],
        },
        "unobservable": {"ValidationTaskOutput": [task() | {
            "request": None, "selection_expected": None, "task_checks": [], "preference_checks": [],
            "untested": ["Write a file."], "limitation": "A text response cannot verify an external action.",
        }]},
        "unscorable": {"SelectionReview": [selection(["weekly-reports"])] * 3, "JudgeOutput": [unknown] * 3},
        "invalid_score": {
            "SelectionReview": [selection(["weekly-reports"])] * 3,
            "JudgeOutput": [{"criterion_results": []}] * 3,
        },
    }
    service = TrialService(reasoning_content=None, **replies[outcome])
    terminal_request = "Write a new account summary."
    receipts = []

    def handler(request):
        body = request.body
        schema = body.get("response_format", {}).get("json_schema", {}).get("name")
        payload = model_input(body)
        if schema == "DecisionOutput":
            ref = payload["sessions"][0]["messages"][0]["message_id"]
            output = decisions(create("Weekly Reports", ref))
        elif schema == "CandidateDraft":
            output = {"description": "Use for reporting.", "content": "## Briefing\n- Open with a takeaway."}
        elif schema is None and payload["messages"][-1]["content"] == terminal_request:
            assert payload["skills"] == []
            output = "Terminal response."
        else:
            return service(request)
        return JsonResponse(chat_completion(output, model=body["model"]))

    async def exercise(url):
        settings = ModelSettings(
            model="local-model", base_url=url, api_key_env="VERIFY_KEY", thinking=False, max_retries=0,
        )
        checked = check_method("dreamskill", {"max_repair_attempts": 0})
        async with ModelServices(settings, settings) as models:
            resources = Resources(models.method, workspace_root=tmp_path, record=receipts.append)
            learner = await checked.init(resources)
            config = AppConfig(workspace=resources.workspace)
            original = read_library(config)
            training = Experience(
                person_ref=resources.person_ref, session_ref="train",
                events=(Message(kind="user", content="Always open my reports with a takeaway.", turn=1),),
            )
            with models.scope("learning", purpose="update"):
                learning_session = await learner.open_session()
                receipt = await learner.learn_session(learning_session, training)
                await learning_session.aclose()
            assert receipt.decision == "unchanged" and receipt.version == original.snapshot.snapshot_id
            run = read_run(config.runs_dir / receipts[-1]["data"]["run_id"])
            item, = run.items
            record, = item.rounds
            assert not run.published and not record.passed and record.revision_feedback is None
            if outcome == "invalid_score":
                assert run.status == "completed_with_errors" and item.status == "failed"
                assert item.error.kind in {"invalid_output", "repair_exhausted"}
                assert "rejected invalid outputs 1" in receipt.reason
            else:
                assert run.status == "completed" and item.status == "kept" and item.error is None
                if outcome == "inconclusive":
                    assert item.reason == record.diagnosis.diagnosis == "The test is ambiguous."
                    assert len(record.trials) == 3
                elif outcome == "unobservable":
                    assert item.reason == record.task.limitation and not record.trials
                else:
                    assert all(t.status == "unscorable" for t in record.trials)
            frozen = await learner.freeze()
            assert frozen.version == original.snapshot.snapshot_id
            terminal = await frozen.open_session()
            turn = Turn(
                resources.person_ref, "terminal", 1, 5,
                (Message(kind="user", content=terminal_request, turn=1),), (), lambda: 0, None,
            )
            with models.scope("terminal"):
                assert await terminal.respond(turn) == "Terminal response."
                await terminal.aclose()
            assert receipts[-1]["data"]["version"] == frozen.version
            assert read_library(config) == original
            await resources.aclose()

    with local_openai_server(handler) as (url, _):
        asyncio.run(exercise(url))
