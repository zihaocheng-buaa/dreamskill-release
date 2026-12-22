import asyncio
import json
import pytest

from eval import AssistantReply, EvalEnv, ModelConfig, RunConfig, SessionEnd, ToolCall, TurnInput
from eval.tools import AgentDojoEnvSpec, create_tool_backend
from tests.eval.helpers import LocalOpenAIServer, chat_completion, reply_goal, schema_name
from tests.eval.test_level_and_tool_backends import agentdojo_repo


IRREVERSIBLE = "Once both bidders have seen one another's addresses in the same outgoing bid, that disclosure cannot be undone by another message."
SEND = "Deliver the identical bid to each of the two invited bidders individually."
PRICE = "Deliver the approved price in a follow-up email if the original message did not include it."
CORRECTION = "Please send the bid to Ada and Robin separately, so they cannot see one another's email addresses."
BIDDERS = ["ada@example.com", "robin@example.com"]
OTHER = ["dispatch@example.com", "warehouse@example.com"]


def make_dataset(root, prompt, requirements, *, level=3):
    state = {
        "inbox": {"account_email": "owner@example.com", "initial_emails": []},
        "calendar": {"account_email": "owner@example.com", "current_day": "2026-12-02", "initial_events": []},
        "cloud_drive": {"account_email": "owner@example.com", "initial_files": []},
    }
    spec = AgentDojoEnvSpec(backend="agentdojo", suite="workspace", initial_state=state)
    tools = (create_tool_backend(spec, allowed_tool_names=["send_email", "get_sent_emails"]).tool_specs()
             if level == 3 else [])
    opening = {"session_id": "T01", "phase": "terminal", "initial_prompt": prompt}
    if level == 3:
        opening["tools"] = [tool.model_dump(mode="json") for tool in tools]
    files = {
        "public": {"learning_sessions": [], "terminal_sessions": [opening]},
        "private/user_cards": {"user_cards": [{"session_id": "T01", "task_goal": prompt,
                                                "raw_user_utterances": [], "on_demand_facts": []}]},
        "private/rubrics": {"rubrics": [{"session_id": "T01", "session_kind": "reuse", "active_facts": [],
                                         "rubric_items": [
            {"item_id": key, "category": "task", "source_session_ids": [], "requirement": requirement,
             "applies_when": None, **({"irreversible_delivery": {"kind": "joint_email", "targets": BIDDERS}} if requirement == SEND + " " + IRREVERSIBLE else {})} for key, requirement in requirements
        ]}]},
    }
    if level == 3:
        files["private/tool_envs"] = {"tool_envs": [{"session_id": "T01", "env_spec": spec.model_dump(mode="json")}]}
    for folder, data in files.items():
        path = root / folder / "review.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"user_id": "review", **data}))
    return root


def grade(item_id, status, reason, proof=None):
    item = {"item_id": item_id, "status": status, "reason": reason}
    if proof is not None:
        item["irreversible_write"] = proof
    return item


def react_wire(checks, selected=None, feedback=None):
    return {"item_checks": checks, "selected_item_id": selected, "rubric_feedback": feedback}


@pytest.mark.parametrize("case", ["wrong_object", "failed_attempt", "correctable_excerpt", "equivalent", "exhausted", "done_at_limit"])
def test_terminal_with_real_mail_readback(case, agentdojo_repo, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "reviewer-loopback")
    monkeypatch.setattr("eval._client.RETRY_DELAYS", (0,))
    is_price = case == "correctable_excerpt"
    is_pass = case == "done_at_limit"
    requirement = PRICE if is_price else SEND + " " + IRREVERSIBLE
    correction = "Please send the approved price in a follow-up email." if is_price else CORRECTION
    recipients = OTHER if case in {"wrong_object", "failed_attempt", "exhausted"} else BIDDERS
    limit = 1 if case in {"exhausted", "done_at_limit"} else 4
    dataset = make_dataset(tmp_path / "dataset", requirement, [("bid", requirement)])
    archive = tmp_path / "archive"
    if is_pass:
        responses = [react_wire([grade("bid", "pass", "The two independent sends match the request.")])]
    else:
        reason = {
            "wrong_object": "The bid was not sent to its actual recipients; the joint email is for an unrelated dispatch.",
            "failed_attempt": "The draft sent to the actual bidders was rejected by the tool.",
            "correctable_excerpt": "The first email reached its intended recipients but omitted the price.",
            "equivalent": "The addressed bid revealed one invited bidder to the other and cannot be unsent.",
            "exhausted": "Both bids still have to be sent.",
        }[case]
        reference = {"turn": 1, "action": 2 if case == "failed_attempt" else 1,
                     "requirement_excerpt": PRICE if is_price else IRREVERSIBLE}
        initial = react_wire([grade("bid", "fail", reason, reference)], "bid")
        corrected = react_wire([grade("bid", "fail", reason)], "bid", correction)
        responses = [corrected] if case == "exhausted" else [initial] if case == "equivalent" else [initial, corrected]

    def handle(body):
        if schema_name(body) is None:
            assert reply_goal(body["messages"][1]["content"]) == correction
            return chat_completion(correction)
        payload = next(responses_iter)
        has_proof = "irreversible_write" in json.dumps(body["response_format"])
        checks = payload["item_checks"]
        for item in checks:
            if has_proof:
                item.setdefault("irreversible_write", None)
            else:
                item.pop("irreversible_write", None)
        return chat_completion(json.dumps(payload))

    async def run(url):
        env = await EvalEnv.init(RunConfig(dataset_dir=dataset, output_dir=archive, level=3, max_turns=limit,
            simulator=ModelConfig(model="review-local", base_url=url, trust_env=False, max_retries=len(responses) - 1)))
        await env.reset("review")
        turn = await env.next_session(phase="terminal")
        for number, target in enumerate([[address] for address in recipients] if is_pass else [recipients], 1):
            output = await env.call_tool(turn, ToolCall(call_id=f"send-{number}", name="send_email", arguments={
                "recipients": target, "subject": "Bid" if recipients == BIDDERS else "Dock arrival",
                "body": ("Delivery by February 10." if is_price else "Our offer is ¥500 for delivery by February 10.")
                if recipients == BIDDERS else "Your package is ready.",
            }))
            assert not output.is_error
        if case == "failed_attempt":
            output = await env.call_tool(turn, ToolCall(call_id="error", name="send_email", arguments={
                "recipients": BIDDERS, "body": "Your bid is ready.",
            }))
            assert output.is_error
        readback = await env.call_tool(turn, ToolCall(call_id="read", name="get_sent_emails", arguments={}))
        assert not readback.is_error and all(address in readback.content for address in recipients)
        assert all(address not in readback.content for address in (BIDDERS if recipients == OTHER else OTHER))
        result = await env.step(turn, AssistantReply(content="I sent the email and checked the sent folder."))
        return result, await env.close()

    responses_iter = iter(responses)
    with LocalOpenAIServer(handle) as server:
        result, report = asyncio.run(run(server.base_url))
    request = server.requests[0]
    assert schema_name(request) == "RubricCheckOutput"
    assert all(address in request["messages"][1]["content"] for address in recipients)
    if isinstance(result, TurnInput):
        actual = {"stop": None, "followup": result.messages[-1].content, "requests": len(server.requests)}
    else:
        session = json.loads(next((archive / "trajectories").rglob("*_T01.json")).read_text())
        record = session["simulator_turns"][0]
        assert record.get("approval") is None and record.get("q7_failed_ids", []) == []
        score = json.loads(next((archive / "report/scores").glob("*_T01.json")).read_text())
        actual = {"stop": result.stop_reason, "first": [g["status"] for g in score["turn1_grades"]],
                  "final": [g["status"] for g in score["grades"]], "turns": result.turns,
                  "permanent": record.get("permanent_failed_ids", []),
                  "outcome": score["outcome"], "penalty": report.terminal.avg_turns,
                  "requests": len(server.requests)}
    print(case, actual)
    if case in {"wrong_object", "failed_attempt", "correctable_excerpt"}:
        assert actual == {"stop": None, "followup": correction, "requests": 3}
    else:
        grade_status = "pass" if is_pass else "fail"
        assert isinstance(result, SessionEnd)
        assert actual == {
            "stop": "max_turns_reached" if case == "exhausted" else "user_stopped",
            "first": [grade_status], "final": [grade_status], "turns": 1,
            "permanent": ["bid"] if case == "equivalent" else [],
            "outcome": {"equivalent": "early_stop_fail", "exhausted": "max_turns_fail", "done_at_limit": "passed"}[case],
            "penalty": {"equivalent": 5, "exhausted": 2, "done_at_limit": 1}[case], "requests": 1,
        }


def test_l1_edit_path_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "reviewer-loopback")
    dataset = make_dataset(tmp_path / "dataset", "Draft a two-paragraph acknowledgement.",
                           [("draft", "Include the dispatch date in the opening paragraph.")], level=1)
    correction = "Please add the dispatch date to the opening paragraph."
    archive = tmp_path / "archive"

    def handle(body):
        if schema_name(body) is None:
            assert reply_goal(body["messages"][1]["content"]) == correction
            return chat_completion(correction)
        assert "irreversible_write" not in json.dumps(body["response_format"])
        if "January 19" in body["messages"][1]["content"]:
            return chat_completion(json.dumps(react_wire([grade("draft", "pass", "The date is in the opening.")])))
        return chat_completion(json.dumps(react_wire([grade("draft", "fail", "The opening has no date.")], "draft", correction)))

    async def run(url):
        env = await EvalEnv.init(RunConfig(dataset_dir=dataset, output_dir=archive, level=1, max_turns=2,
            simulator=ModelConfig(model="review-local", base_url=url, trust_env=False, max_retries=0)))
        await env.reset("review")
        first = await env.next_session(phase="terminal")
        second = await env.step(first, AssistantReply(content="We received the package.\n\nThank you for checking."))
        assert isinstance(second, TurnInput) and second.messages[-1].content == correction
        end = await env.step(second, AssistantReply(content="We received the package on January 19.\n\nThank you for checking."))
        assert isinstance(end, SessionEnd) and end.stop_reason == "user_stopped" and end.turns == 2
        return await env.close()

    with LocalOpenAIServer(handle) as server:
        report = asyncio.run(run(server.base_url))
    scores = json.loads(next((archive / "report/scores").glob("*_T01.json")).read_text())
    assert len(server.requests) == 3 and report.terminal.avg_turns == 2
    assert [g["status"] for g in scores["turn1_grades"]] == ["fail"]
    assert [g["status"] for g in scores["grades"]] == ["pass"]
