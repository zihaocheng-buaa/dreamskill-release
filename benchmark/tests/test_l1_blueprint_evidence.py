from benchmark.data import write_json
from benchmark.l1_synthesis.blueprint.probe_prompts import NOSKILL_TURN1_SYSTEM_PROMPT
from benchmark.tests.l1_ablate_evidence import _answer_requests, _summary


def test_empty_stopped_answer_is_excluded_before_retry_and_on_resume(tmp_path):
    directory = tmp_path / "requests"
    prompt = "Summarize the meeting."
    request = dict(reasoning_effort="low", messages=[
        dict(role="system", content=NOSKILL_TURN1_SYSTEM_PROMPT), dict(role="user", content=prompt),
    ])
    write_json(directory / "first.json", dict(request=request, finish_reason="stop", content=""))
    previous = _answer_requests(directory)
    assert previous == {}

    reply = "The team agreed to meet on Monday."
    write_json(directory / "retry.json", dict(request=request, finish_reason="stop", content=reply))
    specs = [dict(session_id="L01", phase="learning", active_slots=[dict(dimension_id="W1_1")])]
    records = {"L01": dict(prompt=dict(initial_prompt=prompt))}
    evidence = {"L01": dict(inputs=records["L01"]["prompt"], reply=reply,
                            item_checks=dict(T1=dict(status="pass"), P_W1_1=dict(status="fail")))}
    first = _summary(specs, records, evidence, tmp_path, previous)
    resumed = _summary(specs, records, evidence, tmp_path, _answer_requests(directory))
    assert first["successful_answers"] == resumed["successful_answers"] == 1
    assert first["reused_answers"] == 0 and resumed["reused_answers"] == 1
