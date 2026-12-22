"""Withdrawals also cover skills outside the Decision pre-recall."""

import asyncio

from dreamskill import learn, read_library, read_run
from tests.integration.learning_cases import LearningService, edit
from tests.integration.test_withdrawal import seed, withdrawal
from tests.integration.verification_cases import config_with_urls
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server
from tests.runtime.material import model_input


def test_withdrawal_across_large_catalog_checks_bodies_and_preserves_unrelated_topics(tmp_path, monkeypatch):
    monkeypatch.setenv("VERIFY_KEY", "catalog-local")
    service = LearningService(edit("Reports") | {"requirements": ["Forget the footnote preference."]})
    inspected = []

    def handler(req):
        if req.body["response_format"]["json_schema"]["name"] != "SingleEditAudit":
            return service(req)
        payload = model_input(req.body)
        inspected.extend(payload["active_skills"])
        response = {"withdrawals": [withdrawal("Reports", True), withdrawal("Presentations", True)]}
        return JsonResponse(body=chat_completion(response, model=req.body["model"]))

    with local_openai_server(handler) as (url, _):
        config = config_with_urls(tmp_path, url)
        names = ["Reports", *[f"Other {i}" for i in range(19)], "Presentations"]
        initial = seed(tmp_path, config, names)
        run = asyncio.run(learn(config, conversations={
            "messages": [{"role": "user", "content": "Forget the rule from Reports."}],
        }))
    assert run.decision_recall_mode == "catalog_plus_bm25_top10"
    assert "s20" not in run.decision_inspected_skill_ids
    assert len(inspected) == 21 and inspected[-1]["content"].endswith("Use footnotes.")
    assert read_run(run.run_dir) == run
    assert run.adopted_count == 2 and len(run.residual_audit.cleanup_decision_ids) == 1
    assert read_library(config).skills == initial.skills[1:-1]
    assert read_library(config, snapshot_id=initial.snapshot.snapshot_id) == initial
