"""Evidence and target integrity at the withdrawal model boundary."""

import asyncio

import pytest

from dreamskill import build_learning_batch
from dreamskill.runtime import ModelRuntime
from dreamskill.storage.runs import RunArchive
from dreamskill.verification.withdrawal import audit_withdrawals
from tests.core.test_withdrawal_rules import affected, editing, library_of
from tests.integration.verification_cases import config_with_urls
from tests.runtime.local_openai import JsonResponse, chat_completion, local_openai_server
from tests.runtime.material import model_input


@pytest.mark.parametrize("bad", [
    [affected("Unknown", "A")],
    [affected("A", "Missing")],
    [affected("A", "A"), affected("A", "A")],
    [affected("B", "A")],
])
def test_audit_repairs_invalid_targets_and_source_links(tmp_path, monkeypatch, bad):
    monkeypatch.setenv("VERIFY_KEY", "test-audit")
    library = library_of("A", "B")
    batch = build_learning_batch({"messages": [{"role": "user", "content": "Forget the footnote rule."}]})
    calls = []

    def handler(req):
        calls.append(req.body)
        result = {"withdrawals": bad if len(calls) == 1 else [affected("A", "A", retire=True)]}
        return JsonResponse(body=chat_completion(result, model=req.body["model"]))

    async def exercise(url):
        config = config_with_urls(tmp_path, url)
        archive = RunArchive.create(config.runs_dir, run_id="audit-check")
        async with ModelRuntime(config, archive=archive) as runtime:
            return await audit_withdrawals(batch, library, [editing(library, i, "m0") for i in (0, 1)], runtime)

    with local_openai_server(handler) as (url, _):
        result = asyncio.run(exercise(url))
    assert result.retire == {"d0"} and len(calls) == 2
    assert result.record.status == "withdrawals_found"
    payload = model_input(calls[0])
    assert payload["edits"][0]["evidence_refs"] == ["m0"]
    assert "candidate" not in payload and "history" not in payload
