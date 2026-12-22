import asyncio
import json

import pytest
from pydantic import ValidationError

from eval._client import StructuredLLMClient
from eval.dataset import (
    PrivateRubricFile, PrivateUserCard, PrivateUserCardsFile, PublicSession, PublicTrajectory,
    RubricItem, SessionRubric, WithdrawnFact,
)
from eval.tools.base import PrivateToolEnvsFile
from eval.prompts import RUBRIC_CHECK_PROMPT
from eval.simulator import RubricCheckDecision
from eval.types import ModelConfig
from tests.eval.helpers import LocalOpenAIServer, REPO_ROOT, chat_completion


def test_runtime_uses_canonical_terms():
    retired = (
        "UGST", "WTA", "User Speaker", "focus_friction", "wta_winner_id", "subgoal_states",
        '"met"', "'met'", '"unmet"', "'unmet'", "turn1_blind", "final_trajectory",
        "BottleneckDecision", "SpeakerOutput", "SubgoalState", "disclosure_channel", "reactive_turn2",
        "explicit_turn1", "embedded_in_draft", "passive_taboos", "forgotten_fact", "known_facts_if_asked",
        "active_persona_facts", "scenario_type", "session_role", "out_of_scope_control", "positive_reuse",
        "updated_reuse", "PrivateAcceptance", "AcceptanceCriterion", "rule_changes", "RuleChange",
        "validation_alias", "private/acceptance",
    )
    files = sorted((REPO_ROOT / "src/eval").rglob("*.py"))
    files.append(REPO_ROOT / "benchmark/interactive_prompts.py")
    for path in files:
        source = path.read_text(encoding="utf-8")
        assert not (found := [term for term in retired if term in source]), (path, found)


def test_disk_round_trip_preserves_domain_names_and_omits_empty_optional_fields():
    public = PublicSession(session_id="s", phase="learning", initial_prompt="Write a note.")
    card = PrivateUserCard(session_id="s", task_goal="Get a note", on_demand_facts=[], raw_user_utterances=[])
    assert set(public.model_dump()) == {"session_id", "phase", "initial_prompt"}
    assert set(card.model_dump()) == {"session_id", "task_goal", "raw_user_utterances", "on_demand_facts"}
    payload = {
        "user_id": "u1", "rubrics": [{
            "session_id": "s", "session_kind": "teach_or_evolve", "active_facts": [],
            "rubric_items": [{
                "item_id": "t1", "category": "task", "requirement": "Write a note",
                "applies_when": None, "source_session_ids": [],
            }],
        }],
    }
    assert PrivateRubricFile.model_validate_json(json.dumps(payload)).model_dump() == payload

    rubric = payload["rubrics"][0]
    for model, data, required in [
        (PrivateUserCard, card.model_dump(), "on_demand_facts"),
        (SessionRubric, rubric, "active_facts"),
        (RubricItem, rubric["rubric_items"][0], "source_session_ids"),
    ]:
        with pytest.raises(ValidationError) as exc:
            model.model_validate_json(json.dumps({k: v for k, v in data.items() if k != required}))
        assert [(err["loc"], err["type"]) for err in exc.value.errors()] == [((required,), "missing")]


@pytest.mark.parametrize(("model", "key"), [
    (model, key)
    for model, retired_keys in (
        (PublicTrajectory, ["persona_id"]), (PrivateUserCardsFile, ["persona_id"]),
        (PrivateToolEnvsFile, ["persona_id"]), (PrivateRubricFile, ["persona_id", "acceptances"]),
        (PublicSession, ["session_kind", "session_role", "scenario_type", "disclosure_channel"]),
        (PrivateUserCard, ["session_role", "rule_changes", "known_facts_if_asked", "passive_taboos"]),
        (WithdrawnFact, ["forgotten_fact"]),
        (SessionRubric, ["criteria", "disclosure_channel", "active_persona_facts", "scenario_type"]),
        (RubricItem, ["criterion_id", "criterion"]),
    )
    for key in retired_keys
])
def test_disk_contract_rejects_retired_keys_as_unknown(model, key):
    with pytest.raises(ValidationError) as exc:
        model.model_validate_json(json.dumps({key: None}))
    assert any(err["loc"] == (key,) and err["type"] == "extra_forbidden" for err in exc.value.errors())


@pytest.mark.parametrize("kind", [
    "introduce", "update", "forget", "positive_reuse", "updated_reuse", "forgetting", "out_of_scope_control",
    "explicit_turn1", "embedded_in_draft", "reactive_turn2",
])
def test_session_kind_rejects_retired_labels(kind):
    with pytest.raises(ValidationError) as exc:
        SessionRubric.model_validate_json(json.dumps({"session_kind": kind}))
    assert any(err["loc"] == ("session_kind",) and err["type"] == "literal_error" for err in exc.value.errors())


def test_rubric_check_wire_schema_enforces_withdrawn_fact_limit(monkeypatch):
    schema = RubricCheckDecision.model_json_schema()
    assert schema["properties"]["misused_withdrawn_facts"]["maxItems"] == 1
    with pytest.raises(ValidationError, match="too_long"):
        RubricCheckDecision.model_validate({
            "item_checks": [{"item_id": "t1", "reason": "ok", "status": "pass"}],
            "misused_withdrawn_facts": ["Fact A", "Fact B"],
            "selected_item_id": None,
            "rubric_feedback": "Drop both.",
        })

    seen_schemas: list[dict] = []
    monkeypatch.setenv("EVAL_TERM_TEST_KEY", "term-test-key")

    def handler(body: dict) -> dict:
        seen_schemas.append(body["response_format"]["json_schema"]["schema"])
        return chat_completion(
            json.dumps({
                "item_checks": [{"item_id": "t1", "reason": "ok", "status": "pass"}],
                "misused_withdrawn_facts": ["Fact A", "Fact B"],
                "selected_item_id": None,
                "rubric_feedback": "Drop both.",
            })
        )

    async def _call():
        with LocalOpenAIServer(handler) as server:
            config = ModelConfig(
                model="sim-model",
                base_url=server.base_url,
                api_key_env="EVAL_TERM_TEST_KEY",
                max_retries=0,
                stream=False,
            )
            async with StructuredLLMClient(config) as client:
                return await client.call_structured(RUBRIC_CHECK_PROMPT, {"turn_index": 1}, RubricCheckDecision)

    parsed, err, _meta, _usage = asyncio.run(_call())
    assert parsed is None
    assert err is not None and "too_long" in err
    assert seen_schemas[0]["properties"]["misused_withdrawn_facts"]["maxItems"] == 1
