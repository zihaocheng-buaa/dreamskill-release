"""Seam tests for unified Spec #60 YAML configuration, role inheritance, and credential boundaries."""

from pathlib import Path

import pytest
import yaml

from dreamskill import (
    AppConfig,
    DataError,
    RoleConfig,
    VerificationConfig,
    init,
    load_config,
    read_library,
)
from dreamskill.config import collect_secrets, resolve_credential


def _write_yaml(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_minimal_workspace_config_loads_and_supports_init_and_read_without_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg_dir = tmp_path / "nested"
    cfg_dir.mkdir()
    cfg_path = _write_yaml(cfg_dir / "config.yaml", "workspace: my-ws\n")

    cfg = load_config(cfg_path)
    assert isinstance(cfg, AppConfig)
    assert cfg.workspace == (cfg_dir / "my-ws").resolve()
    assert cfg.libraries_dir == (cfg_dir / "my-ws" / "libraries").resolve()
    assert cfg.runs_dir == (cfg_dir / "my-ws" / "runs").resolve()
    assert cfg.verification == VerificationConfig(concurrency=3, repeats=3, max_candidate_rounds=2)

    state = init(cfg, library_id="work")
    assert state.snapshot.library_id == "work"
    assert read_library(cfg, library_id="work") == state

    empty_path = _write_yaml(cfg_dir / "empty.yaml", "{}\n")
    empty_cfg = load_config(empty_path)
    assert empty_cfg.workspace == (cfg_dir / "workspace").resolve()


def test_role_field_inheritance_independent_endpoints_and_null_overrides(tmp_path, monkeypatch):
    cfg_path = _write_yaml(
        tmp_path / "config.yaml",
        """
workspace: ws
defaults:
  base_url: https://default.example.test/v1/
  api_key_env: DEFAULT_API_KEY
  model: model-default
  temperature: 0.7
  reasoning_effort: high
  stream: true
  output_mode: tool
  timeout_seconds: 120
  max_retries: 4
  max_repair_attempts: 5
roles:
  learner:
    reasoning_effort: none
  skill_selector:
    base_url: http://127.0.0.1:8080/proxy/v1/
    api_key_env: SELECTOR_KEY
    model: model-selector
    output_mode: native
    stream: false
    max_retries: 0
    max_repair_attempts: 0
  responder:
    temperature: null
    reasoning_effort: null
  response_judge:
    base_url: https://judge.example.test/v2
    api_key_env: JUDGE_KEY
    model: model-judge
    temperature: 0
    reasoning_effort: medium
verification:
  concurrency: 6
  repeats: 2
  max_candidate_rounds: 1
""",
    )
    cfg = load_config(cfg_path)
    assert cfg.verification == VerificationConfig(concurrency=6, repeats=2, max_candidate_rounds=1)

    learner = cfg.resolve_role("learner")
    assert learner == RoleConfig(
        role="learner",
        base_url="https://default.example.test/v1",
        api_key_env="DEFAULT_API_KEY",
        model="model-default",
        temperature=0.7,
        reasoning_effort="none",
        stream=True,
        output_mode="tool",
        timeout_seconds=120.0,
        max_retries=4,
        max_repair_attempts=5,
    )

    selector = cfg.resolve_role("skill_selector")
    assert selector.base_url == "http://127.0.0.1:8080/proxy/v1"
    assert selector.api_key_env == "SELECTOR_KEY"
    assert selector.model == "model-selector"
    assert selector.output_mode == "native"
    assert selector.stream is False
    assert selector.temperature == 0.7
    assert selector.reasoning_effort == "high"
    assert selector.max_retries == 0
    assert selector.max_repair_attempts == 0

    responder = cfg.resolve_role("responder")
    assert responder.base_url == "https://default.example.test/v1"
    assert responder.model == "model-default"
    assert responder.temperature is None
    assert responder.reasoning_effort is None
    assert responder.output_mode is None
    assert responder.stream is True

    judge = cfg.resolve_role("response_judge")
    assert judge.base_url == "https://judge.example.test/v2"
    assert judge.api_key_env == "JUDGE_KEY"
    assert judge.model == "model-judge"
    assert judge.temperature == 0.0
    assert judge.reasoning_effort == "medium"
    assert judge.output_mode == "tool"

    monkeypatch.setenv("DEFAULT_API_KEY", "secret-default")
    monkeypatch.setenv("SELECTOR_KEY", "secret-selector")
    monkeypatch.delenv("JUDGE_KEY", raising=False)
    assert resolve_credential(learner) == "secret-default"
    assert resolve_credential(selector) == "secret-selector"
    with pytest.raises(DataError, match="JUDGE_KEY"):
        resolve_credential(judge)

    secrets = collect_secrets([learner, selector, responder, judge])
    assert set(secrets) == {"secret-default", "secret-selector"}
    assert cfg.configured_api_key_envs() == ("DEFAULT_API_KEY", "SELECTOR_KEY", "JUDGE_KEY")


def test_schema_defaults_apply_when_optional_fields_omitted(tmp_path):
    cfg_path = _write_yaml(
        tmp_path / "config.yaml",
        """
roles:
  skill_selector:
    base_url: https://sel.example.test
    model: sel-model
  responder:
    base_url: https://resp.example.test/v1
    model: resp-model
""",
    )
    cfg = load_config(cfg_path)
    resolved = cfg.resolve_roles(("skill_selector", "responder"))
    assert resolved["skill_selector"].api_key_env == "OPENAI_API_KEY"
    assert resolved["skill_selector"].stream is False
    assert resolved["skill_selector"].output_mode == "native"
    assert resolved["skill_selector"].timeout_seconds == 600.0
    assert resolved["skill_selector"].max_retries == 2
    assert resolved["skill_selector"].max_repair_attempts == 3
    assert resolved["skill_selector"].temperature is None
    assert resolved["skill_selector"].reasoning_effort is None
    assert resolved["responder"].output_mode is None

    with pytest.raises(DataError, match="learner"):
        cfg.resolve_role("learner")


@pytest.mark.parametrize("output_mode", ["native", "tool", None])
def test_responder_rejects_explicit_output_mode(tmp_path, output_mode):
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"roles": {"responder": {"output_mode": output_mode}}}),
        encoding="utf-8",
    )
    with pytest.raises(DataError, match="output_mode"):
        load_config(cfg_path)


@pytest.mark.parametrize(
    "legacy_key,value",
    [
        ("model", "deepseek-v4.1-flash-1017"),
        ("api_key_env", "OPENAI_API_KEY"),
        ("max_repair_attempts", 3),
        ("openai", {"base_url": "https://example.test/v1", "timeout_seconds": 30}),
        ("decision", {"libraries_dir": "libraries", "runs_dir": "runs"}),
        ("replay", {"runs_dir": "replays", "max_tasks": 2}),
        ("optimization", {"max_candidate_rounds": 2, "repeats": 1}),
        ("test_preparation", {"suites_dir": "suites"}),
        ("wildchat", {"dataset_id": "wc"}),
        ("unknown_top", 1),
    ],
)
def test_legacy_and_unknown_top_level_keys_report_specific_invalid_key(tmp_path, legacy_key, value):
    cfg_path = tmp_path / "legacy.yaml"
    cfg_path.write_text(yaml.safe_dump({legacy_key: value}), encoding="utf-8")
    with pytest.raises(DataError, match=legacy_key):
        load_config(cfg_path)


@pytest.mark.parametrize(
    "raw_yaml,expected_match",
    [
        ("workspace: a\nworkspace: b\n", "duplicate YAML key"),
        ("defaults:\n  model: a\n  model: b\n", "duplicate YAML key"),
        ("roles:\n  learner: {}\n  learner: {}\n", "duplicate YAML key"),
        ("roles:\n  learner:\n    model: a\n    model: b\n", "duplicate YAML key"),
        ("verification:\n  repeats: 1\n  repeats: 2\n", "duplicate YAML key"),
        ("roles:\n  author: {}\n", "author"),
        ("defaults:\n  unknown_field: 1\n", "unknown_field"),
        ("verification:\n  max_tasks: 2\n", "max_tasks"),
        ("1: bad-key\n", "must be strings"),
        ("null\n", "configuration"),
        ("- item\n", "configuration"),
    ],
)
def test_duplicate_unknown_and_malformed_yaml_rejected(tmp_path, raw_yaml, expected_match):
    cfg_path = _write_yaml(tmp_path / "bad.yaml", raw_yaml)
    with pytest.raises(DataError, match=expected_match):
        load_config(cfg_path)


@pytest.mark.parametrize(
    "payload",
    [
        {"workspace": None},
        {"workspace": "   "},
        {"workspace": 123},
        {"defaults": None},
        {"roles": None},
        {"roles": {"learner": None}},
        {"verification": None},
        {"defaults": {"base_url": None}},
        {"defaults": {"model": None}},
        {"defaults": {"api_key_env": None}},
        {"defaults": {"stream": None}},
        {"defaults": {"output_mode": None}},
        {"defaults": {"timeout_seconds": None}},
        {"defaults": {"max_retries": None}},
        {"defaults": {"max_repair_attempts": None}},
        {"roles": {"learner": {"model": None}}},
        {"roles": {"learner": {"stream": None}}},
        {"verification": {"enabled": None}},
        {"verification": {"concurrency": None}},
        {"verification": {"repeats": None}},
        {"verification": {"max_candidate_rounds": None}},
    ],
)
def test_null_rejected_for_non_nullable_fields(tmp_path, payload):
    cfg_path = tmp_path / "bad-null.yaml"
    cfg_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(DataError):
        load_config(cfg_path)


@pytest.mark.parametrize(
    "bad_url",
    [
        "ftp://example.test/v1",
        "https:///v1",
        "https://:443/v1",
        "https://key@example.test/v1",
        "https://user:key@example.test/v1",
        "https://@example.test/v1",
        "https://example.test/v1?key=secret",
        "https://example.test/v1?",
        "https://example.test/v1#frag",
        "https://example.test/v1#",
        "https://example.test:99999/v1",
        "  https://example.test/v1  ",
    ],
)
def test_invalid_base_url_rejected(tmp_path, bad_url):
    cfg_path = tmp_path / "bad-url.yaml"
    cfg_path.write_text(yaml.safe_dump({"defaults": {"base_url": bad_url}}), encoding="utf-8")
    with pytest.raises(DataError, match="base_url"):
        load_config(cfg_path)


@pytest.mark.parametrize(
    "raw_yaml",
    [
        "defaults:\n  temperature: -0.1\n",
        "defaults:\n  temperature: 2.01\n",
        "defaults:\n  temperature: true\n",
        "defaults:\n  temperature: '0.2'\n",
        "defaults:\n  temperature: .inf\n",
        "defaults:\n  temperature: -.inf\n",
        "defaults:\n  temperature: .nan\n",
        "defaults:\n  reasoning_effort: ultra\n",
        "defaults:\n  reasoning_effort: true\n",
        "defaults:\n  stream: 'true'\n",
        "defaults:\n  stream: 1\n",
        "defaults:\n  output_mode: json\n",
        "defaults:\n  timeout_seconds: 0\n",
        "defaults:\n  timeout_seconds: -5\n",
        "defaults:\n  timeout_seconds: true\n",
        "defaults:\n  timeout_seconds: '60'\n",
        "defaults:\n  timeout_seconds: .inf\n",
        "defaults:\n  timeout_seconds: .nan\n",
        "defaults:\n  max_retries: -1\n",
        "defaults:\n  max_retries: true\n",
        "defaults:\n  max_retries: 1.5\n",
        "defaults:\n  max_retries: '2'\n",
        "defaults:\n  max_repair_attempts: -1\n",
        "defaults:\n  max_repair_attempts: false\n",
        "defaults:\n  api_key_env: 123_BAD\n",
        "defaults:\n  api_key_env: BAD-NAME\n",
        "defaults:\n  model: '   '\n",
        "verification:\n  enabled: 0\n",
        "verification:\n  enabled: 'false'\n",
        "verification:\n  concurrency: 0\n",
        "verification:\n  concurrency: true\n",
        "verification:\n  concurrency: '4'\n",
        "verification:\n  repeats: 0\n",
        "verification:\n  repeats: false\n",
        "verification:\n  max_candidate_rounds: 0\n",
        "verification:\n  max_candidate_rounds: 3\n",
        "verification:\n  max_candidate_rounds: true\n",
    ],
)
def test_invalid_typed_values_rejected(tmp_path, raw_yaml):
    cfg_path = _write_yaml(tmp_path / "bad-val.yaml", raw_yaml)
    with pytest.raises(DataError):
        load_config(cfg_path)


def test_spec_example_yaml_resolves_all_four_roles(tmp_path):
    cfg_path = _write_yaml(
        tmp_path / "spec.yaml",
        """
workspace: workspace
defaults:
  base_url: https://api.nianfeng.tech/v1
  api_key_env: OPENAI_API_KEY
  model: deepseek-v4.1-flash-1017
  stream: true
  reasoning_effort: low
  output_mode: native
  timeout_seconds: 600
  max_retries: 2
  max_repair_attempts: 3
roles:
  learner: {}
  skill_selector: {}
  responder: {temperature: 0.2}
  response_judge: {reasoning_effort: medium}
verification:
  concurrency: 6
  repeats: 1
  max_candidate_rounds: 2
""",
    )
    cfg = load_config(cfg_path)
    roles = cfg.resolve_roles()
    assert roles["learner"].reasoning_effort == "low"
    assert roles["learner"].output_mode == "native"
    assert roles["skill_selector"].stream is True
    assert roles["responder"].temperature == 0.2
    assert roles["responder"].output_mode is None
    assert roles["response_judge"].reasoning_effort == "medium"
    assert cfg.verification == VerificationConfig(concurrency=6, repeats=1, max_candidate_rounds=2)


def test_repository_config_resolves_roles_and_workspace():
    path = Path(__file__).resolve().parents[2] / "config.yaml"
    config = load_config(path)
    assert config.workspace == path.parent / "workspace"
    learner = config.resolve_role("learner")
    assert learner.stream is True and learner.output_mode == "native"
    assert config.resolve_role("responder").output_mode is None
    assert config.resolve_role("response_judge").model == learner.model
    assert config.verification.concurrency > 1
