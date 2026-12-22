"""Public experiment configuration, method discovery and offline planning."""

import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

from dreamskill.cli import main
from dreamskill_eval import Experiment
from eval import RunConfig
from eval.types import default_max_turns
from eval.tools.base import AGENTDOJO_REPO, VITABENCH_REPO
from tests.eval.helpers import LocalOpenAIServer, REAL_DATASET_DIR, REPO_ROOT
from tests.eval.test_installed_wheel import installed_eval


__all__ = ["installed_eval"]


EXTENSION = """from dreamskill_eval import MethodSettings
from pydantic import Field

class SummaryMethod:
    class Settings(MethodSettings):
        max_words: int = Field(default=800, gt=0)
        labels: list[str] = []
        options: dict = {}

    version = "1.2"
    requires = ("json",)

    @staticmethod
    async def init(settings, resources):
        settings.labels.append(resources.name)
        return SummaryMethod(settings, resources)

    def __init__(self, settings, resources):
        self.settings = settings
        self.resources = resources

    def summarize(self, text):
        return " ".join(text.split()[:self.settings.max_words])

class Unavailable(SummaryMethod):
    requires = ("missing_lab_sdk_for_test",)

class Incomplete:
    Settings = MethodSettings
    version = "0.1"
"""


@pytest.fixture
def definition(tmp_path, monkeypatch):
    root = tmp_path / "lab data"
    root.mkdir()
    (root / "L1").symlink_to(REAL_DATASET_DIR, target_is_directory=True)
    package = tmp_path / "my_lab"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "summary.py").write_text(EXTENSION)
    monkeypatch.syspath_prepend(str(tmp_path))
    return {
        "dataset": "lab-v1", "dataset_dir": "lab data", "output_dir": "results",
        "models": {
            "method": {"model": "local", "thinking": False},
            "simulator": {"model": "user", "reasoning_effort": "low"},
        },
        "cases": [{"level": 1, "user_id": "590", "terminal_session_ids": ["pm2:590:t02"]}],
        "methods": {"my_summary": {"entry": "my_lab.summary:SummaryMethod"}},
    }


def check_both(tmp_path, capsys, definition, expected):
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(definition))
    experiment = Experiment.load(path)
    checked = experiment.check()
    assert main(["eval", "check", str(path)]) == expected
    output = capsys.readouterr()
    assert output.err == ""
    assert json.loads(output.out) == checked.to_dict()
    assert checked.ok == (expected == 0)
    assert "sensitive-sentinel" not in output.out + repr(checked)
    return experiment, checked


def test_external_method_and_real_run_config(tmp_path, definition, capsys, monkeypatch):
    monkeypatch.setenv("OFFLINE_TEST_KEY", "sensitive-sentinel")
    with LocalOpenAIServer(lambda body: pytest.fail("unexpected model call")) as server:
        definition["models"]["method"].update(base_url=server.base_url, api_key_env="OFFLINE_TEST_KEY")
        definition["models"]["simulator"]["base_url"] = server.base_url
        exp, checked = check_both(tmp_path, capsys, definition, 0)
        assert not server.requests
    assert exp.output_dir == tmp_path / "results" and not exp.output_dir.exists()
    assert exp.models.method.thinking is False and exp.models.simulator.reasoning_effort == "low"
    method = checked.methods["my_summary"]
    assert method.version == "1.2" and method.settings.max_words == 800
    assert checked.to_dict()["total"] == {"trajectories": 1, "learning": 1, "terminal": 1, "interactions": 2}
    case, = checked.cases
    config = RunConfig(**case.run_kwargs(exp.dataset_dir), output_dir=exp.output_dir, simulator=exp.models.simulator)
    assert config.user_ids == ("590",) and config.terminal_session_ids == {"590": ("pm2:590:t02",)}
    definition["methods"]["my_summary"]["max_words"] = 2
    _, checked = check_both(tmp_path, capsys, definition, 0)
    method = checked.methods["my_summary"]
    first = asyncio.run(method.init(tmp_path / "first"))
    second = asyncio.run(method.init(tmp_path / "second"))
    assert first.summarize("one two three") == "one two"
    assert first.resources == tmp_path / "first" and first.settings.labels == ["first"]
    assert second.settings.labels == ["second"] and method.settings.labels == []


@pytest.mark.parametrize("level", [1, 2, 3])
def test_standalone_turn_limit(level, tmp_path):
    fields = dict(dataset_dir=tmp_path, output_dir=tmp_path / "run", simulator={"model": "sim"}, level=level)
    assert RunConfig(**fields).max_turns == default_max_turns(level) == 8
    assert RunConfig(**fields, max_turns=7).max_turns == 7


@pytest.mark.parametrize(("yaml_limit", "override"), [(12, 7), (7, 12)])
def test_experiment_turn_limit_precedence(tmp_path, definition, capsys, yaml_limit, override):
    assert Experiment(**definition).max_turns == 8
    assert Experiment(**definition, max_turns=override).max_turns == override
    exp, checked = check_both(tmp_path, capsys, definition, 0)
    assert exp.max_turns == checked.to_dict()["max_turns"] == 8
    definition["max_turns"] = yaml_limit
    exp, checked = check_both(tmp_path, capsys, definition, 0)
    assert exp.max_turns == checked.to_dict()["max_turns"] == yaml_limit
    path = tmp_path / "experiment.yaml"
    exp = Experiment.load(path, max_turns=override)
    assert exp.max_turns == override
    assert main(["eval", "check", str(path), "--max-turns", str(override)]) == 0
    assert json.loads(capsys.readouterr().out) == exp.check().to_dict()


@pytest.mark.parametrize("command", ["check", "run"])
def test_turn_limit_help(command, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["eval", command, "--help"])
    assert exc.value.code == 0
    assert "YAML default or 8" in capsys.readouterr().out


@pytest.mark.parametrize("invalid", [True, 7.0, "7", 0, -1])
def test_experiment_rejects_invalid_turn_limits(tmp_path, definition, capsys, invalid):
    with pytest.raises(ValueError, match="max_turns"):
        Experiment(**definition, max_turns=invalid)
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(definition))
    with pytest.raises(ValueError, match="max_turns"):
        Experiment.load(path, max_turns=invalid)
    definition["max_turns"] = invalid
    path.write_text(yaml.safe_dump(definition))
    with pytest.raises(ValueError, match="max_turns"):
        Experiment.load(path)
    assert main(["eval", "check", str(path)]) == 1
    assert "max_turns" in capsys.readouterr().err


def test_all_people_full_users_and_order(tmp_path, definition, capsys):
    person, = definition.pop("cases")
    exp, all_people = check_both(tmp_path, capsys, definition, 0)
    assert [c.user_id for c in all_people.cases] == ["590", "671"]
    assert all(c.run_kwargs(exp.dataset_dir)["terminal_session_ids"] is None for c in all_people.cases)
    person.pop("terminal_session_ids")
    definition.update(cases=[person], repeats=2)
    _, full = check_both(tmp_path, capsys, definition, 0)
    assert full.cases == all_people.cases[:1]
    assert full.to_dict()["total"] == {"trajectories": 2, "learning": 2, "terminal": 4, "interactions": 6}
    person["terminal_session_ids"] = ["pm2:590:t02", "pm2:590:t01"]
    _, ordered = check_both(tmp_path, capsys, definition, 0)
    assert ordered.cases[0].terminal_session_ids == ("pm2:590:t01", "pm2:590:t02")
    assert ordered.cases[0].subset


@pytest.mark.parametrize("ids,reason", [
    (["pm2:590:t01"] * 2, "duplicate"),
    (["pm2:671:t01"], "unknown"),
    (["pm2:590:s01"], "unknown"),
    (["sensitive-sentinel"], "unknown"),
])
def test_invalid_terminal_selection_has_no_partial_totals(tmp_path, definition, capsys, ids, reason):
    definition["cases"].append({"level": 1, "user_id": "671"})
    definition["cases"][0]["terminal_session_ids"] = ids
    _, checked = check_both(tmp_path, capsys, definition, 1)
    assert reason in checked.errors[0] and "L1/590" in checked.errors[0]
    assert checked.to_dict()["total"] is None


def test_builtins_missing_methods_bad_parameters_and_dependencies(tmp_path, definition, capsys):
    definition["methods"].update({
        "current_session": {}, "not_integrated": {}, "full_history": {"max_history_typo": "sensitive-sentinel"},
        "needs_sdk": {"entry": "my_lab.summary:Unavailable"},
        "incomplete": {"entry": "my_lab.summary:Incomplete"},
        "wrong": {"entry": "my_lab.summary:Missing"},
        "typo": {"entry": "my_lab.summary:SummaryMethod", "max_word": "sensitive-sentinel"},
        "bad": {"entry": "my_lab.summary:SummaryMethod", "max_words": -1},
    })
    _, result = check_both(tmp_path, capsys, definition, 1)
    methods = result.to_dict()["methods"]
    assert {name for name, data in methods.items() if data["available"]} == {"my_summary", "current_session"}
    assert "missing_lab_sdk_for_test" in str(methods["needs_sdk"]["errors"])
    assert "max_history_typo" in str(methods["full_history"]["errors"])
    assert "max_word" in str(methods["typo"]["errors"])
    assert "max_words" in str(methods["bad"]["errors"])
    with pytest.raises(ValueError):
        asyncio.run(result.methods["needs_sdk"].init(tmp_path))


@pytest.mark.parametrize("opts", [
    {"entry": "https://user:sensitive-sentinel@domain.invalid/v1"},
    {"options": {"api_key": "sensitive-sentinel"}},
    {"options": {"url": "https://domain.invalid/?key=sensitive-sentinel"}},
])
def test_unsafe_method_options_are_not_disclosed(tmp_path, definition, capsys, opts):
    definition["methods"]["my_summary"].update(opts)
    experiment, result = check_both(tmp_path, capsys, definition, 1)
    assert "sensitive-sentinel" not in repr(experiment)
    assert result.methods["my_summary"].settings is None


@pytest.mark.parametrize("key", [
    "api_key", "apiKey", "access_token", "Authorization", "X-API-Key", "accessToken",
    "X-Auth-Token", "secret_key", "refresh_token", "client_secret", "x-amz-security-token",
    "api_keys", "accessTokens", "api-keys", "cookies", "token", "tokens", "auth_tokens",
    "sessionTokens", "REFRESH-TOKENS", "openai_api_keys", "github_token", "X-Auth-Tokens",
    "azure_ad_token", "id_token", "bot_token", "azureAdTokens", "ID-Tokens", "bot_tokens",
])
def test_nested_credentials_are_rejected_before_report(tmp_path, definition, capsys, key):
    value = ["sensitive-sentinel"] if key.lower().endswith("s") else "sensitive-sentinel"
    definition["methods"]["my_summary"]["options"] = {"clients": [{key: value}]}
    experiment, checked = check_both(tmp_path, capsys, definition, 1)
    assert "sensitive-sentinel" not in repr(experiment)
    assert f"settings.options.clients[0].{key}" in checked.errors[0]
    assert checked.methods["my_summary"].settings is None


def test_public_token_limits_and_env_names(tmp_path, definition, capsys):
    options = {
        "max_tokens": 100, "token_limit": 20, "max_history_tokens": 200, "max_completion_tokens": 50,
        "cost_per_token": 0.001, "eos_token": "<end>", "apiKeyEnv": "LAB_KEY", "access_token_env": "LAB_TOKEN",
    }
    definition["methods"]["my_summary"]["options"] = options
    _, checked = check_both(tmp_path, capsys, definition, 0)
    assert checked.to_dict()["methods"]["my_summary"]["settings"]["options"] == options


def test_output_parent_cannot_be_a_file_or_inside_a_linked_level(tmp_path, definition, capsys):
    file = tmp_path / "file"
    file.write_text("unchanged")
    external = tmp_path / "external"
    external.mkdir()
    for path, expected in (
        (tmp_path / "lab data/L1/results", 1), (file, 1), (file / "a/b", 1),
        (external, 0), (external / "future", 0),
    ):
        definition["output_dir"] = str(path)
        _, checked = check_both(tmp_path, capsys, definition, expected)
        if expected:
            assert "output_dir" in checked.errors[0]
    assert not (REAL_DATASET_DIR / "results").exists()
    assert not list(external.iterdir()) and file.read_text() == "unchanged"


def test_output_checks_level_identity_on_case_sensitive_and_insensitive_filesystems(tmp_path, definition, capsys):
    level = tmp_path / "dataset/L1"
    level.mkdir(parents=True)
    for part in ("public", "private"):
        (level / part).symlink_to(REAL_DATASET_DIR / part, target_is_directory=True)
    alias = level.with_name("l1")
    alias.mkdir(exist_ok=True)
    output = alias / "next/results"
    definition.update(dataset_dir=str(level.parent), output_dir=str(output))
    _, checked = check_both(tmp_path, capsys, definition, int(alias.samefile(level)))
    if alias.samefile(level):
        assert "output_dir" in checked.errors[0]
    assert not output.parent.exists()


@pytest.mark.parametrize("all_users", [False, True])
def test_missing_input_identifies_the_file(tmp_path, definition, capsys, all_users):
    root = tmp_path / "incomplete/L1"
    for source in REAL_DATASET_DIR.rglob("*.json"):
        relative = source.relative_to(REAL_DATASET_DIR)
        if relative.as_posix() != "private/rubrics/590.json":
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).symlink_to(source)
    definition["dataset_dir"] = "incomplete"
    if all_users:
        definition.pop("cases")
    _, checked = check_both(tmp_path, capsys, definition, 1)
    assert "private/rubrics/590.json" in checked.errors[0]
    assert checked.to_dict()["total"] is None


def test_full_level_only_names_the_missing_backend(tmp_path, definition):
    repos = {"AGENTDOJO_REPO": AGENTDOJO_REPO, "VITABENCH_REPO": VITABENCH_REPO}
    if not all(os.path.isdir(os.environ.get(key, path)) for key, path in repos.items()):
        pytest.skip("both local backend checkouts are required")
    root = shutil.copytree(REAL_DATASET_DIR, tmp_path / "mixed/L3")
    (root / "private/tool_envs").mkdir()
    agent = {
        "backend": "agentdojo", "suite": "workspace",
        "initial_state": {
            "inbox": {"account_email": "user@example.com", "initial_emails": []},
            "calendar": {"account_email": "user@example.com", "current_day": "2026-12-02", "initial_events": []},
            "cloud_drive": {"account_email": "user@example.com", "initial_files": []},
        },
    }
    vita = {"backend": "vitabench", "domains": ["ota"], "initial_state": {"location": []}}
    for user, tool, spec in [("590", "get_current_day", agent), ("671", "address_to_longitude_latitude", vita)]:
        path = root / f"public/{user}.json"
        trajectory = json.loads(path.read_text())
        session = trajectory["learning_sessions"][0]
        session["tools"] = [{"name": tool, "description": "Read.", "parameters": {"type": "object"}}]
        path.write_text(json.dumps(trajectory))
        entry = {"session_id": session["session_id"], "env_spec": spec}
        (root / f"private/tool_envs/{user}.json").write_text(json.dumps({"user_id": user, "tool_envs": [entry]}))
    rubric_file = root / "private/rubrics/590.json"
    rubrics = json.loads(rubric_file.read_text())
    rubrics["rubrics"][0]["rubric_items"][1]["teaching_note"] = "Keep this style."
    rubric_file.write_text(json.dumps(rubrics))
    definition.pop("cases")
    definition["dataset_dir"] = "mixed"
    path = tmp_path / "mixed.yaml"
    path.write_text(yaml.safe_dump(definition))
    for key in repos:
        packages = os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")])
        env = dict(os.environ, PYTHONPATH=packages, **{key: str(tmp_path / "missing")})
        result = subprocess.run([Path(sys.executable).with_name("dreamskill"), "eval", "check", path],
                                cwd=tmp_path, text=True, capture_output=True, env=env)
        assert result.returncode == 1 and not result.stderr
        data = json.loads(result.stdout)
        assert data["total"]["trajectories"] == 2
        error, = data["errors"]
        for name in repos:
            assert (name.removesuffix("_REPO").lower() in error) == (key == name)


@pytest.mark.parametrize("fragment", [
    "repeats: 0", "repeats: true", "cases: []", "methods: {}", "api_key: sensitive-sentinel",
    "dataset: lab-v1\ndataset: sensitive-sentinel", "extra: [sensitive-sentinel",
    "models: {method: {model: pa, thinking: false, base_url: 'https://a:sensitive-sentinel@host/'}}",
    "models: {simulator: {model: user, thinking: false, api_key: sensitive-sentinel}}",
    "methods: {my_summary: {max_words: .inf}}",
])
def test_load_errors_are_sanitized(tmp_path, capsys, definition, fragment):
    path = tmp_path / "invalid.yaml"
    for key in fragment.splitlines():
        definition.pop(key.partition(":")[0], None)
    path.write_text(yaml.safe_dump(definition) + fragment + "\n")
    with pytest.raises(ValueError) as exc:
        Experiment.load(path)
    assert main(["eval", "check", str(path)]) == 1
    output = capsys.readouterr()
    assert not output.out and json.loads(output.err)["errors"] == [str(exc.value)]
    assert "sensitive-sentinel" not in output.err


def test_release_name_and_path_are_independent(tmp_path, definition, capsys, monkeypatch):
    path = tmp_path / "local.yaml"
    definition.pop("dataset_dir")
    path.write_text(yaml.safe_dump(definition))
    root = tmp_path / "lab data"
    monkeypatch.setenv("DREAMSKILL_EVAL_DATASET_DIR", str(root))
    assert Experiment.load(path).check().ok
    missing = tmp_path / "missing"
    blocked = Experiment.load(path, dataset_dir=missing).check()
    assert not blocked.ok and str(missing) in blocked.errors[0]
    assert main(["eval", "check", str(path), "--dataset-dir", str(missing)]) == 1
    assert json.loads(capsys.readouterr().out) == blocked.to_dict()
    pilot = Experiment.load(REPO_ROOT / "benchmark/archive/configs/flash-15.yaml.archived", dataset_dir=root).check()
    assert not pilot.ok and "release mismatch" in pilot.errors[0]
    assert len(pilot.methods) == 10 and pilot.to_dict()["total"] is None
    definition["cases"] = "flash-15"
    _, blocked = check_both(tmp_path, capsys, definition, 1)
    assert "DreamSkill-150-r1" in blocked.errors[0]


def test_r3_rejects_other_data_even_with_a_matching_directory_name(tmp_path, definition, capsys):
    root = tmp_path / "DreamSkill-100-r3"
    (tmp_path / "lab data").rename(root)
    definition.update(dataset=root.name, dataset_dir=root.name)
    _, subset = check_both(tmp_path, capsys, definition, 1)
    assert any("L1 release mismatch" in message for message in subset.errors)
    definition["cases"] = "all"
    (root / "L3").mkdir()
    _, all_cases = check_both(tmp_path, capsys, definition, 1)
    assert any("L2 release mismatch" in message for message in all_cases.errors)
    assert any("does not include L3" in message for message in all_cases.errors)
    assert not (tmp_path / "results").exists()


def test_three_level_r3_requires_l3_and_checks_it_for_subsets(tmp_path, definition, capsys):
    definition.update(dataset="DreamSkill-150-r3", cases="all")
    _, incomplete = check_both(tmp_path, capsys, definition, 1)
    assert any("L3 release mismatch" in message for message in incomplete.errors)
    assert any("missing directory" in message and "L3" in message for message in incomplete.errors)

    root = tmp_path / "lab data" / "L3"
    for part in ("public", "private/rubrics", "private/user_cards", "private/tool_envs"):
        (root / part).mkdir(parents=True)
        (root / part / "other.json").write_text("{}")
    definition["cases"] = [{"level": 3, "user_id": "other"}]
    _, subset = check_both(tmp_path, capsys, definition, 1)
    assert len(subset.errors) == 1 and "L3 release mismatch" in subset.errors[0]
    assert not (tmp_path / "results").exists()


def test_installed_check_outside_checkout(tmp_path, installed_eval, definition):
    python, env = installed_eval
    path = tmp_path / "local.yaml"
    path.write_text(yaml.safe_dump(definition))
    script = """import json, sys
from pathlib import Path
import dreamskill_eval
from dreamskill_eval import Experiment
from dreamskill_eval.methods.full_history import Method

repo = Path(sys.argv[1])
assert Path(dreamskill_eval.__file__).is_relative_to(Path(sys.prefix))
assert not any(Path(p).resolve().is_relative_to(repo) for p in sys.path)
assert not {"examples", "benchmark", "mem0", "autoskill", "skillopt"} & sys.modules.keys()
plan = Experiment.load("local.yaml").check()
assert plan.ok and plan.methods["my_summary"].settings.max_words == 800
assert not {"examples", "benchmark", "mem0", "autoskill", "skillopt"} & sys.modules.keys()
print(json.dumps(plan.to_dict()))
"""
    assert not tmp_path.is_relative_to(REPO_ROOT)
    env = dict(env, PYTHONPATH=str(tmp_path))
    cli = subprocess.run([python.with_name("dreamskill"), "eval", "check", path], cwd=tmp_path, env=env,
                         check=True, text=True, capture_output=True)
    api = subprocess.run([python, "-c", script, str(REPO_ROOT)], cwd=tmp_path, env=env,
                         check=True, text=True, capture_output=True)
    assert json.loads(cli.stdout) == json.loads(api.stdout)


def test_preflight_blocks_every_method_before_any_requests(tmp_path, definition, capsys, monkeypatch):
    package = tmp_path / "my_lab" / "summary.py"
    package.write_text(EXTENSION + """
class NeedsIndex(SummaryMethod):
    @staticmethod
    def preflight(settings):
        settings.labels.append("private copy")
        return ("missing local index",) if settings.max_words == 800 else ()

class BrokenHook(SummaryMethod):
    @classmethod
    def preflight(cls, settings):
        raise OSError("sensitive-sentinel")
""")
    monkeypatch.delitem(sys.modules, "my_lab.summary", raising=False)
    monkeypatch.delitem(sys.modules, "my_lab", raising=False)
    monkeypatch.setenv("TEST_MODEL_KEY", "test-secret")
    with LocalOpenAIServer(lambda body: pytest.fail("unexpected request")) as server:
        definition["methods"] = {
            "current_session": {}, "needs_index": {"entry": "my_lab.summary:NeedsIndex"},
            "broken": {"entry": "my_lab.summary:BrokenHook"},
        }
        for config in definition["models"].values():
            config.update(base_url=server.base_url, api_key_env="TEST_MODEL_KEY")
        experiment, checked = check_both(tmp_path, capsys, definition, 1)
        assert checked.methods["needs_index"].errors == ("missing local index",)
        assert checked.methods["needs_index"].settings.labels == []
        assert "OSError" in checked.methods["broken"].errors[0]
        with pytest.raises(ValueError, match="missing local index"):
            asyncio.run(experiment.run(first=True))
        assert main(["eval", "run", str(tmp_path / "experiment.yaml")]) == 1
        assert "missing local index" in capsys.readouterr().err
        assert not server.requests and not experiment.output_dir.exists()
