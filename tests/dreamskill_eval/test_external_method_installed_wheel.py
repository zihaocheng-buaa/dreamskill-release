"""Run the independent summary example through an isolated wheel installation."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys

import pytest

from tests.eval import helpers as wire
from tests.eval.helpers import REPO_ROOT


EXAMPLE = REPO_ROOT / "examples/external_method"
KEY = "local-summary-demo"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def write_row(path, data):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(data) + "\n")


@pytest.fixture(scope="module")
def installed_external_method(tmp_path_factory):
    root = tmp_path_factory.mktemp("external-method-wheel")
    assert not root.is_relative_to(REPO_ROOT)
    source, sample, dist = root / "framework-source", root / "sample", root / "dist"
    source.mkdir()
    dist.mkdir()
    for name in ("pyproject.toml", "uv.lock", ".python-version"):
        shutil.copyfile(REPO_ROOT / name, source / name)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "dist", ".venv")
    shutil.copytree(REPO_ROOT / "src", source / "src", ignore=ignore)
    shutil.copytree(EXAMPLE, sample, ignore=ignore)
    for path in sorted(p for tree in (source, sample) for p in tree.rglob("*") if p.is_file()):
        write_row(root / "sha256.jsonl", {"file": str(path.relative_to(root)), "sha256": sha256(path.read_bytes()).hexdigest()})

    environment = root / "wheel-env"
    uv = shutil.which("uv")
    assert uv is not None
    home = root / "home"
    home.mkdir()
    env = {
        "PATH": os.defpath, "HOME": str(home), "TMPDIR": str(root), "NO_PROXY": "*", "no_proxy": "*",
        "UV_PROJECT_ENVIRONMENT": str(environment),
        "UV_CACHE_DIR": os.environ.get("UV_CACHE_DIR") or str(Path.home() / ".cache/uv"),
        "SUMMARY_DEMO_KEY": KEY,
    }

    def run(label, *command, expected=0):
        args = [os.fspath(arg) for arg in command]
        result = subprocess.run(args, cwd=root, env=env, text=True, capture_output=True, timeout=90)
        write_row(root / "commands.jsonl", {"label": label, "argv": args, "cwd": str(root), "exit": result.returncode})
        (root / f"{label}.stdout").write_text(result.stdout, encoding="utf-8")
        (root / f"{label}.stderr").write_text(result.stderr, encoding="utf-8")
        assert result.returncode == expected, (args, result.stdout, result.stderr)
        return result

    for label, project in (("framework", source), ("sample", sample)):
        run(f"build-{label}", uv, "--no-config", "build", "--offline", "--wheel", "--python", sys.executable,
            "--project", project, "--out-dir", dist)
    run("install-runtime", uv, "--no-config", "sync", "--offline", "--project", source, "--locked", "--no-dev",
        "--no-install-project", "--python", sys.executable)
    python = environment / "bin/python"
    framework, = dist.glob("dreamskill-*.whl")
    external, = dist.glob("dreamskill_summary_example-*.whl")
    for wheel in (framework, external):
        write_row(root / "sha256.jsonl", {"file": str(wheel.relative_to(root)), "sha256": sha256(wheel.read_bytes()).hexdigest()})
    run("install-framework", uv, "--no-config", "pip", "install", "--offline", "--no-deps", "--python", python, framework)
    return root, sample, python, external, uv, env, run


@contextmanager
def local_demo(root, sample, python, env):
    work = root / "demo"
    command = [str(python), "-I", str(sample / "serve_demo.py"), str(work)]
    write_row(root / "commands.jsonl", {"label": "serve-demo", "argv": command, "cwd": str(root)})
    with (root / "service.stderr").open("w", encoding="utf-8") as stderr:
        with subprocess.Popen(command, cwd=root, env=env, text=True, stdout=subprocess.PIPE, stderr=stderr) as service:
            try:
                assert select.select([service.stdout], [], [], 15)[0], "Local demo did not start"
                ready = service.stdout.readline().strip()
                assert ready == str(work / "demo.yaml"), (ready, (root / "service.stderr").read_text())
                yield work
            finally:
                service.terminate()
                service.wait(timeout=10)


def assert_legacy_imports(root, python, run):
    run("standalone-eval", python, "-I", "-c", """
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import pkgutil
import sys
import eval

assert sys.version_info[:2] == (3, 12)
assert Path(eval.__file__).is_relative_to(sys.prefix)
for mod in pkgutil.walk_packages(eval.__path__, 'eval.'):
    import_module(mod.name)
assert not {'dreamskill', 'dreamskill_eval', 'benchmark', 'examples', 'my_lab', 'tests'} & sys.modules.keys()
assert all(find_spec(name) is None for name in ('agentdojo', 'vita', 'autoskill', 'skillopt', 'mem0', 'my_lab'))
print(eval.__file__)
""")
    legacy = root / "legacy"
    benchmark = legacy / "benchmark"
    benchmark.mkdir(parents=True)
    noskill = legacy / "noskill.py"
    shutil.copyfile(REPO_ROOT / "examples/noskill.py", noskill)
    for name in ("__init__", "evaluate", "client", "data", "judge", "prompts", "systems"):
        shutil.copyfile(REPO_ROOT / "benchmark" / f"{name}.py", benchmark / f"{name}.py")
    assert "NoSkill baseline" in run("legacy-noskill", python, "-I", noskill, "--help").stdout
    legacy_help = run("legacy-dug", python, "-I", "-c", """
from pathlib import Path
import sys

sys.path.insert(0, sys.argv.pop(1))
from benchmark.evaluate import main
import dreamskill

assert Path(dreamskill.__file__).is_relative_to(sys.prefix)
assert 'dreamskill_eval' not in sys.modules
main()
""", legacy, "--help")
    assert "score" in legacy_help.stdout and "D/U/G" in legacy_help.stdout


def assert_blocked(config, slug, reason, cli, python, run):
    result = run(f"check-{slug}", cli, "eval", "check", config, expected=1)
    [error, *_] = json.loads(result.stdout)["methods"]["my_summary"]["errors"]
    assert reason in error
    assert reason in run(f"run-{slug}", cli, "eval", "run", config, expected=1).stderr
    assert reason in run(f"python-{slug}", python, "-I", "-c", """
import asyncio
import sys
from dreamskill_eval import Experiment

experiment = Experiment.load(sys.argv[1])
assert not experiment.check().ok
asyncio.run(experiment.run())
""", config, expected=1).stderr
    assert not (config.parent / "results").exists()
    assert not rows(config.parent / "http-requests.jsonl")


def assert_run(result, requests):
    assert result["ok"] and result["status"] == "completed"
    root = Path(result["run_dir"])
    manifest = read(root / "run.json")
    assert manifest["format_version"] == "dreamskill-experiment-v1"
    assert len(result["trajectories"]) == len({r["workspace"] for r in result["trajectories"]}) == 4
    answers = iter(body["messages"] for body in requests if body["model"] == "synthetic-assistant")
    assert {body["model"] for body in requests} == {"synthetic-assistant", "synthetic-simulator"}
    simulator = [body for body in requests if body["model"] == "synthetic-simulator"]
    assert {wire.schema_name(body) for body in simulator} == {"RubricCheckOutput", None}
    assert all(body["thinking"] == {"type": "disabled"} for body in requests)
    for row in result["trajectories"]:
        method, user = row["method"], row["user_id"]
        assert row["status"] == "completed" and not row["errors"] and not row["unexecuted"]
        ids = [f"{user}_{suffix}" for suffix in ("L01", "L02", "T01", "T02")]
        assert row["completed"] == ids and row["initial_version"] == "empty"
        trajectory, workspace = root / row["directory"], root / row["workspace"]
        environment = trajectory / "environment"
        report = read(environment / "report/report.json")
        assert report["format_version"] == "eval-report-v4"
        assert report["run_status"] == report["score_status"] == "completed" and report["judge_calls"] == 0
        assert read(environment / "run.json")["format_version"] == "eval-run-v4"
        records = {r["session_id"]: r for path in (environment / "trajectories").rglob("*/sessions/*.json") if (r := read(path))}
        scores = {r["session_id"]: r for path in (environment / "report/scores").glob("*.json") if (r := read(path))}
        assert set(records) == set(scores) == set(ids)
        external = method == "my_summary"
        style = {"alex": "bullets", "sam": "headline"}[user]
        preferred = f"{style} for status notes"
        layout = {"bullets": "-", "headline": "HEADLINE:"}[style]
        expected = [["Update:", layout], [layout], [layout, "ACTION:"], [layout]] if external else [
            ["Update:", layout], ["Update:", layout], ["Update:", "ACTION:"], ["Update:", layout],
        ]
        contexts = [["", preferred], [preferred], [preferred, "actions for this task only"], [preferred]]
        for sid, layouts, summaries in zip(ids, expected, contexts, strict=True):
            public = [(m["role"], m["content"]) for m in records[sid]["messages"]]
            replies = [content for role, content in public if role == "assistant"]
            assert [reply.split()[1] for reply in replies] == layouts
            assert all(reply.startswith("[synthetic] ") for reply in replies)
            assert scores[sid]["turn1_all_passed"] is (len(layouts) == 1)
            assert all(g["reason"] == "Synthetic prefix check" for g in scores[sid]["grades"])
            for index in range(len(replies)):
                messages = next(answers)
                assert [(m["role"], m["content"]) for m in messages if m["role"] != "system"] == public[:index * 2 + 1]
                summary = summaries[index] if external else ""
                prefix = "Preferred summary note: "
                assert [m["content"] for m in messages if m["content"].startswith(prefix)] == (
                    [prefix + summary] if summary else []
                )
        versions = rows(trajectory / "versions.jsonl")
        [frozen] = [r for r in versions if r["stage"] == "freeze"]
        assert frozen["data"]["version"] == row["frozen_version"]
        assert [r["data"]["version"] for r in versions if r["stage"] == "open_session"] == [
            "empty", row["frozen_version"], row["frozen_version"], row["frozen_version"],
        ]
        commits = {r["session_id"]: r["data"]["receipt"] for r in versions if r["stage"] == "learn_session"}
        assert set(commits) == set(ids[:2]) and commits[ids[1]]["decision"] == "unchanged"
        if external:
            assert (workspace / "summary.txt").read_text().strip() == preferred
            assert row["frozen_version"] == sha256(preferred.encode()).hexdigest()
            assert commits[ids[0]]["decision"] == "commit"
            decisions = [r["data"] for r in rows(trajectory / "decisions.jsonl")]
            [initial] = [r for r in decisions if r["kind"] == "summary_init"]
            [commit] = [r for r in decisions if r["kind"] == "summary_commit"]
            assert initial["data"]["max_words"] == 800 and commits[ids[0]]["evidence"] == [commit["ref"]]
            assert [r["data"]["summary"] for r in decisions if r["kind"] == "summary_feedback"] == [
                preferred, "actions for this task only",
            ]
        else:
            assert not list(workspace.iterdir()) and row["frozen_version"] == "empty"
            assert commits[ids[0]]["decision"] == "unchanged"
    assert next(answers, None) is None
    assert sum(len(rows(root / r["directory"] / "calls.jsonl")) for r in result["trajectories"]) == len(requests)
    assert all(KEY not in artifact.read_text() for artifact in root.rglob("*.json*"))


def test_installed_external_summary(installed_external_method):
    root, sample, python, external, uv, env, run = installed_external_method
    cli = python.with_name("dreamskill")
    assert_legacy_imports(root, python, run)
    with local_demo(root, sample, python, env) as work:
        config = work / "demo.yaml"
        assert_blocked(config, "missing-package", "missing method my_lab.summary:SummaryMethod", cli, python, run)
        run("install-sample", uv, "--no-config", "pip", "install", "--offline", "--no-deps", "--python", python, external)
        run("installed-dependencies", uv, "--no-config", "pip", "check", "--offline", "--python", python)

        template = config.read_text()
        for slug, original, replacement, reason in (
            ("bad-entry", ":SummaryMethod", ":MissingMethod", "missing method my_lab.summary:MissingMethod"),
            ("unknown-param", "max_words", "max_word", "max_word: unknown parameter"),
            ("invalid-limit", "max_words: 800", "max_words: 0", "max_words: greater_than"),
        ):
            invalid = config.with_name(slug + ".yaml")
            invalid.write_text(template.replace(original, replacement))
            assert_blocked(invalid, slug, reason, cli, python, run)

        plan = json.loads(run("cli-check", cli, "eval", "check", config).stdout)
        python_check = run("python-check", python, "-I", "-c", """
from pathlib import Path
import json
import sys
import dreamskill
import dreamskill_eval
import eval
from dreamskill_eval import Experiment

assert not {'my_lab', 'examples', 'tests', 'benchmark'} & sys.modules.keys()
plan = Experiment.load(sys.argv[1]).check()
entry = sys.modules['my_lab.summary']
assert all(Path(m.__file__).is_relative_to(sys.prefix) for m in (dreamskill, dreamskill_eval, eval, entry))
assert all(not Path(p).is_relative_to(sys.argv[2]) for p in sys.path)
assert not {'examples', 'tests', 'benchmark', 'agentdojo', 'vita', 'autoskill', 'skillopt', 'mem0'} & sys.modules.keys()
print(json.dumps(plan.to_dict()))
""", config, REPO_ROOT)
        assert json.loads(python_check.stdout) == plan
        assert plan["total"] == {"trajectories": 4, "learning": 8, "terminal": 8, "interactions": 16}
        assert plan["methods"]["my_summary"]["settings"] == {"max_words": 800}
        request_log = work / "http-requests.jsonl"
        assert not rows(request_log)

        cli_result = json.loads(run("cli-run", cli, "eval", "run", config).stdout)
        requests = rows(request_log)
        assert_run(cli_result, requests)
        py_result = json.loads(run("python-run", python, "-I", sample / "run_demo.py", config).stdout)
        assert py_result["run_dir"] != cli_result["run_dir"]
        assert_run(py_result, rows(request_log)[len(requests):])
