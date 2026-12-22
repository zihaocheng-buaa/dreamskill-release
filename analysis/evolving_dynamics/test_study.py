"""Exercise the real SDK and evaluation environment at a local-only HTTP boundary."""

import asyncio
import csv
import json
import os
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from execution import paths, run_grid
from prepare import copy_environment
from states import EPOCHS, POINTS, digest, read, save_seed
from study import seal

from dreamskill_eval import Experiment, Report
from eval.recorder import write_json
from tests.dreamskill_eval.test_history_sessions import fixture, rows, service
from tests.eval.helpers import LocalOpenAIServer


class TestStudy(unittest.TestCase):
    def test_grid(self):
        points = [p for chain in paths("both") for p in chain]
        self.assertEqual(len(points), 14)
        self.assertEqual(set(points), set(POINTS) | set(EPOCHS))
        self.assertEqual(paths("b"), [EPOCHS])

    def test_learning_and_probes(self):
        with (
            TemporaryDirectory() as tmp,
            LocalOpenAIServer(service) as server,
            patch.dict(os.environ, LOCAL_HISTORY_KEY="test-credential-local"),
        ):
            root = Path(tmp)
            fixture(root / "L2", "case1")
            exp = Experiment(
                dataset="fixture",
                dataset_dir=root,
                output_dir=root / "archive",
                cases=[dict(level=2, user_id="case1")],
                methods={"full_history": {}},
                models={
                    k: dict(
                        model=m,
                        thinking=False,
                        api_key_env="LOCAL_HISTORY_KEY",
                        base_url=server.base_url,
                        max_retries=0,
                        trust_env=False,
                    )
                    for k, m in (("method", "test-pa"), ("simulator", "test-model"))
                },
            )
            plan = exp.check()
            self.assertTrue(plan.ok, plan.errors)
            past = asyncio.run(exp.run())
            self.assertTrue(past.ok, past.to_dict())
            case = plan.to_dict()["cases"][0]
            original = past.run_dir / past.trajectories[0]["directory"]
            checkpoint = read(original / "checkpoint.json")
            data = root / "inputs"
            base = data / "local/full_history/u01"
            output = root / "probe"
            output.mkdir()
            sessions = case["learning_session_ids"]
            copy_environment(original, base / "environment", case)
            journal = rows(original, "versions")
            first = next(v["data"]["session_ref"] for v in journal if v["stage"] == "open_session")
            prefix = next(v["data"]["receipt"]["version"] for v in journal if v["stage"] == "learn_session")
            full = checkpoint["state"]
            item = dict(
                case=case,
                alias="u01",
                engine="local",
                method="full_history",
                person_ref=checkpoint["person_ref"],
                points={},
            )
            for i, point in enumerate(POINTS):
                n = len(sessions) * i // 10
                if n == 0:
                    state = dict(version="empty", original_size=0, groups=[])
                elif n == 1:
                    state = dict(full, version=prefix, groups=[g for g in full["groups"] if g[0] == first])
                else:
                    state = full
                save_seed(base / point, "full_history", state, original)
                item["points"][point] = dict(version=state["version"], learned=n, sha256=digest(base / point))
            write_json(data / "manifest.json", dict(rows=[item]))
            fingerprint = seal(output, plan, "local", [item], data=data)

            def run(arm):
                return asyncio.run(
                    run_grid(exp, plan, ("test-credential-local",), fingerprint, [item], data, output, arm, 4)
                )

            def result(point):
                cell = output / "full_history/u01" / point
                row = read(cell / "run.json")["trajectories"][0]
                self.assertEqual(row["status"], "completed", row["errors"])
                self.assertEqual(row["completed"], sessions + case["terminal_session_ids"])
                return row, cell / row["directory"]

            self.assertEqual(run("a"), [])
            count = len(server.requests)
            for point in POINTS:
                row, trace = result(point)
                self.assertEqual(row["initial_version"], row["frozen_version"])
                self.assertTrue(all(c["phase"] == "terminal" for c in rows(trace, "calls")))
                self.assertEqual(len([c for c in rows(trace, "calls") if c["role"] == "answer"]), 9)
                request = next(c["request"] for c in rows(trace, "calls") if c["role"] == "answer")
                messages = next(
                    json.dumps(b)
                    for b in server.requests
                    if sha256(json.dumps(b, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                    == request["sha256"]
                )
                self.assertEqual("case1 design" in messages, item["points"][point]["learned"] >= 1)
                self.assertEqual("case1 finance" in messages, point == "p100")
            self.assertEqual(run("b"), [])
            self.assertGreater(len(server.requests), count)
            last = full["version"]
            for epoch, point in enumerate(EPOCHS[1:], 2):
                row, trace = result(point)
                self.assertEqual(row["initial_version"], last)
                self.assertNotEqual(row["frozen_version"], last)
                last = row["frozen_version"]
                events = rows(trace, "versions")
                self.assertEqual([e["session_id"] for e in events if e["stage"] == "learn_session"], sessions)
                groups = read(trace / "checkpoint.json")["state"]["groups"]
                self.assertEqual(len({ref for ref, _ in groups}), epoch * len(sessions))
                for topic in ("travel", "supplies", "hiring"):
                    self.assertNotIn(f"case1 {topic}", json.dumps(groups))
                self.assertTrue(Report.open(trace.parent).ok)
            count = len(server.requests)
            self.assertEqual(run("both"), [])
            self.assertEqual(len(server.requests), count)
            from metrics import summarize

            summarize(output)
            with (output / "curve.csv").open() as handle:
                curves = [r for r in csv.DictReader(handle) if r["level"] == "Overall"]
            self.assertEqual(len(curves), 15)
            self.assertEqual(curves[10]["fsr"], curves[11]["fsr"])
            self.assertEqual(float(curves[10]["turns"]), 3)
            self.assertEqual(int(curves[10]["scored"]), 3)

            shared = output / "full_history/u01/p100"
            interrupted = read(shared / "run.json")
            interrupted["status"] = "cancelled"
            interrupted["trajectories"][0]["status"] = "cancelled"
            write_json(shared / "run.json", interrupted)
            self.assertEqual(run("b"), [])
            self.assertEqual(len(server.requests), count)
            self.assertTrue(Report.open(shared).ok)
            self.assertEqual(len(result("p100")[0]["attempts"]), 2)

            cell = output / "full_history/u01/e04"
            manifest = read(cell / "run.json")
            row = manifest["trajectories"][0]
            row["status"] = "running"
            manifest["status"] = "running"
            write_json(cell / "run.json", manifest)
            write_json(cell / row["directory"] / "pending-test-1.json", dict(unknown=True))
            self.assertEqual(run("b"), ["full_history/u01/e04"])
            self.assertEqual(len(server.requests), count)
            self.assertNotEqual(read(cell / "run.json")["trajectories"][0]["status"], "completed")

    def test_skill_libraries(self):
        from tests.dreamskill_eval.test_dreamskill import _schema
        from tests.dreamskill_eval.test_skillnet_dsh import (
            NAME,
            SELECTION,
            metadata,
            package,
        )
        from tests.eval.helpers import chat_completion, ok_sim_and_judge_handler
        from tests.eval.test_l2_implicit_protocol import _write_l2_dataset
        from tests.integration.learning_cases import (
            create,
            decisions,
            draft,
            selection,
            skip,
        )
        from tests.runtime.material import model_input

        for method in ("dreamskill", "skillnet_dsh"):
            turn = [SELECTION, "Done"]
            replies = iter(
                [
                    "Done",
                    metadata(NAME),
                    package("Start here."),
                    *turn,
                    metadata(NAME),
                    package("Keep this procedure."),
                    *turn,
                    *turn,
                    *([*turn, metadata(NAME), package("Keep this procedure.")] * 2 + turn) * 3,
                ]
            )
            made_skill = False

            def control(body):
                nonlocal made_skill
                if body["model"] != "test-pa":
                    return ok_sim_and_judge_handler(body)
                if method == "skillnet_dsh":
                    return chat_completion(next(replies), model="test-pa")
                kind = _schema(body)
                if kind == "DecisionOutput":
                    message = model_input(body)["sessions"][0]["messages"][0]
                    data = decisions(skip() if made_skill else create(ref=message["message_id"]))
                    made_skill = True
                elif kind == "CandidateDraft":
                    data = draft()
                elif kind == "SelectionReview":
                    data = selection([model_input(body)["skill_catalog"][0]["skill_id"]])
                else:
                    self.assertIsNone(kind)
                    return chat_completion("Done", model="test-pa")
                return chat_completion(json.dumps(data), model="test-pa")

            with (
                self.subTest(method=method),
                TemporaryDirectory() as tmp,
                LocalOpenAIServer(control) as server,
                patch.dict(os.environ, LOCAL_HISTORY_KEY="test-credential-local"),
            ):
                root = Path(tmp)
                _write_l2_dataset(root / "L2")
                opts = dict(decision_mode="joint_history", output_mode="native", verification=dict(enabled=False))
                exp = Experiment(
                    dataset="fixture",
                    dataset_dir=root,
                    output_dir=root / "archive",
                    cases=[dict(level=2, user_id="u_sched")],
                    methods={method: opts if method == "dreamskill" else dict(source="trajectory")},
                    models={
                        k: dict(
                            model=m,
                            thinking=False,
                            api_key_env="LOCAL_HISTORY_KEY",
                            base_url=server.base_url,
                            max_retries=0,
                            trust_env=False,
                        )
                        for k, m in (("method", "test-pa"), ("simulator", "test-model"))
                    },
                )
                plan = exp.check()
                self.assertTrue(plan.ok, plan.errors)
                past = asyncio.run(exp.run())
                self.assertTrue(past.ok, past.trajectories[0]["errors"])
                row = past.trajectories[0]
                source = past.run_dir / row["directory"]
                ck = read(source / "checkpoint.json")
                data = root / "inputs"
                base = data / "local" / method / "u01"
                case = plan.to_dict()["cases"][0]
                copy_environment(source, base / "environment", case)
                save_seed(base / "p100", method, ck["state"], past.run_dir / ck["workspace"])
                seed = dict(learned=2, version=ck["version"], sha256=digest(base / "p100"))
                item = dict(
                    case=case,
                    alias="u01",
                    engine="local",
                    method=method,
                    person_ref=ck["person_ref"],
                    points=dict(p100=seed),
                )
                out = root / "probe"
                out.mkdir()
                result = asyncio.run(
                    run_grid(exp, plan, ("test-credential-local",), "fixture", [item], data, out, "b", 2)
                )
                self.assertEqual(result, [])
                version = ck["version"]
                self.assertNotEqual(row["initial_version"], version)
                for point in EPOCHS:
                    cell = out / method / "u01" / point
                    record = read(cell / "run.json")["trajectories"][0]
                    self.assertEqual(record["initial_version"], version)
                    version = record["frozen_version"]
                    self.assertTrue(Report.open(cell).ok)
                    trace = cell / record["directory"]
                    self.assertEqual(
                        len([x for x in rows(trace, "versions") if x["stage"] == "learn_session"]),
                        0 if point == "p100" else 2,
                    )
                    if method == "skillnet_dsh":
                        self.assertIn("Keep this procedure.", json.dumps(rows(trace, "model_io")))
                    else:
                        self.assertIn("short executive takeaway", json.dumps(rows(trace, "model_io")))

    def test_denominators_and_pairing(self):
        from metrics import COUNTS, pool
        from paired import effects

        progress = []
        for user in range(3):
            for method in ("dreamskill", "full_history"):
                for point in ("p000", "p100"):
                    item = dict.fromkeys(COUNTS, 0)
                    item.update(
                        alias=f"u{user}",
                        level="L1",
                        point=point,
                        method=method,
                        status="completed",
                        scored=1,
                        turn1_scored=1,
                        planned=1,
                        penalized_turns=3,
                        turn1_personalization_applicable_items=user + 1,
                        turn1_personalization_passed_items=int(method == "dreamskill" and point == "p100"),
                    )
                    progress.append(item)
        measured = [r for r in progress if r["point"] == "p100" and r["method"] == "dreamskill"]
        self.assertEqual(pool(measured)["fsr"], 0.5)

        def compare():
            return next(
                r
                for r in effects(progress, ["A"], repeats=100)
                if r["metric"] == "fsr" and r["subtract"] == "full_history"
            )

        comparison = compare()
        self.assertEqual(comparison["change"], 0.5)
        self.assertEqual(comparison["valid_draws"], 100)
        self.assertEqual(comparison["positive"], 3)
        measured[-1]["status"] = "failed"
        self.assertIsNone(pool(measured)["fsr"])
        comparison = compare()
        self.assertEqual(comparison["paired_users"], 2)
        self.assertEqual(comparison["change"], 2 / 3)
        self.assertIsNone(comparison["lower95"])
