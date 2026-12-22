"""Isolated first-response regrading through the existing archived evaluation adapter.
No new answers; only aggregate marks, hashes and request usage leave the evaluator.
"""

import asyncio
import importlib.util
import sys
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import yaml
from states import DATA, HERE, read

from dreamskill_eval import checkpoint
from dreamskill_eval.models import ModelSettings
from dreamskill_eval.models_evidence import CallScope, ModelCallError, _digest
from eval._client import STRUCTURED_OBSERVER, StructuredLLMClient, _AttemptFailure
from eval.recorder import utc_timestamp, write_json
from eval.scoring_report import _count_by_category

root = HERE / "runs/deepseek/evo9-1221"
dest = root / "anchors"
file = Path("workspace/judge-effort-20261220-1520-1lSpi8/inputs.py")
spec = importlib.util.spec_from_file_location("frozen_judge", file)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)
model = ModelSettings.model_validate(
    yaml.safe_load(Path(__file__).with_name("protocol.yaml").read_text())["models"][
        "rubric_check"
    ]
)
assert (
    model.model == "Qwen4-35B-A3B"
    and model.reasoning_effort == "high"
    and model.base_url == "http://127.0.0.1:18418/v1"
)


def sha(f):
    return sha256(f.read_bytes()).hexdigest()


def meter(c):
    return dict(
        time=c["started_at"],
        id=c["call_id"],
        attempt=c["attempt"],
        status=c["status"],
        sent=c["sent"],
        unknown=c["outcome_unknown"],
        code=c["status_code"],
        request=c["request"].get("sha256"),
        model=c["response"].get("model"),
        effort=c["request"].get("reasoning_effort"),
        usage=c["usage"],
        elapsed=c["latency_ms"],
    )


async def prepare():
    inp = read(DATA / "paired9/manifest.json")
    cases = {r["alias"]: r["case"] for r in inp["rows"]}
    outputs = {}
    stats = {}
    failed = []
    items = {}
    for key, source in sorted(inp["reuse"].items(), key=lambda x: x[0].split("/")[1]):
        m, a = key.split("/")
        case = cases[a]
        report = read(Path(source) / "environment/report/report.json")["terminal"]
        assert (
            report["turn1_scored"]
            == report["scored"]
            == len(case["terminal_session_ids"])
        )
        stats[key] = dict(
            m=m,
            u=a,
            l=case["level"],
            nt=report["scored"],
            turns=round(report["avg_turns"] * report["scored"]),
            passed=report["passed"],
        )
        row = dict(
            level=case["level"],
            uid=case["user_id"],
            phase="terminal",
            src=source,
            source_sha=sha(Path(source) / "environment/run.json"),
        )
        passed = total = 0
        for j, sid in enumerate(case["terminal_session_ids"]):
            label = f"{m}-{a}-{j + 1:02}"
            try:
                answered, _, rubric, _, old = await adapter.prepare(dict(row, sid=sid))
                cap = answered[0]["cap"]
                _, _, ps, pn = _count_by_category(rubric.rubric_items, old.turn1_grades)
                passed += ps
                total += pn
                body = dict(
                    adapter.reference_body(cap.args, "high"),
                    **model.sampling_body(),
                    model=model.model,
                )
                assert body["max_tokens"] == model.max_completion_tokens
                outputs[label] = dict(
                    key=key,
                    request=_digest(body),
                    original=answered[0]["hashes"]["high"],
                )
                items[label] = (cap, rubric.rubric_items)
            except Exception as exc:
                import traceback

                failed.append(
                    (
                        label,
                        type(exc).__name__,
                        [
                            (Path(t.filename).name, t.lineno)
                            for t in traceback.extract_tb(exc.__traceback__)[-3:]
                        ],
                    )
                )
        if (passed, total) != (
            report["turn1_personalization_passed_items"],
            report["turn1_personalization_applicable_items"],
        ):
            failed.append((key, "reference_mismatch"))
        print(key, "verified", len(outputs), "errors", len(failed), flush=True)
    if failed:
        print("problems", failed[:5])
        raise RuntimeError("Historical preflight failed")
    assert len(stats) == 45 and len(outputs) == 345
    return dict(
        spec=stats, hashes=outputs, code=sha(Path(__file__)), adapter=sha(file)
    ), items


def report(plan):
    groups = defaultdict(list)
    valid = invalid = sent = unknown = 0
    for label, x in plan["hashes"].items():
        path = dest / (label + ".json")
        if not path.exists():
            continue
        rec = read(path)
        assert rec["request"] == x["request"]
        sent += sum(c["sent"] for c in rec["meter"])
        unknown += sum(c["unknown"] for c in rec["meter"])
        if rec["valid"]:
            groups[x["key"]].append(rec["counts"])
            valid += 1
        else:
            invalid += 1
    rows = []
    for key, s in plan["spec"].items():
        if len(groups[key]) == s["nt"]:
            ts, tn, ps, pn = map(sum, zip(*groups[key]))
            rows.append(dict(**s, ps=ps, pn=pn, ts=ts, tn=tn))
    write_json(
        root / "regrade.json",
        dict(
            valid=valid,
            invalid=invalid,
            sent=sent,
            unknown=unknown,
            rows=rows,
            finished=valid + invalid == 345,
            at=utc_timestamp(),
        ),
    )


async def dispatch(plan, items):
    cfg = model.environment_config()
    queue = asyncio.Queue()
    for key in items:
        if (dest / (key + ".json")).exists():
            continue
        if (dest / (key + ".claim")).exists():
            raise RuntimeError("Unresolved prior request: " + key)
        queue.put_nowait(key)
    report(plan)
    async with StructuredLLMClient(cfg) as client:

        async def worker():
            while not queue.empty() and not (root / "STOP").exists():
                label = queue.get_nowait()
                cap, rules = items[label]
                key = plan["hashes"][label]
                logs = []
                scope = CallScope(
                    "terminal", label, 1, "environment", lambda c: logs.append(meter(c))
                )
                claim = dest / (label + ".claim")
                with claim.open("x") as f:
                    f.write(utc_timestamp())

                @contextmanager
                def watch(config, schema, call_id, attempt):
                    assert cfg == config and schema == cap.args[2].__name__
                    try:
                        with scope.attempt(
                            "rubric_check",
                            call_id,
                            attempt,
                            expected_response_model=model.model,
                        ):
                            yield model.sampling_body()
                    except ModelCallError as exc:
                        raise _AttemptFailure(
                            "provider_conflict", retryable=False
                        ) from exc

                token = STRUCTURED_OBSERVER.set(watch)
                rec = dict(request=key["request"], meter=logs, valid=False)
                try:
                    o, error, meta, _ = await client.call_structured(
                        *cap.args, inject_validation_error=cap.inject
                    )
                    assert (
                        logs
                        and len(logs) == meta["attempts"]
                        and logs[0]["request"] == key["request"]
                    )
                    if o is not None and error is None:
                        assert all(
                            not t["unknown"] and t["effort"] == "high"
                            for t in logs
                            if t["sent"]
                        )
                        assert (
                            logs[-1]["status"] == "succeeded"
                            and logs[-1]["model"] == model.model
                        )
                        assert [x.item_id for x in o.item_checks] == [
                            x.item_id for x in rules
                        ]
                        rec.update(
                            valid=True,
                            counts=list(_count_by_category(rules, o.item_checks)),
                        )
                except Exception as exc:
                    import traceback

                    print(
                        "exception",
                        label,
                        type(exc).__name__,
                        traceback.extract_tb(exc.__traceback__)[-1].lineno,
                    )
                    rec.update(error=type(exc).__name__)
                finally:
                    STRUCTURED_OBSERVER.reset(token)
                write_json(dest / (label + ".json"), rec)
                if not rec["valid"] or queue.qsize() % 5 == 0:
                    report(plan)
                print(utc_timestamp(), label, rec["valid"], len(logs), flush=True)
                if not rec["valid"] and (
                    not logs
                    or logs[-1]["unknown"]
                    or logs[0]["request"] != key["request"]
                    or rec.get("error") == "AssertionError"
                ):
                    raise RuntimeError("Review required: " + label)

        await asyncio.gather(*(worker() for _ in range(12)))
    report(plan)


async def main():
    assert __debug__
    dest.mkdir(exist_ok=True)
    with checkpoint.exclusive_run(dest):
        plan, items = await prepare()
        path = root / "anchor-plan.json"
        if path.exists():
            assert read(path) == plan
        else:
            write_json(path, plan)
        if sys.argv[1:] == ["run", "--allow-local"]:
            await dispatch(plan, items)
        else:
            assert sys.argv[1:] == ["check"]


if __name__ == "__main__":
    asyncio.run(main())
