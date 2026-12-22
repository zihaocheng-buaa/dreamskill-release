from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from benchmark.data import require, write_json

from .b1_domains import run_b1
from .b2_final import approved_b1, run_b2_workflow
from .b3_audit import review_workflow
from .b3_terminal import TerminalQueryCollision, compile_terminal_blueprints
from .b3_timeline import LEARNING_OUTPUT, compile_learning_timeline
from .common import gather_approved_workflows
from .contracts import WorkflowReviewExhausted


def validate_workflow_retention(b1, blueprint):
    expected = [w["workflow_id"] for w in b1["workflows"]]
    actual = [w["workflow_id"] for w in blueprint["b2"]]
    require(expected and expected == actual, f"B1 workflow mismatch: expected {expected}, found {actual}")
    require(blueprint["b1"] == b1, "blueprint differs from validated B1 checkpoint")


def compile_blueprint(pid, b1, work, *, level=1):
    b2, learning, terminal = [list(stage) for stage in zip(*work, strict=True)]
    compiled = compile_learning_timeline(pid, b1, b2, learning, level=level)
    terminals = compile_terminal_blueprints(pid, b1, b2, compiled, terminal, level=level)
    return dict(pid=pid, b1=b1, b2=b2, terminal_sessions=terminals, **compiled)


def _save_blueprint(client, blueprint):
    write_json(client.output / "b3_learning.json", dict(
        pid=blueprint["pid"], **{key: blueprint[key] for key in LEARNING_OUTPUT},
    ))
    write_json(client.output / "blueprint.json", blueprint)


def _workflow_checkpoints(output):
    return sorted({*output.glob("b2_*.json"), *output.glob("b3_*.json")} - {output / "b3_learning.json"})


def client_for_checkpoints(client, output):
    fields = {name: getattr(client, name) for name in (
        "api", "model", "limit", "stream", "max_tokens", "request_deadline_seconds", "effort",
        "ask_messages", "ask_text", "use_response_format",
    ) if hasattr(client, name)}
    return SimpleNamespace(output=output, **fields)


@contextmanager
def stage_workflows(client):
    client.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".workflow-review-", dir=client.output) as directory:
        output = Path(directory)
        for path in _workflow_checkpoints(client.output):
            (output / path.name).hardlink_to(path)
        yield client_for_checkpoints(client, output)


async def run_blueprint(client, raw: dict, *, session_concurrency: int = 16,
                        max_validation_retries: int = 3, audit_client=None, level=1, reviewed=None) -> dict:
    require(type(max_validation_retries) is int and max_validation_retries >= 0,
            "max_validation_retries must be a non-negative integer")
    options = dict(session_concurrency=session_concurrency, max_validation_retries=max_validation_retries, level=level)
    source = reviewed["b1"] if reviewed else await run_b1(client, raw, **options)
    audit_client = audit_client or client

    async def run_one(workflow):
        b2 = reviewed["b2"][workflow["workflow_id"]] if reviewed else await run_b2_workflow(
            client, source, workflow, audit_client=audit_client,
            max_validation_retries=max_validation_retries, level=level)
        return await review_workflow(client, source, workflow, b2, audit_client=audit_client, **options)

    work = await gather_approved_workflows(source["workflows"], run_one, session_concurrency)
    repaired = set()
    while True:
        b1 = approved_b1(source, [b2 for b2, _, _ in work])
        workflows = b1["workflows"]
        try:
            blueprint = compile_blueprint(raw["pid"], b1, work, level=level)
            break
        except TerminalQueryCollision as exc:
            wid = exc.workflow_id
            if wid in repaired:
                raise
        repaired.add(wid)
        index = next(i for i, w in enumerate(workflows) if w["workflow_id"] == wid)
        b2, learning, terminal = work[index]
        other_queries = {s["query"] for i, (_, *phases) in enumerate(work) if i != index
                         for phase in phases for s in phase["sessions"]}
        try:
            work[index] = await review_workflow(
                client, b1, workflows[index], b2, audit_client=audit_client,
                outlines=(learning, terminal), extra_used_queries=other_queries, **options,
            )
        except WorkflowReviewExhausted:
            if len(work) == 1:
                raise
            work.pop(index)

    _save_blueprint(client, blueprint)
    return blueprint
