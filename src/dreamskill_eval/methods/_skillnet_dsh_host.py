"""Bridge the official DSH host protocol to metered generation and read-only Wiki tools."""

import asyncio
from hashlib import sha256
from importlib import metadata, util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from eval import parse_tool_arguments

from ..method import Resources
from ..models import ModelCallError
from ._worker_output import checked_output

REVISION = "33b50e5ad4c3345600b437b67b13f3a2ff340f21"
_MODULES = ("host_adapter", "host_protocol", "model_mode", "model_response", "library_sources", "skill_validation")
_DIGEST = "fd981ee49bb4a323187fb5c57e0359fb31015558777e423e790ecd031e3a7eaf"
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name, "description": description,
            "parameters": {
                "type": "object", "properties": {"path": {"type": "string"}},
                "required": ["path"], "additionalProperties": False,
            },
        },
    }
    for name, description in (
        ("read_wiki", "读取候选 Wiki 文件，路径必须相对于 Wiki 根目录。"),
        ("list_wiki", '列出候选 Wiki 目录，根目录使用路径 "."。'),
    )
]


def plugin_directory() -> Path:
    """Locate the pinned SDK and verify the Python modules used by the plugin."""
    try:
        sdk = metadata.version("skillnet-ai")
    except metadata.PackageNotFoundError:
        sdk = None
    if sdk != "0.1.5":
        raise ValueError("skillnet_dsh requires skillnet-ai==0.1.5")
    error = f"Set SKILLNET_DSH_REPO to SkillNet-dsh 1.0.0 at {REVISION}"
    if root := os.environ.get("SKILLNET_DSH_REPO"):
        directory = Path(root).expanduser().resolve() / "python"
    else:
        spec = util.find_spec("host_adapter")
        if not spec or not spec.origin:
            raise ValueError(error)
        directory = Path(spec.origin).resolve().parent
    digest = sha256()
    try:
        for name in _MODULES:
            digest.update((directory / f"{name}.py").read_bytes())
    except OSError as exc:
        raise ValueError(error) from exc
    if digest.hexdigest() != _DIGEST:
        raise ValueError(error)
    return directory


async def _explore(child, resources: Resources, frame: dict) -> None:
    root = Path(frame["root"])
    messages = [{"role": "system", "content": frame["system"]}, {"role": "user", "content": frame["prompt"]}]
    reads, listings = 0, 0
    for _ in range(frame["max_turns"]):
        response = await checked_output(child, resources, "skillnet.route", messages, tools=_TOOLS, tool_choice="auto")
        if not isinstance(response, dict):
            return
        messages.append(response)
        for call in response["tool_calls"]:
            function = call["function"]
            name = function["name"]
            try:
                path = parse_tool_arguments(function["arguments"])["path"]
                if not isinstance(path, str) or Path(path).is_absolute() or ".." in Path(path).parts:
                    raise ValueError("Expected a relative Wiki path")
                target = root / path
                if name == "read_wiki":
                    reads += 1
                    if reads > frame["read_limit"] or not target.is_file() or target.stat().st_size > 1024 * 1024:
                        raise ValueError("Wiki file or budget unavailable")
                    content = target.read_text(encoding="utf-8")
                elif name == "list_wiki":
                    listings += 1
                    if listings > 3:
                        raise ValueError("Wiki listing limit exceeded")
                    content = "\n".join(p.name + ("/" if p.is_dir() else "") for p in sorted(target.iterdir()))
                else:
                    raise ValueError("Unknown Wiki tool")
            except (KeyError, ValueError, OSError):
                content = "Error: Wiki request unavailable or outside the permitted scope."
            resources.record("skillnet_wiki", tool=name, call_id=call["id"], error=content.startswith("Error:"))
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
    resources.record("skillnet_wiki", error=True, reason="step_budget_exhausted")
    child.stdin.write(b"null\n")
    await child.stdin.drain()


async def _generate(child, resources: Resources, prompts: list) -> None:
    """Keep independent model calls in flight and serialize only SDK validation."""
    pending = iter(enumerate(prompts))
    pipe_lock = asyncio.Lock()

    async def worker():
        for index, messages in pending:
            await checked_output(
                child, resources, "skillnet.generate", messages, purpose="update", index=index, pipe_lock=pipe_lock,
            )

    slots = min(len(prompts), resources.model.concurrency)
    if slots == 1:
        await worker()
        return
    try:
        async with asyncio.TaskGroup() as tasks:
            for _ in range(slots):
                tasks.create_task(worker())
    except* ModelCallError as errors:
        raise errors.exceptions[0] from errors


async def run_job(plugin: Path, resources: Resources, request: dict) -> dict:
    """Run one SDK job in a private process, keeping credentials and HTTP in the parent."""
    with TemporaryDirectory(dir=resources.workspace) as tmp:
        child = await asyncio.create_subprocess_exec(
            sys.executable, "-B", "-s", "-P", str(Path(__file__).with_name("_skillnet_dsh_worker.py")),
            env={"PYTHONPATH": str(plugin), "HOME": tmp, "TMPDIR": tmp, "PYTHONUTF8": "1",
                 "NO_PROXY": "*", "no_proxy": "*"},
            cwd=tmp, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=sys.maxsize,
        )
        try:
            child.stdin.write((json.dumps(request) + "\n").encode())
            await child.stdin.drain()
            while line := await child.stdout.readline():
                frame = json.loads(line)
                if frame.get("type") != "host-call":
                    if await child.wait():
                        raise RuntimeError("SkillNet worker failed")
                    if "failure" in frame:
                        raise ValueError(f'SkillNet {frame["failure"]}: {frame["error"]}')
                    return frame
                if frame["method"] == "explore":
                    await _explore(child, resources, frame)
                elif frame["method"] == "generate":
                    await _generate(child, resources, frame["prompts"])
                else:
                    role = "skillnet." + frame["method"]
                    await checked_output(child, resources, role, frame["messages"], purpose="update")
            raise RuntimeError(f"SkillNet worker exited without a result ({await child.wait()})")
        except ModelCallError:
            kind = "skillnet_extraction" if "trajectory" in request else "skillnet_route"
            resources.record(kind, status="model_failed")
            raise
        finally:
            child.stdin.close()
            if child.returncode is None:
                child.kill()
                await child.wait()
