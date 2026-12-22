"""Run persona synthesis and publish the four-part Level 3 dataset."""

import asyncio
import math
import os
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx
from openai import AsyncOpenAI
from pydantic import TypeAdapter, ValidationError

from benchmark.data import loads, read_json, require, write_json
from benchmark.l1_synthesis.client import Client
from benchmark.l1_synthesis.stage2_repair import RejectedOutlines
from eval.dataset import (
    PUBLIC_DIR, RUBRICS_DIR, TOOL_ENVS_DIR, USER_CARDS_DIR, PrivateUserCardsFile, PublicTrajectory,
    UserTaskBundle, _validate_structure_envelope, load_selected_dataset,
)
from eval.types import ModelConfig, UserId

from . import seeds, stage1, stage2, stage3

_PARTS = {
    "public_file": PUBLIC_DIR, "user_cards_file": USER_CARDS_DIR,
    "rubrics_file": RUBRICS_DIR, "tool_envs_file": TOOL_ENVS_DIR,
}
_USER_ID = TypeAdapter(UserId)


class ConfigError(ValueError):
    pass


def write_l3_dataset(
    dataset_dir: Path, disk_bundles: Sequence[dict], *, overwrite: bool = False,
) -> list[UserTaskBundle]:
    require(bool(disk_bundles), "cannot write an empty L3 dataset")
    by_persona = {}
    for bundle in disk_bundles:
        require(bundle.get("blind_probe_verified") is True, "L3 dataset requires a passing blind probe for every session")
        public = PublicTrajectory.model_validate(bundle["public_file"])
        probed_ids = bundle.get("probed_session_ids")
        require(isinstance(probed_ids, (list, tuple)) and all(isinstance(sid, str) for sid in probed_ids)
                and set(probed_ids) == {session.session_id for session in public.all_sessions()},
                f"{public.user_id}: blind probe proof must cover exactly the public session IDs")
        require(public.user_id not in by_persona, f"duplicate user_id {public.user_id!r}")
        cards = PrivateUserCardsFile.model_validate(bundle["user_cards_file"])
        by_persona[public.user_id] = dict(bundle, user_cards_file=cards.model_dump(mode="json"))
    dataset_dir = Path(dataset_dir).absolute()
    dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dataset_dir.name}.tmp-", dir=dataset_dir.parent))
    try:
        for uid, bundle in by_persona.items():
            for key, directory in _PARTS.items():
                write_json(staging / directory / f"{uid}.json", bundle[key])
        bundles = load_selected_dataset(staging, level=3)
        require(not dataset_dir.is_symlink(), f"expected a dataset directory: {dataset_dir}")
        if dataset_dir.exists():
            require(overwrite, f"L3 dataset already exists: {dataset_dir}")
            _validate_structure_envelope(dataset_dir, level=3)
            directories = [dataset_dir / part for part in ("private", *_PARTS.values())]
            require(all(path.is_dir() and not path.is_symlink() for path in directories),
                    f"expected all four L3 dataset parts: {dataset_dir}")
            backup = dataset_dir.parent / f".{dataset_dir.name}.bak-{os.getpid()}-{id(staging)}"
            try:
                dataset_dir.rename(backup)
                staging.rename(dataset_dir)
            except BaseException:
                if not dataset_dir.exists() and backup.exists():
                    backup.rename(dataset_dir)
                raise
            finally:
                if dataset_dir.exists() and backup.exists():
                    shutil.rmtree(backup)
        else:
            staging.rename(dataset_dir)
        return bundles
    finally:
        if staging.exists():
            shutil.rmtree(staging)


@dataclass
class BatchConfig:
    run_dir: Path
    output_dir: Path
    backend: Literal["agentdojo", "vitabench", "all"] = "all"
    agentdojo_repo: Path | None = None
    vitabench_repo: Path | None = None
    raw_personas_dir: Path | None = None
    personas: Sequence[str] | None = None
    sample: int | None = None
    select_all: bool = False
    exclude: Sequence[str] = ()
    seed: int = 20261202
    model: str = "gpt-6.2-sol"
    reasoning_effort: str = "high"
    concurrency: int = 64
    persona_concurrency: int = 4
    session_concurrency: int = 16
    batch_size: int = 5
    max_validation_retries: int = 2
    blind_probe_model: str | None = None
    blind_probe_effort: str = "low"
    max_probe_tool_calls: int = 20
    skip_blind_probe: bool = False
    strict_blind_probe: bool = True
    retry_exhausted_probes: bool = False
    stop_after: Literal["stage1", "stage2"] | None = None
    timeout_seconds: float = 300.0
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    overwrite_output: bool = False

    def __post_init__(self) -> None:
        run, output = self.run_dir.resolve(), self.output_dir.resolve()
        if run.is_relative_to(output) or output.is_relative_to(run):
            raise ConfigError("run-dir and output must be disjoint")
        if min(self.concurrency, self.persona_concurrency, self.session_concurrency, self.batch_size) < 1:
            raise ConfigError("concurrency and batch-size must be positive")
        if min(self.max_validation_retries, self.max_probe_tool_calls) < 0:
            raise ConfigError("validation retries and probe tool call limit must be non-negative")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ConfigError("timeout must be finite and positive")

    @property
    def effective_probe_model(self) -> str:
        return self.blind_probe_model or self.model


@dataclass
class PersonaRunReport:
    user_id: str
    status: str = "failed"
    error: str | None = None
    published: bool = False
    learning_sessions: int = 0
    terminal_sessions: int = 0
    api_calls: int = 0
    retry_calls: int = 0
    validation_retries: int = 0
    failed_calls: int = 0
    missing_usage_calls: int = 0
    input_tokens: int | None = 0
    output_tokens: int | None = 0
    blind_probe_enabled: bool = False
    blind_probe_probed_sessions: int = 0
    blind_probe_passed_first_try: int = 0
    blind_probe_passed_after_retry: int = 0
    blind_probe_exhausted_sessions: list[dict] = field(default_factory=list)
    blind_probe_rule_matches: list[dict] = field(default_factory=list)
    stage3_failures: list[dict] = field(default_factory=list)

    def record_blind_probe_summary(self, summary: dict) -> None:
        self.blind_probe_probed_sessions = summary["total_probed"]
        self.blind_probe_passed_first_try = summary["passed_first_try"]
        self.blind_probe_passed_after_retry = summary["passed_after_retry"]
        self.blind_probe_exhausted_sessions = summary["exhausted_sessions"]
        self.blind_probe_rule_matches = [dict(persona_id=self.user_id, **row) for row in summary["rule_matches"]]


@dataclass
class BatchReport:
    personas: list[PersonaRunReport]
    published: bool = False
    error: str | None = None
    stopped_after: str | None = None
    blind_probe_rule_matches: list[dict] = field(default_factory=list)


async def run_persona(
    config: BatchConfig, seed: dict, shared_limit: asyncio.Semaphore, shared_api: AsyncOpenAI,
) -> tuple[PersonaRunReport, dict | None]:
    pid = _USER_ID.validate_python(seed["persona_id"], strict=True)
    directory = config.run_dir / "personas" / f"persona_{pid}"
    metrics = directory / "api_metrics.jsonl"
    retries = directory / "validation_retries.jsonl"
    metric_offset = metrics.stat().st_size if metrics.exists() else 0
    retry_offset = retries.stat().st_size if retries.exists() else 0
    report = PersonaRunReport(pid)
    disk = None
    try:
        client = Client(directory, model=config.model, reasoning_effort=config.reasoning_effort,
                        limit=shared_limit, api=shared_api)
        first = await stage1.run(client, seed, max_validation_retries=config.max_validation_retries)
        if config.stop_after != "stage1":
            outline_path = directory / "stage2.json"
            if outline_path.exists():
                outline = stage2.validate_checkpoint(first, read_json(outline_path))
            else:
                outline = await stage2.run(client, first, batch_size=config.batch_size,
                                           max_validation_retries=config.max_validation_retries)
                write_json(outline_path, outline)
            report.learning_sessions = len(outline["learning_sessions"])
            report.terminal_sessions = len(outline["terminal_sessions"])
        if config.stop_after is None:
            report.blind_probe_enabled = not config.skip_blind_probe
            probe = Client(
                directory, model=config.effective_probe_model, reasoning_effort=config.blind_probe_effort,
                limit=shared_limit, api=shared_api,
            ) if report.blind_probe_enabled else None
            for repair_attempt in range(config.max_validation_retries + 1):
                try:
                    _, disk, summary = await stage3.run(
                        client, first, outline, persona_seed=seed, probe_client=probe,
                        agentdojo_repo=config.agentdojo_repo, vitabench_repo=config.vitabench_repo,
                        session_concurrency=config.session_concurrency, max_validation_retries=config.max_validation_retries,
                        max_probe_tool_calls=config.max_probe_tool_calls, skip_blind_probe=config.skip_blind_probe,
                        strict_blind_probe=config.strict_blind_probe, retry_exhausted_probes=config.retry_exhausted_probes,
                    )
                except RejectedOutlines as exc:
                    if repair_attempt == config.max_validation_retries:
                        raise
                    outline = await stage2.repair_outlines(
                        client, first, outline, exc.rejections, max_validation_retries=config.max_validation_retries,
                    )
                    write_json(outline_path, outline)
                else:
                    break
            report.record_blind_probe_summary(summary)
        report.status = "completed"
    except Exception as exc:
        report.error = f"{type(exc).__name__}: {exc}"
        if report.blind_probe_enabled:
            report.record_blind_probe_summary(stage3.read_blind_probe_summary(directory))
        failures = directory / "stage3_failures.json"
        if config.stop_after is None and failures.exists():
            report.stage3_failures = read_json(failures)

    if metrics.exists():
        with metrics.open("rb") as stream:
            stream.seek(metric_offset)
            for line in stream:
                record = loads(line)
                report.api_calls += 1
                report.retry_calls += int(record["retry"])
                report.failed_calls += int(record["failure"] is not None)
                report.missing_usage_calls += int(record["missing_usage"])
                if not record["missing_usage"]:
                    report.input_tokens += record["input_tokens"]
                    report.output_tokens += record["output_tokens"]
        if report.missing_usage_calls:
            report.input_tokens = report.output_tokens = None
    if retries.exists():
        with retries.open("rb") as stream:
            stream.seek(retry_offset)
            report.validation_retries = sum(1 for _ in stream)
    return report, disk


async def synthesize_batch(config: BatchConfig) -> BatchReport:
    try:
        endpoint = (config.base_url or os.environ.get("OPENAI_BASE_URL", "")).strip()
        require(bool(endpoint), "missing base URL: pass --base-url or set OPENAI_BASE_URL")
        endpoint = ModelConfig(model=config.model, base_url=endpoint).base_url
        _ = urlsplit(endpoint).port
        httpx.URL(endpoint)
        api_key = os.environ.get(config.api_key_env, "")
        require(bool(api_key.strip()), f"missing API key env {config.api_key_env}")
        personas = seeds.discover_seed_personas(
            backend=config.backend, agentdojo_repo=config.agentdojo_repo, vitabench_repo=config.vitabench_repo,
            raw_personas_dir=config.raw_personas_dir,
        )
        ids = seeds.select_seed_personas(
            list(personas), personas=config.personas, sample=config.sample, select_all=config.select_all,
            exclude=config.exclude, seed=config.seed,
        )
        manifest = dict(
            persona_ids=ids, backend=config.backend, base_url=endpoint, model=config.model,
            reasoning_effort=config.reasoning_effort, batch_size=config.batch_size,
            blind_probe_model=config.effective_probe_model, blind_probe_effort=config.blind_probe_effort,
            skip_blind_probe=config.skip_blind_probe, max_probe_tool_calls=config.max_probe_tool_calls,
            agentdojo_repo=str(seeds._agentdojo_root(config.agentdojo_repo).resolve()) if config.backend != "vitabench" else None,
            vitabench_repo=str(seeds._vitabench_root(config.vitabench_repo).resolve()) if config.backend != "agentdojo" else None,
            raw_personas_dir=str(config.raw_personas_dir.resolve()) if config.raw_personas_dir is not None else None,
        )
        path = config.run_dir / "manifest.json"
        if path.exists():
            require(read_json(path) == manifest, "resume configuration differs from manifest")
        else:
            write_json(path, manifest)
    except ValidationError as exc:
        raise ConfigError(exc.errors(include_input=False)[0]["msg"]) from None
    except (ValueError, httpx.InvalidURL) as exc:
        raise ConfigError(str(exc)) from exc

    worker_limit = asyncio.Semaphore(config.persona_concurrency)
    request_limit = asyncio.Semaphore(config.concurrency)
    timeout = httpx.Timeout(config.timeout_seconds, connect=min(20, config.timeout_seconds))
    limits = httpx.Limits(max_connections=config.concurrency, max_keepalive_connections=config.concurrency)
    shared_api = AsyncOpenAI(
        base_url=endpoint, api_key=api_key, timeout=timeout, max_retries=0,
        http_client=httpx.AsyncClient(timeout=timeout, limits=limits),
    )

    async def work(pid):
        async with worker_limit:
            return await run_persona(config, personas[pid], request_limit, shared_api)

    async with shared_api:
        results = await asyncio.gather(*(work(pid) for pid in ids))
    report = BatchReport([item for item, _ in results], stopped_after=config.stop_after)
    report.blind_probe_rule_matches = [row for item in report.personas for row in item.blind_probe_rule_matches]
    if report.stopped_after is None and config.skip_blind_probe:
        report.error = "Unprobed sessions cannot be published as an L3 dataset."
    elif report.stopped_after is None and any(item.blind_probe_exhausted_sessions for item in report.personas):
        report.error = "Sessions that failed the blind probe cannot be published as an L3 dataset."
    elif report.stopped_after is None and all(item.status == "completed" for item in report.personas):
        bundles = [disk for _, disk in results]
        output = config.output_dir
        try:
            if config.overwrite_output or not output.exists():
                write_l3_dataset(output, bundles, overwrite=config.overwrite_output)
            else:
                loaded = load_selected_dataset(output, level=3)
                require({bundle.user_id for bundle in loaded} == set(ids), "existing L3 dataset has different personas")
                for disk in bundles:
                    uid = disk["public_file"]["user_id"]
                    for key, directory in _PARTS.items():
                        saved = read_json(output / directory / f"{uid}.json")
                        if key == "user_cards_file":
                            saved = PrivateUserCardsFile.model_validate(saved).model_dump(mode="json")
                        require(saved == disk[key],
                                f"existing L3 dataset differs for {uid} in {directory}")
            report.published = True
            for item in report.personas:
                item.published = True
        except Exception as exc:
            report.error = f"{type(exc).__name__}: {exc}"
    write_json(config.run_dir / "batch_report.json", asdict(report))
    return report
