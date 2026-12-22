import asyncio
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import httpx
from openai import AsyncOpenAI

from benchmark.data import loads, read_json, require, write_json
from benchmark.interactive_data import UserTrajectory, load_interactive_trajectories, write_interactive_dataset

from benchmark.l1_synthesis import source, stage1
from benchmark.l1_synthesis.client import Client

from benchmark.l1_synthesis.stage2_repair import RejectedOutlines, RepeatedNaturalHits

from . import stage2, stage3


class ConfigError(ValueError):
    pass


@dataclass
class BatchConfig:
    raw_personas_dir: Path
    run_dir: Path
    output_dir: Path
    personas: list[int] | None = None
    sample: int | None = None
    select_all: bool = False
    exclude: tuple[int, ...] = ()
    seed: int = 20261128
    model: str = "gpt-6.2-astra"
    reasoning_effort: str = "high"
    concurrency: int = 64
    persona_concurrency: int = 4
    timeout_seconds: float = 300.0
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    overwrite_output: bool = False
    session_concurrency: int = 16
    batch_size: int = 5
    max_validation_retries: int = 2
    blind_probe_model: str | None = None
    blind_probe_effort: str = "low"
    skip_blind_probe: bool = False
    strict_blind_probe: bool = False
    retry_exhausted_probes: bool = False
    stop_after: Literal["stage1", "stage2"] | None = None

    def __post_init__(self):
        run, output = self.run_dir.resolve(), self.output_dir.resolve()
        if run.is_relative_to(output) or output.is_relative_to(run):
            raise ConfigError("run-dir and output must be disjoint")
        if min(self.concurrency, self.persona_concurrency, self.session_concurrency) < 1:
            raise ConfigError("concurrency must be positive")
        if self.strict_blind_probe and self.skip_blind_probe:
            raise ConfigError("strict blind probe requires enabled probes")
        if self.batch_size < 1:
            raise ConfigError("batch-size must be positive")
        if self.max_validation_retries < 0:
            raise ConfigError("max-validation-retries must be non-negative")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ConfigError("timeout must be finite and positive")

    @property
    def effective_probe_model(self) -> str:
        return self.blind_probe_model or self.model


@dataclass
class PersonaRunReport:
    user_id: str
    status: str = "failed"
    published: bool = False
    error: str | None = None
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
    blind_probe_repeated_hits: dict[str, list[str]] = field(default_factory=dict)

    def record_blind_probe_summary(self, summary: dict) -> None:
        self.blind_probe_probed_sessions = summary["total_probed"]
        self.blind_probe_passed_first_try = summary["passed_first_try"]
        self.blind_probe_passed_after_retry = summary["passed_after_retry"]
        self.blind_probe_exhausted_sessions = summary["exhausted_sessions"]
        self.blind_probe_repeated_hits = summary["repeated_hits"]


@dataclass
class BatchReport:
    personas: list[PersonaRunReport]
    published: bool = False
    error: str | None = None
    stopped_after: str | None = None


async def run_persona(
    config: BatchConfig, pid: int, raw_path: Path, shared_limit: asyncio.Semaphore, shared_api: AsyncOpenAI,
) -> tuple[PersonaRunReport, UserTrajectory | None]:
    directory = config.run_dir / "personas" / f"persona_{pid}"
    metrics = directory / "api_metrics.jsonl"
    offset = metrics.stat().st_size if metrics.exists() else 0
    retries = directory / "validation_retries.jsonl"
    retry_offset = retries.stat().st_size if retries.exists() else 0
    report = PersonaRunReport(str(pid))
    trajectory = None
    try:
        raw_persona = source.read_raw_persona(pid, raw_path)
        raw = source.load(pid, raw_persona)
        client = Client(
            directory, model=config.model, reasoning_effort=config.reasoning_effort, limit=shared_limit, api=shared_api,
        )
        path = directory / "stage1.json"
        if path.exists():
            first = read_json(path)
            require(isinstance(first, dict) and all(first.get(key) == value for key, value in raw.items()),
                    "stage1 raw source mismatch")
            stage1.validate_stage1(first)
        else:
            first = await stage1.run(
                client, raw, session_concurrency=config.session_concurrency,
                max_validation_retries=config.max_validation_retries,
            )
            write_json(path, first)

        probe_client = None
        if config.stop_after != "stage1":
            if not config.skip_blind_probe:
                probe_client = Client(
                    directory, model=config.effective_probe_model, reasoning_effort=config.blind_probe_effort,
                    limit=shared_limit, api=shared_api, request_deadline_seconds=config.timeout_seconds,
                )
            outline_path = directory / "stage2.json"
            revision_path = directory / "stage2_revision.json"
            revision = read_json(revision_path) if revision_path.exists() else None
            if outline_path.exists():
                second = stage2.validate_checkpoint(first, read_json(outline_path))
            if not outline_path.exists() or (
                revision is not None and second["preference_plan"] == revision["previous_plan"]
            ):
                second = await stage2.run(
                    client, first, batch_size=config.batch_size, max_validation_retries=config.max_validation_retries,
                    probe_client=probe_client, revision=revision,
                )
                write_json(outline_path, second)
            report.learning_sessions = len(second["learning_sessions"])
            report.terminal_sessions = len(second["terminal_sessions"])

        if config.stop_after is None:
            excluded = source.excluded_voice_refs(raw_persona)
            report.blind_probe_enabled = not config.skip_blind_probe
            if probe_client is not None:
                probe_client.stage = "3_probe"
            outline_repairs = 0
            while True:
                try:
                    _, trajectory, summary = await stage3.run(
                        client, first, second, excluded_refs=excluded, probe_client=probe_client,
                        session_concurrency=config.session_concurrency, max_validation_retries=config.max_validation_retries,
                        skip_blind_probe=config.skip_blind_probe, strict_blind_probe=config.strict_blind_probe,
                        retry_exhausted_probes=config.retry_exhausted_probes,
                    )
                except RejectedOutlines as exc:
                    if outline_repairs >= config.max_validation_retries or not all(
                        "workflow_id" in row for row in second["terminal_sessions"]
                    ):
                        raise
                    second = await stage2.repair_outlines(
                        client, first, second, exc.rejections, max_validation_retries=config.max_validation_retries,
                    )
                    write_json(outline_path, second)
                    outline_repairs += 1
                    continue
                except RepeatedNaturalHits as exc:
                    if revision is not None or not config.max_validation_retries:
                        raise
                    revision = dict(previous_plan=second["preference_plan"], repeated_hits=exc.hits)
                    write_json(revision_path, revision)
                    second = await stage2.run(
                        client, first, batch_size=config.batch_size, max_validation_retries=config.max_validation_retries,
                        probe_client=probe_client, revision=revision,
                    )
                    write_json(outline_path, second)
                    report.learning_sessions = len(second["learning_sessions"])
                    report.terminal_sessions = len(second["terminal_sessions"])
                    if probe_client is not None:
                        probe_client.stage = "3_probe"
                    continue
                break
            report.record_blind_probe_summary(summary)
        report.status = "completed"
    except Exception as exc:
        report.error = f"{type(exc).__name__}: {exc}"
        if report.blind_probe_enabled:
            try:
                prepared = stage3.prepare(first, second, excluded_voice_refs=excluded)
                report.record_blind_probe_summary(stage3.read_blind_probe_summary(directory, prepared))
            except (ValueError, KeyError, TypeError) as summary_error:
                report.error += f"\nBlind probe summary failed: {summary_error}"

    if metrics.exists():
        with metrics.open("rb") as stream:
            stream.seek(offset)
            for line in stream:
                record = loads(line)
                report.api_calls += 1
                report.retry_calls += int(record["retry"])
                report.failed_calls += int(record["failure"] is not None)
                report.missing_usage_calls += int(record["missing_usage"])
                if record["input_tokens"] is not None:
                    report.input_tokens += record["input_tokens"]
                    report.output_tokens += record["output_tokens"]
        if report.missing_usage_calls:
            report.input_tokens = None
            report.output_tokens = None
    if retries.exists():
        with retries.open("rb") as stream:
            stream.seek(retry_offset)
            report.validation_retries = sum(1 for _ in stream)
    return report, trajectory


async def synthesize_batch(config: BatchConfig) -> BatchReport:
    try:
        endpoint = (config.base_url or os.environ.get("OPENAI_BASE_URL", "")).strip().rstrip("/")
        require(bool(endpoint), "missing base URL: pass --base-url or set OPENAI_BASE_URL")
        api_key = os.environ.get(config.api_key_env, "")
        require(bool(api_key.strip()), f"missing API key env {config.api_key_env}")
        files = source.discover_personas(config.raw_personas_dir)
        ids = source.select_personas(files, personas=config.personas, sample=config.sample, select_all=config.select_all,
                                     exclude=config.exclude, seed=config.seed)
        manifest = dict(
            persona_ids=ids, model=config.model, reasoning_effort=config.reasoning_effort, batch_size=config.batch_size,
            blind_probe_model=config.effective_probe_model, blind_probe_effort=config.blind_probe_effort,
            skip_blind_probe=config.skip_blind_probe, base_url=endpoint,
            raw_personas_dir=str(config.raw_personas_dir.resolve()), level=2,
        )
        path = config.run_dir / "manifest.json"
        if path.exists():
            saved_manifest = read_json(path)
            require(isinstance(saved_manifest, dict), "invalid manifest")
            saved_level = saved_manifest.get("level")
            require(type(saved_level) is int and saved_level == 2, "invalid manifest level")
            require(saved_manifest == manifest, "resume configuration differs from manifest")
        else:
            write_json(path, manifest)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc

    workers = asyncio.Semaphore(config.persona_concurrency)
    shared_limit = asyncio.Semaphore(config.concurrency)
    limits = httpx.Limits(max_connections=config.concurrency, max_keepalive_connections=config.concurrency)
    timeout = httpx.Timeout(config.timeout_seconds, connect=min(20, config.timeout_seconds))
    shared_api = AsyncOpenAI(
        base_url=endpoint, api_key=api_key, timeout=timeout, max_retries=0,
        http_client=httpx.AsyncClient(limits=limits, timeout=timeout),
    )

    async def work(pid):
        async with workers:
            return await run_persona(config, pid, files[pid], shared_limit, shared_api)

    async with shared_api:
        results = await asyncio.gather(*(work(pid) for pid in ids))
    report = BatchReport([item for item, _ in results], stopped_after=config.stop_after)
    if report.stopped_after is None and all(item.status == "completed" for item in report.personas):
        trajectories = [trajectory for _, trajectory in results]
        output = config.output_dir
        try:
            if not output.exists() or config.overwrite_output:
                write_interactive_dataset(output, trajectories, overwrite=config.overwrite_output)
            require(load_interactive_trajectories(output, level=2) == sorted(trajectories, key=lambda t: t.user_id),
                    "existing dataset differs from synthesized trajectories")
            report.published = True
            for persona in report.personas:
                persona.published = True
        except Exception as exc:
            report.error = f"{type(exc).__name__}: {exc}"
    write_json(config.run_dir / "batch_report.json", asdict(report))
    return report
