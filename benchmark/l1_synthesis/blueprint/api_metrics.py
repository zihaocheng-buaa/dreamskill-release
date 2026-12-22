from collections import defaultdict
import json
from pathlib import Path


def snapshot_metrics_offsets(paths: list[Path]) -> dict[Path, int]:
    return {p: (p.stat().st_size if p.exists() else 0) for p in paths}


def summarize_api_metrics(metrics_sources: list[tuple[str, Path]], start_offsets: dict[Path, int] | None = None) -> dict:
    by_stage = defaultdict(lambda: dict(
        calls=0, retries=0, failures=0, missing_usage_calls=0,
        input_tokens=0, output_tokens=0, total_tokens=0, elapsed_seconds=0.0,
        cached_input_tokens=0, cache_write_tokens=0, reasoning_tokens=0,
        _missing_cached=False, _missing_cache_write=False, _missing_reasoning=False,
    ))
    offsets = start_offsets or {}
    for default_stage, path in metrics_sources:
        if not path.exists():
            continue
        with path.open("rb") as raw_fh:
            raw_fh.seek(offsets.get(path, 0))
            chunk = raw_fh.read().decode("utf-8")
        for line in chunk.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            lbl = row.get("label") or ""
            if lbl.startswith("b2-"):
                kind = lbl.split("-", 2)[2].split("-", 1)[0]
                stage = f"2a_b2_{kind}"
            elif lbl.startswith("b3-"):
                stage = "2a_b3_rebuild"
            elif lbl.startswith("b4-"):
                stage = "2a_b4_rebuild"
            elif "-source-grade-" in lbl:
                stage = "0_source_turn1_regrade"
            elif "-diagnose" in lbl:
                stage = "1_session_diagnose"
            elif "-noskill-turn1" in lbl:
                stage = "2b_noskill_turn1_refresh"
            elif "-focused-" in lbl:
                stage = "4_focused_context"
            elif "-calibration-" in lbl:
                stage = "5_dual_calibration"
            elif "-gate" in lbl:
                stage = "3_turn1_gate_verify"
            elif "-prompt" in lbl:
                stage = "2b_edit_prompt"
            elif "-rubric" in lbl:
                stage = "2c_patch_rubric"
            else:
                stage = row.get("stage") or (default_stage if default_stage != "auto" else "other")
            bucket = by_stage[stage]
            bucket["calls"] += 1
            bucket["retries"] += int(bool(row.get("retry")))
            bucket["failures"] += int(row.get("failure") is not None)
            if row.get("missing_usage") or row.get("input_tokens") is None or row.get("output_tokens") is None:
                bucket["missing_usage_calls"] += 1
            inp = row.get("input_tokens") or 0
            out = row.get("output_tokens") or 0
            bucket["input_tokens"] += inp
            bucket["output_tokens"] += out
            bucket["total_tokens"] += inp + out
            for field, flag in (
                ("cached_input_tokens", "_missing_cached"),
                ("cache_write_tokens", "_missing_cache_write"),
                ("reasoning_tokens", "_missing_reasoning"),
            ):
                val = row.get(field)
                if isinstance(val, int) and not isinstance(val, bool):
                    bucket[field] += val
                else:
                    bucket[flag] = True
            bucket["elapsed_seconds"] = round(bucket["elapsed_seconds"] + (row.get("elapsed_seconds") or 0.0), 3)

    stages_out = {k: by_stage[k] for k in sorted(by_stage)}
    tot_in = sum(v["input_tokens"] for v in stages_out.values())
    tot_out = sum(v["output_tokens"] for v in stages_out.values())
    tot_calls = sum(v["calls"] for v in stages_out.values())
    tot_retries = sum(v["retries"] for v in stages_out.values())
    tot_failures = sum(v["failures"] for v in stages_out.values())
    tot_missing = sum(v["missing_usage_calls"] for v in stages_out.values())
    tot_cached = (
        None if tot_missing or not stages_out or any(v["_missing_cached"] for v in stages_out.values())
        else sum(v["cached_input_tokens"] for v in stages_out.values())
    )
    tot_cache_write = (
        None if tot_missing or not stages_out or any(v["_missing_cache_write"] for v in stages_out.values())
        else sum(v["cache_write_tokens"] for v in stages_out.values())
    )
    tot_reasoning = (
        None if tot_missing or not stages_out or any(v["_missing_reasoning"] for v in stages_out.values())
        else sum(v["reasoning_tokens"] for v in stages_out.values())
    )
    for bucket in stages_out.values():
        missing_cached = bucket.pop("_missing_cached")
        missing_cache_write = bucket.pop("_missing_cache_write")
        missing_reasoning = bucket.pop("_missing_reasoning")
        bucket["usage_complete"] = bucket["missing_usage_calls"] == 0
        if not bucket["usage_complete"]:
            bucket.update(input_tokens=None, uncached_input_tokens=None, cached_input_tokens=None,
                          cache_write_tokens=None, output_tokens=None, reasoning_tokens=None, total_tokens=None)
        else:
            if missing_cached:
                bucket["cached_input_tokens"] = None
                bucket["uncached_input_tokens"] = None
            else:
                bucket["uncached_input_tokens"] = bucket["input_tokens"] - bucket["cached_input_tokens"]
            if missing_cache_write:
                bucket["cache_write_tokens"] = None
            if missing_reasoning:
                bucket["reasoning_tokens"] = None
    return dict(
        total_calls=tot_calls,
        total_retries=tot_retries,
        total_failures=tot_failures,
        missing_usage_calls=tot_missing,
        usage_complete=tot_missing == 0,
        total_input_tokens=None if tot_missing else tot_in,
        total_uncached_input_tokens=None if tot_missing or tot_cached is None else tot_in - tot_cached,
        total_cached_input_tokens=tot_cached,
        total_cache_write_tokens=tot_cache_write,
        total_output_tokens=None if tot_missing else tot_out,
        total_reasoning_tokens=tot_reasoning,
        total_tokens=None if tot_missing else tot_in + tot_out,
        by_stage=stages_out,
    )
