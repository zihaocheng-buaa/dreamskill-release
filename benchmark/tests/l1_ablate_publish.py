"""Check frozen workflow coverage and reconstruct the complete historical dataset offline."""

import argparse
import json
from pathlib import Path

from benchmark.data import read_json, require, write_json
from benchmark.l1_synthesis.blueprint.b4_publish import staged_user_dataset
from benchmark.l1_synthesis.blueprint.b4_repair_bundle import load_persona_source
from benchmark.l1_synthesis.blueprint.pipeline import validate_workflow_retention


def inspect_snapshot(folder):
    b1 = read_json(folder / "b1_workflows.json")
    b1.pop("prompt_digest")
    blueprint = read_json(folder / "blueprint.json")
    expected = [w["workflow_id"] for w in b1["workflows"]]
    actual = [w["workflow_id"] for w in blueprint["b2"]]
    result = dict(source=str(folder), b1=expected, retained=actual, missing=[w for w in expected if w not in actual])
    try:
        validate_workflow_retention(b1, blueprint)
    except ValueError as exc:
        return dict(result, complete=False, reason=str(exc))
    return dict(result, complete=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=Path.home() / "Documents/ChatGPT/DreamSkill/workspace")
    args = parser.parse_args(argv)
    failed = args.workspace / "l1-forward-only-20261211/t89-e2e-3p-2107d30/verification/observed/349"
    incomplete = inspect_snapshot(failed)
    require(not incomplete["complete"] and incomplete["missing"] == ["W3"]
            and "B1 workflow mismatch" in incomplete["reason"], "expected rejection of incomplete p349")
    run = args.workspace / "l1-tier3-holdout-2p-20261209"
    persona, _, historical, specs = load_persona_source(run, 300)
    complete = inspect_snapshot(persona)
    require(complete["complete"], "expected complete p300")
    records = [read_json(persona / "sessions" / f"{s['session_id']}.json") for s in specs]
    with staged_user_dataset(300, specs, records, args.out / "dataset") as (_, _, summary, candidate):
        require(candidate.public == historical.public and candidate.user_cards == historical.user_cards
                and candidate.rubrics == historical.rubrics, "reassembled package differs from historical p300")
    report = dict(p349=incomplete, p300=dict(complete, **summary, package_matches=True))
    write_json(args.out / "summary.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
