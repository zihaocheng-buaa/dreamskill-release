"""Rebuild the paper's pooled FSR and Turns from the main ledger and eval show JSON."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import sys

from scripts.recompute_main import read_ledger

CONDITIONS = {
    "main": "Full", "without_decision": "w/o Decision", "declarative_memory": "w/ Memory",
    "without_selection": "w/o Selection", "without_editing": "w/o Skill Evolution",
}


def compare(ledger, study):
    if not study["ok"]:
        raise ValueError("Incomplete ablation report")
    main = [r for r in ledger if r["engine"] == "deepseek" and r["m"] == "dreamskill"]
    if len(main) != 30:
        raise ValueError("Full requires all 30 DeepSeek trajectories")
    for level in ("Overall", "L1", "L2", "L3"):
        part = [r for r in main if level in ("Overall", "L" + r["l"])]
        reference = {k: sum(r[k] for r in part) for k in ("ps", "pn", "turns", "scored")}
        for key, label in CONDITIONS.items():
            if key == "main":
                passed, applicable, turns, scored = (reference[k] for k in ("ps", "pn", "turns", "scored"))
            else:
                arm = study["methods"][key]
                counts = (arm["overall"] if level == "Overall" else arm["levels"][level])["terminal"]
                passed = counts["turn1_personalization_passed_items"]
                applicable = counts["turn1_personalization_applicable_items"]
                turns, scored = counts["penalized_turns"], counts["scored"]
                if (applicable, scored) != (reference["pn"], reference["scored"]):
                    raise ValueError(f"Coverage mismatch for {key} in {level}")
            fsr, average = Decimal(100 * passed) / applicable, Decimal(turns) / scored
            yield dict(level=level, condition=label, hits=passed, applicable=applicable,
                       turn_sum=turns, scored=scored, fsr_pct=fsr, turns=average,
                       delta_fsr_pp=fsr - Decimal(100 * reference["ps"]) / reference["pn"],
                       delta_turns=average - Decimal(reference["turns"]) / reference["scored"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("show", type=Path)
    args = parser.parse_args()
    rows = list(compare(read_ledger(args.ledger, snapshot=True), json.loads(args.show.read_bytes())))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
