"""Run the same offline example through the installed Python API."""

import argparse
import asyncio
import json
from pathlib import Path

from dreamskill_eval import Experiment


def main() -> int:
    """Check and run the supplied experiment, then print its run summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    experiment = Experiment.load(args.config, output_dir=args.output_dir)
    plan = experiment.check()
    if not plan.ok:
        parser.exit(1, json.dumps(plan.to_dict(), indent=2) + "\n")
    result = asyncio.run(experiment.run())
    print(json.dumps(result.to_dict(), indent=2))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
