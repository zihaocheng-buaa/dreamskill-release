"""Synthesize Level 2 implicit feedback with the shared static blueprint pipeline."""

from benchmark.l1_synthesis.blueprint.__main__ import main as run_blueprint_cli


def main(argv=None):
    return run_blueprint_cli(argv, level=2)


if __name__ == "__main__":
    raise SystemExit(main())
