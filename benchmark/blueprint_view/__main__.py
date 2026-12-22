"""Export an offline copy of the blueprint from a reviewed DreamSkill release."""

from argparse import ArgumentParser
from pathlib import Path

from . import build

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Release directory with summary.json, records/ and level datasets")
    print(build(parser.parse_args().release))
