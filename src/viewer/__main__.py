"""CLI entry point for the local DreamSkill dataset and eval archive viewer."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .dataset_loader import build_dataset_summary, open_dataset
from .models import ViewerError
from .paths import DEFAULT_DATASET_REL, PathGuard, default_allowed_roots, discover_presets, repo_root
from .server import ViewerState, create_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m viewer",
        description="Start the read-only local loopback viewer for DreamSkill datasets and eval-run-v3/v4 replays.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Loopback bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--dataset",
        default=None,
        help=f"Override default dataset directory (default: {DEFAULT_DATASET_REL})",
    )
    parser.add_argument(
        "--allow-root",
        action="append",
        default=[],
        help="Additional allowlisted root directory for browsing (repeatable)",
    )
    parser.add_argument(
        "--check-dataset",
        default=None,
        help="Validate a dataset directory and print its summary JSON without starting the server",
    )
    parser.add_argument(
        "--level",
        type=int,
        choices=(1, 2, 3),
        default=None,
        help="Explicit dataset level for --check-dataset",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = repo_root()
    extra_roots: list[str | Path] = list(args.allow_root)
    if args.dataset:
        extra_roots.append(Path(args.dataset).expanduser().resolve().parent)
    if args.check_dataset:
        extra_roots.append(Path(args.check_dataset).expanduser().resolve().parent)

    try:
        guard = PathGuard(default_allowed_roots(root, extra_roots))
        if args.check_dataset:
            presets = discover_presets(root, guard)
            preset_levels = {Path(p.path).resolve(): p.level for p in presets.datasets if p.level is not None}
            loaded = open_dataset(guard, args.check_dataset, level=args.level, preset_levels=preset_levels)
            summary = build_dataset_summary(loaded, source_id="cli_check")
            print(json.dumps(summary.model_dump(mode="json"), ensure_ascii=False, indent=2))
            return 0

        default_ds = Path(args.dataset) if args.dataset else (root / DEFAULT_DATASET_REL)
        state = ViewerState(
            repo_root=root,
            guard=guard,
            default_dataset=default_ds,
        )
        server = create_server(state, host=args.host, port=args.port)
    except ViewerError as exc:
        print(json.dumps(exc.to_dict(), ensure_ascii=False), file=sys.stderr)
        return 1

    actual_host, actual_port = server.server_address[0], server.server_address[1]
    url_host = f"[{actual_host}]" if ":" in str(actual_host) else str(actual_host)
    print(f"DreamSkill Viewer running at http://{url_host}:{actual_port}", flush=True)
    print(f"Allowed roots: {', '.join(str(r) for r in guard.allowed_roots)}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
