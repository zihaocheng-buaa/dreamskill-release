"""Supervise a CLI worker on the same machine without taking its run-directory lock."""

from __future__ import annotations

import json
import multiprocessing
from pathlib import Path
import signal
import sys
from threading import Event

from eval.dataset import read_json

from .recovery import RESTART_DELAYS


def _worker(args, channel):
    from .cli import _execute

    args.worker_channel = channel
    code = _execute(args)
    channel.send(("exit", code))
    channel.close()
    raise SystemExit(code)


def supervise(args) -> int:
    """Wait for definite worker exit. Never race a slow model or relaunch a cancelled run."""
    ctx = multiprocessing.get_context("spawn")
    worker = None
    stopping = Event()

    def stop(signum, frame):
        stopping.set()
        if worker is not None and worker.pid is not None and worker.is_alive():
            worker.terminate()

    originals = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        for index in range(len(RESTART_DELAYS) + 1):
            if stopping.is_set():
                return 130
            receive, send = ctx.Pipe(duplex=False)
            worker = ctx.Process(target=_worker, args=(args, send))
            worker.start()
            send.close()
            if stopping.is_set():
                worker.terminate()
            root = None
            with receive:
                while True:
                    try:
                        kind, value = receive.recv()
                    except EOFError:
                        break
                    if kind == "exit":
                        worker.join()
                        return 130 if stopping.is_set() else value
                    root = Path(value)
            worker.join()
            if stopping.is_set() or worker.exitcode in (130, -signal.SIGTERM, -signal.SIGINT):
                return 130
            if root is None or index == len(RESTART_DELAYS):
                break
            manifest = read_json(root / "run.json")
            if not manifest.get("auto_recover") or manifest["status"] != "running":
                break
            args.resume = root
            print(json.dumps({
                "stage": "worker_exited", "exitcode": worker.exitcode, "restart": index + 1,
                "run_dir": str(root), "delay_seconds": RESTART_DELAYS[index],
            }), file=sys.stderr, flush=True)
            stopping.wait(RESTART_DELAYS[index])
        print(json.dumps({"ok": False, "status": "worker_exit_requires_review"}), file=sys.stderr)
        return 1
    finally:
        for sig, handler in originals.items():
            signal.signal(sig, handler)
