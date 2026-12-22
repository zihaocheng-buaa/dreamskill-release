import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from benchmark.l1_synthesis.blueprint import __main__ as entry
from benchmark.tests.l1_blueprint_fixtures import _source
from benchmark.tests.l2_blueprint_fixtures import materialize


def test_small_approved_blueprint_reaches_b4_without_extra_generation(tmp_path, monkeypatch):
    raw = _source()
    blueprint, _, _ = materialize()
    args = entry._parser(2).parse_args([
        "--raw-personas-dir", str(tmp_path), "--personas", "7", "--run-dir", str(tmp_path),
    ])
    client = SimpleNamespace(output=tmp_path / "personas" / "7", api=SimpleNamespace(base_url="offline"))
    monkeypatch.setattr(entry, "load", lambda *_: raw)
    monkeypatch.setattr(entry, "run_blueprint", AsyncMock(return_value=blueprint))
    audit = AsyncMock(side_effect=StopAsyncIteration)
    monkeypatch.setattr(entry, "audit_sessions", audit)
    row = {}
    with pytest.raises(StopAsyncIteration):
        asyncio.run(entry._run_persona(args, 7, {}, client, client, row, level=2))
    assert (row["workflows"], row["learning_sessions"], row["terminal_sessions"]) == (1, 3, 2)
    audit.assert_awaited_once()
    assert audit.await_args.args[2] is blueprint
