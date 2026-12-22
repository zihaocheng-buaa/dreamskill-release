"""Pytest fixtures for `eval` environment tests."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _allow_loopback_with_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve host proxy settings while ensuring loopback test traffic bypasses proxies."""
    for name in ("NO_PROXY", "no_proxy"):
        existing = [item.strip() for item in os.environ.get(name, "").split(",") if item.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in existing:
                existing.append(host)
        monkeypatch.setenv(name, ",".join(existing))
