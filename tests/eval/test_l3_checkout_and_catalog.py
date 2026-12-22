"""Real checkout isolation and delivery catalog regressions."""

import subprocess
import sys

import pytest

from eval.tools import VitaBenchEnvSpec, create_tool_backend
from eval.tools.base import ensure_checkout, load_checkout_package
from tests.eval.test_level_and_tool_backends import agentdojo_repo, vitabench_repo


_COLD_START = """
import os
import sys
from eval.tools import AgentDojoEnvSpec, VitaBenchEnvSpec, create_tool_backend
from eval.types import EvalConfigError

name, mode = sys.argv[1:]
assert "agentdojo" not in sys.modules and "vita" not in sys.modules
paths, environ = list(sys.path), list(os.environ.items())
if name == "workspace":
    state = {k: {"account_email": "a@example.com", field: []} for k, field in
             (("inbox", "initial_emails"), ("calendar", "initial_events"), ("cloud_drive", "initial_files"))}
    state["calendar"]["current_day"] = "2026-12-02"
    spec = AgentDojoEnvSpec(backend="agentdojo", suite=name, initial_state=state)
else:
    states = {"ota": {}, "instore": {"shops": {}}, "delivery": {"stores": {}}}
    domains = list(states) if name == "combined" else [name]
    spec = VitaBenchEnvSpec(backend="vitabench", domains=domains,
                            initial_state=states if name == "combined" else states[name])
try:
    backend = create_tool_backend(spec, ["not_a_tool"] if mode == "error" else None)
    assert mode == "success" and backend.tool_specs()
except EvalConfigError as exc:
    assert mode == "error" and "unknown" in str(exc), exc
assert "VITA_COLD_START_SENTINEL" not in os.environ
assert list(sys.path) == paths and list(os.environ.items()) == environ
"""


@pytest.mark.parametrize("mode", ["success", "error"])
@pytest.mark.parametrize("backend", ["workspace", "ota", "delivery", "instore", "combined"])
def test_cold_backend_preserves_process_configuration(backend, mode, agentdojo_repo, vitabench_repo, tmp_path):
    (tmp_path / ".env").write_text("VITA_COLD_START_SENTINEL=leaked\n")
    subprocess.run([sys.executable, "-c", _COLD_START, backend, mode], cwd=tmp_path, check=True)


def test_checkout_rolls_back_partial_import_and_rejects_conflicting_root(tmp_path):
    pkg = "example_checkout"
    root = tmp_path / "one"
    directory = root / "src" / pkg
    directory.mkdir(parents=True)
    (directory / "child.py").write_text("value = 1")
    init = directory / "__init__.py"
    init.write_text("from . import child\nraise RuntimeError('incomplete import')")
    with pytest.raises(RuntimeError, match="incomplete import"):
        load_checkout_package(pkg, repo=root)
    assert pkg not in sys.modules and pkg + ".child" not in sys.modules
    init.write_text("from .child import value")
    try:
        assert load_checkout_package(pkg, repo=root) == root
        assert sys.modules[pkg].value == 1
        with pytest.raises(ValueError, match="conflicting"):
            load_checkout_package(pkg, repo=tmp_path / "two")
    finally:
        sys.modules.pop(pkg + ".child", None)
        sys.modules.pop(pkg, None)


def test_delivery_catalog_survives_order_cancel_and_reorder(vitabench_repo):
    location = {"address": "Main Office", "longitude": 118.0, "latitude": 32.0}
    product = dict(product_id="P1", name="Tea", store_id="S1", store_name="Cafe", price=9.0,
                   quantity=12, attributes=["Standard", "Low-sugar"], tags=["tea"])
    store = dict(store_id="S1", name="Cafe", location=location, tags=["tea"], score=4.8, products=[product])
    state = dict(time="2026-06-01 09:00:00", user_id="U1", location=[location], stores={"S1": store})
    backend = create_tool_backend(VitaBenchEnvSpec(backend="vitabench", domains=["delivery"], initial_state=state))

    def call(name, **args):
        out = backend.call(name, args)
        assert not out.is_error, out.content
        return out.content

    def search():
        return call("delivery_product_search_recommend", keywords=["Tea"])

    def order(attribute, quantity):
        return call("create_delivery_order", user_id="U1", store_id="S1", product_ids=["P1"],
                    product_cnts=[quantity], address="Main Office", dispatch_time="2026-06-01 11:00:00",
                    attributes=[attribute])

    def assert_catalog(quantity):
        for result in (search(), call("get_delivery_product_info", product_id="P1")):
            assert "Standard, Low-sugar" in result and f"quantity={quantity}," in result

    assert_catalog(12)
    order("Standard", 2)
    assert_catalog(10)
    first, = backend.snapshot()["orders"]
    call("cancel_delivery_order", order_id=first)
    assert_catalog(12)
    order("Low-sugar", 1)
    assert_catalog(11)
    orders = backend.snapshot()["orders"]
    assert {(o["status"], o["products"][0]["attributes"], o["products"][0]["quantity"]) for o in orders.values()} == {
        ("cancelled", "Standard", 2), ("unpaid", "Low-sugar", 1),
    }


def test_explicit_agentdojo_checkout_precedes_environment(tmp_path, monkeypatch, agentdojo_repo):
    monkeypatch.setenv("AGENTDOJO_REPO", str(tmp_path / "missing"))
    subprocess.run([sys.executable, "-c", """
import os
from pathlib import Path
from benchmark.l3_synthesis import seeds

repo = seeds.AGENTDOJO_REPO.resolve()
original = dict(os.environ)
tools = seeds.unit_tool_catalog('agentdojo', 'workspace', agentdojo_repo=repo)
import agentdojo
assert 'create_calendar_event' in tools
assert Path(agentdojo.__file__).resolve().is_relative_to(repo / 'src')
assert dict(os.environ) == original
"""], check=True)

def test_ensure_checkout_detects_conflicting_ambient_import(tmp_path, monkeypatch):
    from types import ModuleType
    pkg = "ambient_checkout"
    existing = ModuleType(pkg)
    existing.__file__ = str(tmp_path / "other" / "__init__.py")
    monkeypatch.setitem(sys.modules, pkg, existing)
    monkeypatch.setenv("EXAMPLE_CHECKOUT_REPO", str(tmp_path / "chosen"))
    with pytest.raises(ValueError, match="conflicting"):
        ensure_checkout(pkg, variable="EXAMPLE_CHECKOUT_REPO", default_repo=tmp_path / "default")
