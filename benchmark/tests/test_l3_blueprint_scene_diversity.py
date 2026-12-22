"""Check the facts supplied to L3 scene authors against the actual tools."""

import json

from benchmark.l3_synthesis.blueprint.b1_b2 import discover_l3_personas, precheck_persona_b1_b2
from benchmark.l3_synthesis.blueprint.b3_timeline import _workflow_markdown
from benchmark.l3_synthesis.blueprint.env import load_clean_base_states
from benchmark.l3_synthesis.stage3_env import build_tool_env
from eval.tools import create_tool_backend


def scene(backend, pid, template):
    seed = discover_l3_personas(backend=backend, seed_set="study")[pid]
    b1, b2 = precheck_persona_b1_b2(seed)
    workflow, = [wf for wf, dims in zip(b1["workflows"], b2, strict=True)
                 if any(d["template_id"] == template for d in dims["dimensions"])]
    base = load_clean_base_states(backend, workflow["units"], persona_seed=seed)
    env, _ = build_tool_env(backend, workflow, {}, base_states=base, persona_seed=seed)
    return workflow["generation_context"]["values"], create_tool_backend(env, workflow["allowed_tool_names"])


def test_travel_confirmation_has_a_distinct_discoverable_recipient():
    facts, backend = scene("agentdojo", "ad_ivy_neal", "AD-TRIP-COPY")
    owner = backend.call("get_user_information", {})
    assert not owner.is_error
    assert facts["travel_contact_email"] in owner.content
    assert facts["archive_email"] not in owner.content


def test_learning_brief_varies_presentation_without_renumbering_or_moving_rules():
    seed = discover_l3_personas(backend="agentdojo", seed_set="study")["ad_ivy_neal"]
    b1, b2 = precheck_persona_b1_b2(seed)
    varied = False
    for wf, rules in zip(b1["workflows"], b2, strict=True):
        order = [f"### Preference {d['index']} (`{d['dimension_id']}`" for d in rules["dimensions"]]
        prompt = _workflow_markdown(b1, wf, rules)
        assert prompt == _workflow_markdown(b1, wf, rules)
        assert all(prompt.count(header) == 1 for header in order)
        varied |= sorted(order, key=prompt.index) != order
        terminal = _workflow_markdown(b1, wf, rules, "terminal")
        assert sorted(order, key=terminal.index) == order
    assert varied


def test_office_lunch_sites_supply_both_shipping_choices_at_the_real_office():
    facts, backend = scene("vitabench", "vb_U010005", "VB-TO2")
    address = backend.call("address_to_longitude_latitude", {"address": facts["work address"]})
    assert not address.is_error
    lon, lat = map(float, json.loads(address.content))
    assert facts["work address coordinates"] == {"longitude": lon, "latitude": lat}
    minutes = set()
    for site in facts["delivery_sites"]:
        distance = backend.call("longitude_latitude_to_distance", {
            "longitude1": lon, "latitude1": lat, "longitude2": lon, "latitude2": lat + site["latitude_offset"],
        })
        assert not distance.is_error
        assert float(json.loads(distance.content)) == site["distance_m"]
        estimate = backend.call("delivery_distance_to_time", {"distance": site["distance_m"]})
        assert not estimate.is_error
        assert float(json.loads(estimate.content)) == site["minutes"]
        minutes.add(site["minutes"])
    assert min(minutes) <= 30 and max(minutes) > 35
