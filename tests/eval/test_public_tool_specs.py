from eval.tools import VitaBenchEnvSpec, create_tool_backend
from eval.tools._public_spec import public_tool_spec
from eval.types import ToolSpec


def test_public_tool_spec_updates_only_descriptions_on_a_fresh_copy():
    original = ToolSpec(
        name="create_delivery_order",
        description="Ask the user to confirm payment.",
        parameters={
            "type": "object",
            "properties": {
                "product_ids": {"type": "array", "items": {"type": "string"}},
                "product_cnts": {"type": "array", "items": {"type": "integer"}},
                "attributes": {"type": "array", "items": {"type": "string"}},
                "note": {"type": "string", "description": "Do not include timing in notes.", "default": ""},
                "dispatch_time": {"type": "string", "description": "Pickup time (YYYY-MM-DD HH:MM:SS)."},
            },
            "required": ["product_ids", "product_cnts", "dispatch_time"],
        },
    )
    before = original.model_dump()
    exported = public_tool_spec(original)
    expected = original.model_dump()
    expected["description"] = "Places an unpaid delivery order for items from a single store."
    fields = expected["parameters"]["properties"]
    fields["product_ids"]["description"] = "Menu item IDs from the selected store, in order."
    fields["product_cnts"]["description"] = "Positive quantities corresponding to product_ids in the same order."
    fields["attributes"]["description"] = "Item options in the same order as product_ids. An empty string means no options for that item."
    fields["note"]["description"] = "Note for the delivery order."
    assert exported.to_openai_tool() == {"type": "function", "function": expected}
    assert public_tool_spec(exported) == exported
    exported.parameters["properties"]["product_ids"]["items"]["type"] = "integer"
    exported.parameters["required"].reverse()
    assert original.model_dump() == before
    assert public_tool_spec(original).model_dump() == expected


def test_unmapped_tool_keeps_its_description_and_nested_schema():
    original = ToolSpec(
        name="custom_note",
        description="Ask before sending.",
        parameters={
            "type": "object",
            "properties": {"mode": {"type": "string", "enum": ["draft", "send"], "default": "draft"}},
        },
    )
    exported = public_tool_spec(original)
    assert exported == original and exported is not original
    exported.parameters["properties"]["mode"]["enum"].append("scheduled")
    assert original.parameters["properties"]["mode"]["enum"] == ["draft", "send"]


def test_appointment_export_explains_omission_without_advertising_zero_default():
    backend = create_tool_backend(
        VitaBenchEnvSpec(backend="vitabench", domains=["instore"], language="english", initial_state={
            "user_id": "user",
            "time": "2030-06-07 08:00:00",
            "shops": {},
            "reservations": {"booking": {
                "reservation_id": "booking", "shop_id": "shop", "customer_id": "user", "customer_count": 3,
                "reservation_time": "2030-06-09 09:00:00", "update_time": "2030-06-07 08:00:00",
                "status": "unconsumed",
            }},
        }),
        ["instore_modify_reservation"],
    )
    tool, = backend.tool_specs()
    assert tool.name == "instore_modify_reservation"
    assert tool.parameters["required"] == ["reservation_id", "time"]
    assert tool.parameters["properties"]["customer_count"] == {
        "type": "integer",
        "title": "Customer Count",
        "description": "Positive new party size. Omit to keep the current party size.",
    }
    args = {"reservation_id": "booking", "time": "2030-06-09 11:00:00"}
    assert not backend.call(tool.name, args).is_error
    current = backend.snapshot()
    assert current["reservations"]["booking"]["customer_count"] == 3
    assert current["reservations"]["booking"]["reservation_time"] == args["time"]
    assert backend.call(tool.name, args | {"customer_count": 0}).is_error
    assert backend.snapshot() == current
