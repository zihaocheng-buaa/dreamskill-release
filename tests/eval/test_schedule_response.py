"""Permission for a new edit is distinct from a general correction."""
import json

from eval._approval_binding import binding_instructions
from eval.prompts import rubric_check_prompt


def test_amendment_output_matches_required_schema():
    prompt = rubric_check_prompt(
        3, phase="terminal", has_withdrawn=False, has_approval_work=True,
        has_conditional_items=True, scheduled_amendment=True,
    )
    shape = json.loads(prompt.split("# Output Schema\n")[1].split("# Important Notes")[0])
    assert shape["approval_scope"] is None
    assert shape["item_checks"][0]["irreversible_write"] is None
    detail = binding_instructions("update_scheduled_transaction", ["id","date"], amendment=True)
    obj = json.loads(next(s for s in detail.splitlines() if s.startswith("{")))
    assert set(obj["arguments"]) == {"id", "date"}
    assert "request_quote" in obj
