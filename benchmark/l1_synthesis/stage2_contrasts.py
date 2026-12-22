from benchmark.data import require

from .stage2_plan import strings


def validate_stale_outcomes(sessions: list[dict], learning_outline: dict) -> None:
    active = {rule["rule_id"]: rule for rule in learning_outline["final_active_rules"]}
    stale = {rule["target_rule_id"]: rid for rid, rule in active.items() if rule["op"] == "replace"}
    stale.update({
        rule["rule_id"]: rule["target_rule_id"] for rule in learning_outline["retired_or_expired_rules"]
        if rule["status"] == "expired_temporary" and rule["target_rule_id"] in active
    })
    stale_covered = set()
    for row in sessions:
        sid = row["session_id"]
        applied = {item["rule_id"] for item in row["personalization_plan"]}
        for old_id, contrast in row["stale_outcomes"].items():
            tag = f"{sid}.stale_outcomes[{old_id}]"
            require(isinstance(contrast, dict) and contrast.keys() == {"active_rule_id", "wrong_choice"},
                    f"{tag}: expected active_rule_id and wrong_choice")
            strings(contrast, "active_rule_id", "wrong_choice", prefix=tag)
            rid = contrast["active_rule_id"]
            require(stale.get(old_id) == rid and rid in applied, f"{tag}: must contrast an applied rule with its obsolete policy")
            stale_covered.add(old_id)
    require(stale_covered == stale.keys(), f"terminal_sessions: missing stale outcomes for {sorted(stale.keys() - stale_covered)}")
