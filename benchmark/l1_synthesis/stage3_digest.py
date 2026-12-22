import hashlib
import json


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def input_digest(item: dict, *prompts: str, env_digest: str | None = None) -> str:
    inputs = (
        _digest(prompts), item["payload"], item["active_facts"], item["voice_samples"],
        item.get("personalization_slots"),
    )
    return _digest(inputs if env_digest is None else (*inputs, env_digest))


def environment_digest(states: dict) -> str:
    return _digest(states)
