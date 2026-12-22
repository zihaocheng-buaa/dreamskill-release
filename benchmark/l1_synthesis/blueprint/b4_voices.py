from benchmark.l1_synthesis.source import is_usable_utterance

from .common import normalized, profile_bullets, profile_section


def _dedupe_texts(items: list[str]) -> list[str]:
    seen = {}
    for item in items:
        cleaned = item.strip()
        key = normalized(cleaned)
        if key and key not in seen:
            seen[key] = cleaned
    return list(seen.values())


def _compact_opening(text: str) -> str:
    cleaned = text.strip()
    if len(cleaned) > 320 and "\n\n" in cleaned:
        head = cleaned.split("\n\n", 1)[0].strip()
        if len(head) >= 20:
            return head
    return cleaned


def _collect_voices(raw: dict, ref_to_workflows: dict[str, list[str]], excluded_refs: set[str]):
    by_workflow: dict[str, list[tuple[int, str, str]]] = {wid: [] for wids in ref_to_workflows.values() for wid in wids}
    other: list[tuple[int, str, str]] = []
    pool = raw.get("utterance_pool", [])
    standalone = raw.get("voice_turn1_only_exclusion")
    seen = {normalized(_compact_opening(entry["text"])) for entry in pool
            if standalone and entry["ref"] in excluded_refs}
    for entry in pool:
        ref, full_text = entry["ref"], entry["text"].strip()
        if ref in excluded_refs or not is_usable_utterance(full_text):
            continue
        if ref is not None or not standalone:
            turns = raw["sessions"].get(ref) or ()
            first_user = next((t["content"].strip() for t in turns
                               if t.get("role") == "user" and t.get("content", "").strip()), None)
            if first_user != full_text:
                continue
        text = _compact_opening(full_text)
        key = normalized(text)
        if not is_usable_utterance(text) or key in seen:
            continue
        seen.add(key)
        row = (len(" ".join(text.split())), ref or "", text)
        if wids := ref_to_workflows.get(ref):
            for wid in wids:
                by_workflow.setdefault(wid, []).append(row)
        else:
            other.append(row)

    return (
        {wid: [t for _, _, t in sorted(rows)] for wid, rows in by_workflow.items()},
        [t for _, _, t in sorted(other)],
    )


def _build_voice_pool(raw: dict, b1: dict, *, level=1) -> tuple[dict[str, list[str]], list[str]]:
    ref_to_workflows: dict[str, list[str]] = {}
    seed_refs: set[str] = set()
    first_user_turn = {}
    if raw.get("voice_turn1_only_exclusion"):
        for ref, turns in raw["sessions"].items():
            first_user_turn[ref] = next((i for i, t in enumerate(turns, 1) if t["role"] == "user"), None)
    for workflow in b1["workflows"]:
        wid = workflow["workflow_id"]
        for ref in workflow["session_refs"]:
            ref_to_workflows.setdefault(ref, []).append(wid)
        for pref in workflow.get("preferences", []):
            for ev in pref.get("evidence", []):
                if not first_user_turn or ev.get("turn") == first_user_turn[ev["ref"]]:
                    seed_refs.add(ev["ref"])

    by_workflow, other = _collect_voices(raw, ref_to_workflows, seed_refs)
    if level == 1 and seed_refs and not raw.get("voice_turn1_only_exclusion") and not any(by_workflow.values()) and not other:
        by_workflow, other = _collect_voices(raw, ref_to_workflows, set())
    for workflow in b1["workflows"]:
        by_workflow.setdefault(workflow["workflow_id"], [])
    return by_workflow, other


def _rotate(items: list[str], offset: int) -> list[str]:
    if not items:
        return []
    shift = offset % len(items)
    return items[shift:] + items[:shift]


def _select_voices(by_workflow: dict[str, list[str]], other: list[str], wid: str, offset: int) -> list[str]:
    primary = _rotate(by_workflow.get(wid, []), offset)
    fallback = _rotate(other, offset)
    return _dedupe_texts([*primary, *fallback])[:5]


def _role_and_style_markdown(profile: dict) -> str:
    base = profile_section(profile, "User Role & Speaking Style")
    style = list(profile_bullets(profile.get("speaking_style_to_chatbot"), "Speaking style"))
    return "\n".join([base, *style]) if style else base
