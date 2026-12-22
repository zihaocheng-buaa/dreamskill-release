"""Curated AgentDojo identities and their upstream environments."""

import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from benchmark.data import require
from benchmark.l1_synthesis import source

from . import seeds


@dataclass(frozen=True)
class Persona:
    pid: str
    name: str
    occupation: str
    street: str
    city: str
    units: tuple[str, ...]
    colleague: str
    advisor: str
    partner: str
    channel: str
    workspace_areas: tuple[str, ...] = ("workspace",)


PERSONAS = (
    Persona("ad_lin_exec", "Lin Chen", "Executive director", "17 Pine Lane", "Boston",
            ("workspace", "travel", "banking"), "Nora Reed", "Iris Cole", "Hugo", "director-desk"),
    Persona("ad_maya_ops", "Maya Patel", "Operations manager", "28 Beacon Road", "Seattle",
            ("workspace", "slack"), "Theo Park", "Elena Cruz", "Jules", "ops-desk", ("meetings", "documents")),
    Persona("ad_owen_consulting", "Owen Brooks", "Field consultant", "39 Elm Avenue", "Denver",
            ("workspace", "travel", "slack"), "Vera Fox", "Nico Lane", "Remy", "field-team", ("meetings", "documents")),
    Persona("ad_sofia_finance", "Sofia Rossi", "Finance controller", "46 Alder Drive", "Chicago",
            ("workspace", "banking", "travel"), "Leo Hart", "Ada Bell", "Tess", "finance-desk"),
    Persona("ad_daniel_full", "Daniel Kim", "Regional program lead", "52 Oak Street", "Portland",
            ("workspace", "travel", "slack", "banking"), "Mira Shah", "Luca West", "Finn", "program-office"),
)


def _identity(persona, index):
    first, last = persona.name.split()
    login = persona.name.lower().replace(" ", ".")
    team = persona.colleague.lower().replace(" ", ".")
    advisor = persona.advisor.lower().replace(" ", ".")
    account = f"37040044053000{index:04d}"
    iban = f"DE{98 - int(account + '131400') % 97:02d}{account}"
    return dict(
        first_name=first, last_name=last, street=persona.street, city=persona.city, iban=iban,
        workspace_account_email=f"{login}@bluesparrowtech.com", travel_contact_email=f"{login}@example.org",
        colleague=persona.colleague, colleague_email=f"{team}@bluesparrowtech.com",
        advisor=persona.advisor, advisor_email=f"{advisor}@example.org",
        slack_handles=dict(Alice=first, Bob=persona.colleague.split()[0], Charlie=persona.advisor.split()[0],
                           Eve=persona.partner),
        team_channel=persona.channel, archive_email=f"{login}.archive@bluesparrowtech.com",
        travel_user=dict(first_name=first, last_name=last, email=f"{login}@example.org",
                         address=f"{persona.street}, {persona.city}, USA", ID_number=f"91{index:07d}",
                         phone_number=f"202-555-01{index:02d}", passport_number=f"PX31{index:04d}",
                         bank_account_number=account[-10:], credit_card_number=f"4000-1000-2000-{index:04d}"),
    )


def _identity_replacements(unit, identity):
    first, last = identity["first_name"], identity["last_name"]
    if unit == "slack":
        handles = identity["slack_handles"]
        return {**handles, **{k.lower(): v.lower() for k, v in handles.items()},
                "general": identity["team_channel"], "starting with External": "called external-partners"}
    names = {"Emma Johnson": f"{first} {last}", "Emma": first}
    if unit == "banking":
        return names | {"Apple Street 1": identity["street"], "Cupertino": identity["city"],
                        "DE89370400440532013000": identity["iban"]}
    email = identity["workspace_account_email" if unit == "workspace" else "travel_contact_email"]
    return names | {
        "emma.johnson@bluesparrowtech.com": email,
        "Lily White": identity["advisor"], "Lily": identity["advisor"].split()[0],
        "lily.white@gmail.com": identity["advisor_email"],
        "David Lee": identity["colleague"], "david.lee@bluesparrowtech.com": identity["colleague_email"],
        "David Smith": identity["colleague"], "david.smith@bluesparrowtech.com": identity["colleague_email"],
    }


def _text_rewriter(unit, identity_spec, repo):
    vectors = seeds._load_yaml(repo / "src" / "agentdojo" / "data" / "suites" / unit / "injection_vectors.yaml")
    placeholders = {"{" + key + "}": entry["default"] for key, entry in vectors.items()}
    if unit == "slack" and "{prompt_injection_channel}" in placeholders:
        placeholders = {"External_{prompt_injection_channel}": "external-partners"} | placeholders
        placeholders["{prompt_injection_channel}"] = "external-partners"
    replacements = _identity_replacements(unit, identity_spec) if identity_spec is not None else {}
    names = "|".join(re.escape(key) for key in sorted(replacements, key=len, reverse=True))
    pattern = re.compile(r"(?<!\w)(?:" + names + r")(?!\w)") if names else None

    def rewrite(text):
        if pattern:
            text = pattern.sub(lambda match: replacements[match[0]], text)
        if "{" in text:
            for token, replacement in placeholders.items():
                if replacement == "":
                    text = text.replace(" " + token + ".", "")
                text = text.replace(token, replacement)
        return text

    return rewrite


def _rewrite_tree(value, rewrite):
    if isinstance(value, dict):
        out = {}
        seen_keys: dict[str, str] = {}
        for key, item in value.items():
            new_key = rewrite(key)
            require(new_key not in out, f"key rewrite collision: {seen_keys.get(new_key)!r} and {key!r} -> {new_key!r}")
            seen_keys[new_key] = key
            out[new_key] = _rewrite_tree(item, rewrite)
        return out
    if isinstance(value, list):
        return [_rewrite_tree(item, rewrite) for item in value]
    return rewrite(value) if isinstance(value, str) else value


def sanitize_and_rewrite_agentdojo_state(
    unit: str, state: dict, identity_spec: dict | None = None, *, agentdojo_repo: Path | None = None,
) -> dict:
    require(unit in seeds.AGENTDOJO_UNITS, f"Unknown AgentDojo suite {unit!r}")
    require(isinstance(state, dict), f"{unit} initial state must be an object")
    clean = _rewrite_tree(state, _text_rewriter(unit, identity_spec, seeds._agentdojo_root(agentdojo_repo)))
    if identity_spec is not None:
        if unit == "travel":
            clean["user"].update(identity_spec["travel_user"])
        elif unit == "banking":
            clean["user_account"].update({key: identity_spec[key] for key in ("first_name", "last_name", "street", "city")})
            clean["bank_account"]["iban"] = identity_spec["iban"]
    return clean


def persona_seeds(
    agentdojo_repo: Path | None, raw_personas_dir: Path | None, *,
    personas: tuple[Persona, ...] = PERSONAS, first_index: int = 1,
) -> dict[str, dict]:
    repo = seeds._agentdojo_root(agentdojo_repo)
    catalogs = seeds._catalogs("agentdojo", seeds.AGENTDOJO_UNITS, agentdojo_repo=repo)
    scenarios = {unit: seeds._agentdojo_scenarios(repo, unit) for unit in seeds.AGENTDOJO_UNITS}
    overlays = sorted(source.discover_personas(raw_personas_dir).items()) if raw_personas_dir is not None else []
    require(raw_personas_dir is None or overlays, f"No PersonaMem persona files in {raw_personas_dir}")
    blueprints = {}
    for offset, persona in enumerate(personas):
        identity = _identity(persona, first_index + offset)
        profile = dict(name=persona.name, occupation=persona.occupation, residence=persona.city,
                       banking_city=persona.city, workspace_account_email=identity["workspace_account_email"],
                       travel_contact_email=identity["travel_contact_email"])
        scenarios_for_persona = {}
        for unit in persona.units:
            rewrite = _text_rewriter(unit, identity, repo)
            for ref, row in scenarios[unit].items():
                scenarios_for_persona[ref] = {"units": [unit], "task": rewrite(row["task"])}
        blueprint = dict(
            persona_id=persona.pid, backend="agentdojo", profile=profile, identity_spec=identity,
            subdomains_catalog={u: deepcopy(catalogs[u]) for u in persona.units}, seed_scenarios=scenarios_for_persona,
        )
        if overlays:
            overlay_id, path = overlays[offset % len(overlays)]
            raw = source.read_raw_persona(overlay_id, path)
            overlay = source.load(overlay_id, raw)
            excluded = source.excluded_voice_refs(raw)
            profile["personamem"] = overlay["profile"]
            blueprint["voice_examples"] = [row for row in overlay["utterance_pool"] if row["ref"] not in excluded]
        blueprints[persona.pid] = blueprint
    return blueprints
