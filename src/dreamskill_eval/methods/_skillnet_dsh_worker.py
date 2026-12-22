"""Run one pinned SkillNet job over the DSH host pipe, with no model credentials."""

from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import yaml
import host_adapter
from library_sources import read_analysis_sources
from model_response import unwrap_json
from skill_validation import validate_utf8_skill
from skillnet_ai.core.models import Exploration, SkillSelection
from skillnet_ai.core.validation import parse_frontmatter
from skillnet_ai.router.router import validate_selection
from skillnet_ai.creator import (
    CANDIDATE_METADATA_SYSTEM_PROMPT, CANDIDATE_METADATA_USER_PROMPT_TEMPLATE,
    SKILL_CONTENT_SYSTEM_PROMPT, SKILL_CONTENT_USER_PROMPT_TEMPLATE, SkillCreator,
)

_SDK_DESCRIPTION_ERROR = "description must be a nonempty string of at most 1024 characters."


def _quote_description(source, candidate):
    """Repair a single plain description in otherwise well-formed frontmatter."""
    lines = source.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return source
    end = next((i for i, line in enumerate(lines[1:], 1) if line.rstrip() == "---"), None)
    if end is None:
        return source
    header = "".join(lines[1:end])
    try:
        yaml.safe_load(header)
        return source
    except yaml.YAMLError:
        pass
    matches = [i for i in range(1, end) if re.match(r"^description(?:\s|:)", lines[i])]
    if len(matches) != 1:
        return source
    i = matches[0]
    value = lines[i][len("description"):].strip()
    if value.startswith(":"):
        value = value[1:].strip()
        if ": " not in value or value.startswith(('"', "'", "|", ">", "[", "{", "&", "*", "!")):
            return source
    elif value != candidate["description"]:
        return source
    if " #" in value:
        return source
    lines[i] = f"description: {json.dumps(value, ensure_ascii=False)}\n"
    try:
        parsed = yaml.safe_load("".join(lines[1:end]))
    except yaml.YAMLError:
        return source
    if not isinstance(parsed, dict) or parsed.get("description") != value or parsed.get("name") != candidate["name"]:
        return source
    candidate["repair"] = "quoted_description"
    return "".join(lines)


class _Creator(SkillCreator):
    def __init__(self):
        self.candidates = []
        self.index = 0
        self.metadata = "missing"

    def _parse_candidate_metadata(self, llm_output):
        items = super()._parse_candidate_metadata(llm_output)
        if not items:
            payload = llm_output
            if "<Skill_Candidate_Metadata>" in payload:
                payload = payload.split("<Skill_Candidate_Metadata>")[1].split("</Skill_Candidate_Metadata>")[0]
            payload = payload.replace("```json", "").replace("```", "").strip()
            self.metadata = "empty" if re.fullmatch(r"\[\s*\]", payload) else "invalid"
            return []
        self.metadata = "parsed"
        for item in items:
            name, description = item.get("name"), item.get("description")
            if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
                self.metadata = "invalid"
            if not isinstance(description, str) or not description.strip():
                self.metadata = "invalid"
            self.candidates.append({"name": name, "description": description, "status": "not_attempted"})
        return items if self.metadata == "parsed" else []

    def _write_skill_files(self, files, output_base_dir):
        name = self.candidates[self.index]["name"]
        paths = [Path(path) for path, _ in files]
        if any(len(path.parts) < 2 or path.parts[0] != name for path in paths):
            raise ValueError("Files must be inside the named candidate directory")
        if len({str(path).casefold() for path in paths}) != len(paths):
            raise ValueError("Duplicate generated file")
        if [p for p in paths if p.name == "SKILL.md"] != [Path(name, "SKILL.md")]:
            raise ValueError("Expected one top-level SKILL.md")
        files = [
            (path, _quote_description(content, self.candidates[self.index]) if Path(path).name == "SKILL.md" else content)
            for path, content in files
        ]
        return super()._write_skill_files(files, output_base_dir)

    def _save_skill_files(self, llm_output, output_base_dir):
        candidate = self.candidates[self.index]
        target = Path(output_base_dir) / str(self.index + 1) / str(self.attempt)
        paths = super()._save_skill_files(llm_output, str(target))
        if not paths:
            raise ValueError("No FILE blocks")
        root = target / candidate["name"]
        validation = validate_utf8_skill(root)
        source = (root / "SKILL.md").read_text(encoding="utf-8-sig")
        errors = validation["errors"]
        if _SDK_DESCRIPTION_ERROR in errors:
            description = parse_frontmatter(source).get("description")
            errors.remove(_SDK_DESCRIPTION_ERROR)
            if not isinstance(description, str) or not description.strip():
                errors.append("description must be a nonempty string.")
            validation["valid"] = not errors
        if validation["valid"]:
            lines = source.splitlines()
            if not any(line.strip() for line in lines[lines.index("---", 1) + 1:]):
                validation["valid"] = False
                validation["errors"].append("SKILL.md has no instructions")
        candidate.update(
            status="generated", validation=validation,
            path=str(root.relative_to(Path(output_base_dir).parent)),
            files=[str(Path(path).relative_to(root)) for path in paths],
            sha256=sha256(source.encode()).hexdigest(),
        )
        return paths


def _checked(payload, parse):
    print(json.dumps({"type": "host-call", **payload}), flush=True)
    while (text := json.loads(sys.stdin.readline())) is not None:
        try:
            result = parse(text)
        except ValueError as exc:
            reply = {"rejection": str(exc)}
            if payload["method"] == "metadata":
                reply["feedback"] = (
                    "The previous metadata was invalid. Return the requested JSON array with a lowercase "
                    "hyphen-separated name and a nonempty description for each candidate, or [] for none."
                )
            print(json.dumps(reply), flush=True)
            continue
        print(json.dumps({"rejection": None}), flush=True)
        return result
    return None


def _extract(request):
    creator = _Creator()
    trajectory = request["trajectory"]

    def metadata(text):
        creator.candidates.clear()
        items = creator._parse_candidate_metadata(text)
        if creator.metadata == "invalid":
            raise ValueError("Invalid SkillNet candidate metadata")
        return items

    items = _checked({"method": "metadata", "messages": [
        {"role": "system", "content": CANDIDATE_METADATA_SYSTEM_PROMPT},
        {"role": "user", "content": CANDIDATE_METADATA_USER_PROMPT_TEMPLATE.format(trajectory=trajectory)},
    ]}, metadata)
    if items is None:
        return {"metadata": "invalid", "candidates": creator.candidates}

    prompts = []
    for item in items:
        prompt = SKILL_CONTENT_USER_PROMPT_TEMPLATE.format(
            trajectory=trajectory, name=item["name"], description=item["description"],
        )
        prompts.append([
            {"role": "system", "content": SKILL_CONTENT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ])
    if prompts:
        print(json.dumps({"type": "host-call", "method": "generate", "prompts": prompts}), flush=True)

    attempts = [0] * len(items)
    pending = set(range(len(items)))
    while pending:
        index, text = json.loads(sys.stdin.readline())
        if index not in pending:
            raise ValueError("Unexpected SkillNet candidate index")
        if text is None:
            if not attempts[index]:
                creator.candidates[index].update(status="generation_failed", error="No complete output")
            pending.remove(index)
            continue
        attempts[index] += 1
        creator.index, creator.attempt = index, attempts[index]
        item = items[index]
        candidate = {"name": item["name"], "description": item["description"], "status": "generating"}
        creator.candidates[index] = candidate
        try:
            creator._save_skill_files(text, request["output"])
        except ValueError as exc:
            candidate.update(status="generation_failed", error=str(exc))
            rejection = str(exc)
        else:
            validation = candidate["validation"]
            rejection = None if validation["valid"] else " ".join(validation["errors"])
        reply = {"rejection": rejection}
        if rejection is None:
            pending.remove(index)
        else:
            reason_without_path = rejection.partition(":")[0]
            reply["feedback"] = (
                f"The previous package failed validation. {reason_without_path} Regenerate the complete package."
            )
        print(json.dumps(reply), flush=True)
    return {"metadata": creator.metadata, "candidates": creator.candidates}


def _route(request):
    sources, _ = read_analysis_sources(Path(request["sourcePath"]))
    skipped = False

    def parse(text):
        selection = SkillSelection.model_validate_json(unwrap_json(text))
        validate_selection(Exploration(selection), sources, request.get("k", 5))
        return text

    def select(payload):
        nonlocal skipped
        text = _checked(payload, parse)
        skipped = text is None
        return '{"skills": []}' if skipped else text

    host_adapter.call_host = select
    return {**host_adapter.route(request, None), "skipped": skipped}


if __name__ == "__main__":
    request = json.loads(sys.stdin.readline())
    try:
        result = _extract(request) if "trajectory" in request else _route(request)
    except Exception as exc:
        result = {"failure": type(exc).__name__, "error": str(exc)}
    print(json.dumps(result), flush=True)
