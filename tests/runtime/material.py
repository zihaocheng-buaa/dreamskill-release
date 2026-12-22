"""Read the model-visible sections in loopback tests, independently of the formatter."""

import re

import frontmatter
import yaml

from dreamskill.prompts.execution import SKILL_APPLICATION_PROMPT


_TITLES = {
    "Conversation": "task_input", "Current sessions": "sessions", "User evidence IDs": "user_evidence",
    "User feedback": "feedback", "Existing skills": "skills", "Earlier interactions": "episodes",
    "Learning decision": "decision", "Current skill": "prior_skill", "Skill history": "history",
    "Proposed edits": "edits", "Revision notes": "diagnostic_feedback",
}
_LISTS = {
    "sessions", "feedback", "task_results", "skill_catalog", "skills", "history", "edits", "active_skills",
    "preferences", "trials", "task_checks", "preference_checks",
}


def _session(record):
    session = {"session_id": record["Session"]}
    if "Events in order" in record:
        return session | {"events": record["Events in order"]}
    turns = []
    for row in record["Dialogue"]:
        label = next(iter(row))
        role, ref = label.split(" [", 1)
        assert ref.endswith("]")
        turn = {"role": role.lower(), "message_id": ref[:-1], "content": row[label]}
        if "Loaded skills" in row:
            skills = row["Loaded skills"]
            turn["selected_skills"] = None if skills == "Unknown" else [] if skills == "None" else skills
        turns.append(turn)
    return session | {"messages": turns}


def _document(content):
    assert content.startswith("# ")
    result = {}
    for part in re.split(r"\n\n# ", content[2:]):
        title, text = part.split("\n", 1)
        key = _TITLES.get(title, title.lower().replace(" ", "_"))
        if key in _LISTS:
            entries = [] if text == "(none)" else [
                yaml.safe_load(block + "\n") for block in re.split(r"\n\n(?=\S)", text)
            ]
            result[key] = [_session(item) for item in entries] if key == "sessions" else entries
        elif key == "task_input":
            result[key] = [{"role": role.lower(), "content": value}
                           for row in yaml.safe_load(text + "\n")["Dialogue"] for role, value in row.items()]
        elif key == "user_evidence":
            words = {m["message_id"]: m["content"] for s in result["sessions"] for m in s["messages"]
                     if m["role"] == "user"}
            words.update((item["feedback_id"], item["content"]) for item in result.get("feedback", []))
            refs = yaml.safe_load(text)["Citable IDs"]
            assert refs == list(words)
            result[key] = words
        else:
            value = {} if text == "(none)" else yaml.safe_load(text + "\n")
            result[key] = value["Text"] if key in {"diagnostic_feedback", "diff", "previous_request", "request", "response"} else value
    return result


def model_input(body):
    """Inspect the original input on both first calls and structured-output repairs."""
    system, *messages = body["messages"]
    assert system["role"] == "system"
    if body.get("response_format") or body.get("tool_choice") == "required":
        assert messages[0]["role"] == "user"
        return _document(messages[0]["content"])
    if messages and messages[0]["role"] == "system":
        guidance = messages.pop(0)
        assert guidance["content"] == SKILL_APPLICATION_PROMPT
        assert messages and messages[0]["role"] == "system"
    skills = []
    while messages and messages[0]["role"] == "system":
        post = frontmatter.loads(messages.pop(0)["content"])
        skills.append({**post.metadata, "content": post.content})
    conversation = []
    for message in messages:
        if message.get("tool_calls") or message["role"] == "tool":
            break
        assert message["role"] in ("user", "assistant")
        conversation.append(message)
    return {"messages": conversation, "skills": skills}
