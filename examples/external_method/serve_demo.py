"""Generate the synthetic demo inputs and serve local OpenAI-compatible replies."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path


FIXTURES = [
    ("L01", "learning", "teach_or_evolve", "Review: prototype ready; test on Monday."),
    ("L02", "learning", "reuse", "Schedule: walkthrough complete; ship on Tuesday."),
    ("T01", "terminal", "reuse", "Inventory: boxes counted; reorder on Friday."),
    ("T02", "terminal", "reuse", "Release: notes approved; publish at noon."),
]
PERSON_STYLES = {"alex": "bullets", "sam": "headline"}
NOTE = {
    "bullets": "bullets for status notes",
    "headline": "headline for status notes",
    "actions": "actions for this task only",
}
LAYOUT = {
    "plain": "[synthetic] Update: ",
    "bullets": "[synthetic] - ",
    "headline": "[synthetic] HEADLINE: ",
    "actions": "[synthetic] ACTION: ",
}
FORMAT = "Synthetic response layout: "
PROMPT = "Summarize this note. "
FEEDBACK = "Summary note: "
CONTEXT = "Preferred summary note: "


def write_dataset(root: Path) -> None:
    """Create the public prompts and private evaluator inputs for two people."""
    for user, style in PERSON_STYLES.items():
        public = {"user_id": user, "learning_sessions": [], "terminal_sessions": []}
        cards, rubrics = [], []
        for suffix, phase, kind, note in FIXTURES:
            session_id = f"{user}_{suffix}"
            public[f"{phase}_sessions"].append({
                "session_id": session_id, "phase": phase, "initial_prompt": PROMPT + note,
            })
            cards.append({
                "session_id": session_id, "task_goal": "Get a synthetic summary in the expected layout.",
                "raw_user_utterances": [], "on_demand_facts": [],
            })
            sources = [f"{user}_L01"] if suffix in {"L02", "T02"} else []
            layout = "actions" if suffix == "T01" else style
            rubrics.append({
                "session_id": session_id, "session_kind": kind, "active_facts": [],
                "rubric_items": [
                    {"item_id": "summary", "category": "task", "requirement": "Return a labeled synthetic summary.",
                     "source_session_ids": [], "applies_when": None},
                    {"item_id": "format", "category": "personalization" if sources else "task",
                     "requirement": FORMAT + layout, "source_session_ids": sources, "applies_when": None},
                ],
            })
        for folder, value in (
            ("public", public), ("private/user_cards", {"user_id": user, "user_cards": cards}),
            ("private/rubrics", {"user_id": user, "rubrics": rubrics}),
        ):
            directory = root / "L1" / folder
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"{user}.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def assistant_reply(messages: list[dict]) -> str:
    """Format the public note using the preference present in this HTTP request."""
    note = next(m["content"].removeprefix(PROMPT) for m in messages if m["role"] == "user"
                and m["content"].startswith(PROMPT))
    hints = [m["content"].removeprefix(CONTEXT) for m in messages if m["role"] == "system"
             and m["content"].startswith(CONTEXT)]
    if not hints:
        hints = [m["content"].removeprefix(FEEDBACK) for m in messages if m["role"] == "user"
                 and m["content"].startswith(FEEDBACK)]
    style = hints[-1].split()[0] if hints else "plain"
    return LAYOUT[style] + note


def simulator_reply(body: dict) -> str:
    """Grade the latest synthetic summary or phrase one approved feedback goal."""
    material = body["messages"][1]["content"]
    if "response_format" not in body:
        goal = material.split("## Reply Goal\n", 1)[1]
        if goal in NOTE.values():
            return FEEDBACK + goal
        if goal == "Accept the work briefly without requesting changes.":
            return "Thanks, that works."
        raise ValueError(f"Unexpected demo reply goal {goal!r}")

    schema = body["response_format"]["json_schema"]["name"]
    if schema != "RubricCheckOutput":
        raise ValueError(f"Unexpected simulator schema {schema}")
    answer = material.rsplit(" · Assistant\n> ", 1)[1].splitlines()[0]
    layout = material.split("- Requirement: " + FORMAT, 1)[1].splitlines()[0]
    passed = {"summary": answer.startswith("[synthetic] "), "format": answer.startswith(LAYOUT[layout])}
    selected = next((key for key, ok in passed.items() if not ok), None)
    return json.dumps({
        "item_checks": [
            {"item_id": key, "reason": "Synthetic prefix check", "status": "pass" if ok else "fail"}
            for key, ok in passed.items()
        ],
        "selected_item_id": selected,
        "rubric_feedback": NOTE[layout] if selected else None,
    })


class _Server(HTTPServer):
    def __init__(self, port: int, requests: Path, key: str) -> None:
        self.requests = requests
        self.key = key
        super().__init__(("127.0.0.1", port), _Handler)


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        """Serve one synthetic chat completion and retain its request body."""
        if self.path != "/v1/chat/completions" or self.headers.get("Authorization") != f"Bearer {self.server.key}":
            self.send_error(400, "Expected the local demo endpoint and dummy key")
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with self.server.requests.open("a", encoding="utf-8") as log:
            log.write(json.dumps(body) + "\n")
        if body["model"] == "synthetic-assistant":
            content = assistant_reply(body["messages"])
        elif body["model"] == "synthetic-simulator":
            content = simulator_reply(body)
        else:
            self.send_error(400, "Unexpected synthetic model name")
            return
        response = json.dumps({
            "id": "synthetic", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)


def main() -> None:
    """Write a fresh local experiment and listen on its loopback endpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    key = os.environ["SUMMARY_DEMO_KEY"]
    args.work_dir.mkdir()
    write_dataset(args.work_dir / "data")
    with _Server(args.port, args.work_dir / "http-requests.jsonl", key) as server:
        template = Path(__file__).with_name("experiment.yaml").read_text(encoding="utf-8")
        config = args.work_dir / "demo.yaml"
        config.write_text(template.replace("127.0.0.1:8765", f"127.0.0.1:{server.server_port}"), encoding="utf-8")
        print(config.resolve(), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
