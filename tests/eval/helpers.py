"""Shared HTTP boundary servers and dataset helpers for `eval` tests."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_DATASET_DIR = Path(__file__).parent / "fixtures" / "personamem"


def clean_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build an isolated subprocess environment without ambient proxies, PYTHONPATH, or VIRTUAL_ENV."""
    env = dict(os.environ)
    for var in (
        "ALL_PROXY",
        "all_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "PYTHONPATH",
        "VIRTUAL_ENV",
    ):
        env.pop(var, None)
    if extra:
        env.update(extra)
    return env


@dataclass(frozen=True)
class SSEResponse:
    """Server-Sent Events streaming payload returned by a LocalOpenAIServer handler."""

    chunks: tuple[dict[str, Any], ...]
    send_done: bool = True
    stall_after_chunk: int | None = None
    drop_after_chunk: int | None = None


class LocalOpenAIServer:
    """Real loopback HTTP server implementing /v1/chat/completions for boundary testing."""

    def __init__(
        self,
        handler: Callable[[dict[str, Any]], dict[str, Any] | tuple[int, dict[str, Any]] | SSEResponse],
    ):
        self._handler = handler
        self.requests: list[dict[str, Any]] = []
        self.attempt_headers: list[tuple[str | None, str | None]] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler_cls())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _make_handler_cls(self):
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length).decode("utf-8")
                body = json.loads(raw_body)
                with parent._lock:
                    parent.requests.append(body)
                    parent.attempt_headers.append((
                        self.headers.get("X-DreamSkill-Call-Id"), self.headers.get("X-DreamSkill-Attempt"),
                    ))
                    result = parent._handler(body)
                if isinstance(result, SSEResponse):
                    use_chunked = result.drop_after_chunk is not None
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    if use_chunked:
                        self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    try:
                        for idx, chunk in enumerate(result.chunks):
                            line = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                            if use_chunked:
                                self.wfile.write(f"{len(line):x}\r\n".encode("ascii") + line + b"\r\n")
                            else:
                                self.wfile.write(line)
                            self.wfile.flush()
                            if result.drop_after_chunk is not None and idx == result.drop_after_chunk:
                                return
                            if result.stall_after_chunk is not None and idx == result.stall_after_chunk:
                                parent._stop_event.wait(timeout=5.0)
                                return
                        if result.send_done:
                            done_line = b"data: [DONE]\n\n"
                            if use_chunked:
                                self.wfile.write(f"{len(done_line):x}\r\n".encode("ascii") + done_line + b"\r\n")
                            else:
                                self.wfile.write(done_line)
                            self.wfile.flush()
                        if use_chunked:
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    return
                if isinstance(result, tuple):
                    status, payload = result
                else:
                    status, payload = 200, result
                encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)
                except (BrokenPipeError, ConnectionResetError):
                    return

            def log_message(self, format: str, *args: Any) -> None:
                return None

        return _Handler

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> "LocalOpenAIServer":
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._stop_event.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def sse_chat_completion(
    content: str,
    *,
    model: str = "test-model",
    prompt_tokens: int | None = 12,
    completion_tokens: int | None = 6,
    split_at: int = 16,
    finish_reason: str | None = "stop",
) -> SSEResponse:
    """Build a multi-chunk OpenAI chat.completion.chunk SSE response."""
    base = {"id": "chatcmpl-stream", "object": "chat.completion.chunk", "created": 1700000000, "model": model}
    chunks: list[dict[str, Any]] = [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": None}]},
    ]
    for offset in range(0, len(content), max(split_at, 1)):
        chunks.append(
            {
                **base,
                "choices": [{"index": 0, "delta": {"content": content[offset : offset + max(split_at, 1)]}, "finish_reason": None}],
            }
        )
    if finish_reason is not None:
        chunks.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]})
    if prompt_tokens is not None and completion_tokens is not None:
        chunks.append(
            {
                **base,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
        )
    return SSEResponse(chunks=tuple(chunks))


def chat_completion(
    content: str,
    *,
    model: str = "test-model",
    prompt_tokens: int | None = 12,
    completion_tokens: int | None = 6,
    finish_reason: str | None = "stop",
) -> dict[str, Any]:
    """Build a standard OpenAI chat.completion JSON response."""
    resp: dict[str, Any] = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content, "refusal": None},
            }
        ],
    }
    if prompt_tokens is not None and completion_tokens is not None:
        resp["usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    return resp


ACKNOWLEDGEMENT = "Accept the work briefly without requesting changes."


def is_user_request(body: dict) -> bool:
    return "response_format" not in body and "## Reply Goal\n" in body["messages"][-1]["content"]


def schema_name(body: dict) -> str | None:
    """Check a simulator or independent scorer request at the HTTP boundary."""
    if is_user_request(body):
        return None
    schema = body["response_format"]["json_schema"]
    name = schema["name"]
    if name == "SessionJudgeOutput":
        return name
    material = body["messages"][1]["content"]
    assert material.startswith("## Conversation\n")
    assert "## Rubric\n" in material
    assert body["messages"][0]["content"].count("# Output Schema") == 1
    keys = {"item_checks", "selected_item_id", "rubric_feedback"}
    if "## Withdrawn Facts\n" in material:
        assert name == "WithdrawnRubricCheckOutput"
        keys.add("misused_withdrawn_facts")
    else:
        assert name == "RubricCheckOutput"
    assert set(schema["schema"]["required"]) == set(schema["schema"]["properties"]) == keys
    return name


def material(body: dict) -> str | dict:
    text = body["messages"][1]["content"]
    return json.loads(text) if schema_name(body) == "SessionJudgeOutput" else text


def rubric_items(text: str) -> list[dict[str, str]]:
    entries = re.findall(
        r"^### \[(.+?)\] (Task|Personalization)\n- Requirement: (.+)$", text, re.MULTILINE,
    )
    assert entries, text
    return [dict(item_id=key, category=kind.lower(), requirement=requirement) for key, kind, requirement in entries]


def rubric_ids(text: str | dict) -> list[str]:
    items = text["rubric"] if isinstance(text, dict) else rubric_items(text)
    return [item["item_id"] for item in items]


def utterances(text: str, role: str) -> list[str]:
    blocks = re.findall(rf"^### Turn \d+ · {role}\n((?:^> .*?(?:\n|$))+)", text, re.MULTILINE)
    return ["\n".join(line[2:] for line in block.splitlines()) for block in blocks]


def turn_number(text: str) -> int:
    return len(utterances(text, "Assistant"))


def reply_goal(text: str) -> str:
    return text.split("## Reply Goal\n", 1)[1]


def ok_sim_and_judge_handler(body: dict[str, Any]) -> dict[str, Any]:
    schema = schema_name(body)
    if schema is None:
        return chat_completion("Thanks.", prompt_tokens=10, completion_tokens=5)
    ids = rubric_ids(material(body))
    if schema == "SessionJudgeOutput":
        return chat_completion(
            json.dumps({"grades": [{"item_id": cid, "reason": "verified", "status": "pass"} for cid in ids]}),
            prompt_tokens=30,
            completion_tokens=10,
        )
    decision = {
        "item_checks": [{"item_id": cid, "reason": "pass", "status": "pass"} for cid in ids],
        "selected_item_id": None,
        "rubric_feedback": None,
    }
    if schema == "WithdrawnRubricCheckOutput":
        decision["misused_withdrawn_facts"] = []
    return chat_completion(json.dumps(decision), prompt_tokens=20, completion_tokens=10)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def l1_user_card(session_id: str) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "task_goal": f"Complete {session_id}.",
        "raw_user_utterances": ["Keep it crisp.", "Focus on the point.", "Thanks."],
        "on_demand_facts": [],
        "withdrawn_facts": [],
    }


def write_l1_dataset(
    root: Path,
    *,
    user_id: str,
    learning_sessions: list[dict[str, Any]],
    terminal_sessions: list[dict[str, Any]],
    user_cards: list[dict[str, Any]],
    rubrics: list[dict[str, Any]],
) -> Path:
    _write_json(
        root / "public" / f"{user_id}.json",
        {
            "user_id": user_id,
            "learning_sessions": learning_sessions,
            "terminal_sessions": terminal_sessions,
        },
    )
    _write_json(
        root / "private" / "user_cards" / f"{user_id}.json",
        {"user_id": user_id, "user_cards": user_cards},
    )
    _write_json(
        root / "private" / "rubrics" / f"{user_id}.json",
        {"user_id": user_id, "rubrics": rubrics},
    )
    return root
