"""Real loopback OpenAI-compatible HTTP server (JSON + SSE) for runtime protocol tests."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any


@dataclass(frozen=True)
class RecordedHTTPRequest:
    method: str
    path: str
    headers: dict[str, str]
    body: dict[str, Any]
    received_at: float


@dataclass(frozen=True)
class JsonResponse:
    body: dict[str, Any]
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    delay: float = 0.0


@dataclass(frozen=True)
class SseResponse:
    chunks: list[dict[str, Any]]
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    chunk_delay: float = 0.0
    include_done: bool = True
    drop_after: int | None = None
    wait_event: threading.Event | None = None
    first_chunk_sent: threading.Event | None = None
    client_disconnected: threading.Event | None = None


def chat_completion(
    content: Any,
    *,
    model: str = "test-model",
    completion_id: str = "chatcmpl-test",
    finish_reason: str | None = "stop",
    refusal: str | None = None,
    reasoning_content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    usage: dict[str, int] | None = None,
    include_usage: bool = True,
) -> dict[str, Any]:
    if content is not None and not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if refusal is not None:
        message["refusal"] = refusal
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    payload: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
    }
    if include_usage:
        payload["usage"] = usage if usage is not None else {
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30,
        }
    return payload


def sse_chunk(
    *,
    model: str = "test-model",
    completion_id: str = "chatcmpl-stream",
    role: str | None = None,
    content: str | None = None,
    reasoning_content: str | None = None,
    refusal: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    delta: dict[str, Any] = {}
    if role is not None:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    if reasoning_content is not None:
        delta["reasoning_content"] = reasoning_content
    if refusal is not None:
        delta["refusal"] = refusal
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def sse_usage_chunk(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int | None = None,
    model: str = "test-model",
    completion_id: str = "chatcmpl-stream",
) -> dict[str, Any]:
    usage_obj: dict[str, int] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }
    if total_tokens is not None:
        usage_obj["total_tokens"] = total_tokens
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": model,
        "choices": [],
        "usage": usage_obj,
    }


@contextmanager
def local_openai_server(
    handler: Callable[[RecordedHTTPRequest], JsonResponse | SseResponse],
    *,
    base_path: str = "/v1",
):
    """Run a threaded loopback HTTP server speaking OpenAI Chat Completions JSON and SSE."""
    requests: list[RecordedHTTPRequest] = []
    lock = threading.Lock()
    stop_event = threading.Event()

    class RequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
            record = RecordedHTTPRequest(
                method="POST",
                path=self.path,
                headers={k.lower(): v for k, v in self.headers.items()},
                body=body,
                received_at=time.monotonic(),
            )
            with lock:
                requests.append(record)
            response = handler(record)
            try:
                if isinstance(response, SseResponse):
                    self._send_sse(response)
                else:
                    self._send_json(response)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def _send_json(self, response: JsonResponse) -> None:
            if response.delay > 0:
                stop_event.wait(response.delay)
            payload = json.dumps(response.body, ensure_ascii=False).encode("utf-8")
            self.send_response(response.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            for key, value in response.headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()

        def _send_sse(self, response: SseResponse) -> None:
            self.send_response(response.status)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            for key, value in response.headers.items():
                self.send_header(key, value)
            self.end_headers()

            def write_chunk(data: bytes) -> None:
                self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
                self.wfile.flush()

            for idx, chunk in enumerate(response.chunks):
                if response.chunk_delay > 0:
                    stop_event.wait(response.chunk_delay)
                frame = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")
                write_chunk(frame)
                if idx == 0 and response.first_chunk_sent is not None:
                    response.first_chunk_sent.set()
                if idx == 0 and response.client_disconnected is not None:
                    self.connection.settimeout(10)
                    try:
                        eof = not self.connection.recv(1)
                    except ConnectionResetError:
                        eof = True
                    if eof:
                        response.client_disconnected.set()
                    return
                if response.wait_event is not None and idx == 0:
                    while not response.wait_event.is_set() and not stop_event.is_set():
                        response.wait_event.wait(0.05)
                if response.drop_after is not None and idx + 1 >= response.drop_after:
                    self.close_connection = True
                    return

            if response.include_done:
                write_chunk(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), RequestHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield f"http://{host}:{port}{base_path}", requests
    finally:
        stop_event.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
