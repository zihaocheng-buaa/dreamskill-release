"""Loopback transport for the benchmark's OpenAI-compatible clients."""
import hmac
import json
import threading
import time
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from zoneinfo import ZoneInfo

import httpx

from settings import ALIAS, MODEL, QWEN, SCORE

ROLE_MODELS = {"review": MODEL, "score": SCORE, "pa": ALIAS, "sim": ALIAS, "memory": MODEL}
ZONE = ZoneInfo("Asia/Shanghai")


def wire(role, src):
    actual = src.get("model")
    if actual != ROLE_MODELS[role]:
        raise ValueError("Unexpected model for role")
    body = {k: src[k] for k in ("messages", "tools", "tool_choice", "response_format", "stream",
                                "stop", "parallel_tool_calls") if k in src}
    body.update(temperature=1.0, max_tokens=16384)
    if role == "score":
        body.update(model=QWEN, reasoning_effort="high", top_p=0.95, top_k=20, min_p=0.0,
                    presence_penalty=0.0, repetition_penalty=1.0)
    else:
        body.update(model=MODEL, thinking={"type": "disabled"})
    if body.get("stream"):
        body.update(stream_options={"include_usage": True})
    return body


def meter(row, chunk):
    if chunk.get("model"):
        row["model_returned"] = chunk["model"]
    for choice in chunk.get("choices") or []:
        if choice.get("finish_reason"):
            row["finish"] = choice["finish_reason"]
    usage = chunk.get("usage")
    if not usage:
        return
    row.update(input=usage.get("prompt_tokens"), output=usage.get("completion_tokens"),
               cached=usage.get("prompt_cache_hit_tokens", (usage.get("prompt_tokens_details") or {}).get("cached_tokens")),
               reasoning=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"))
    if row["input"] is not None and row["output"] is not None:
        at = datetime.fromtimestamp(row["start"], ZONE)
        rate = 2 if at.weekday() < 5 and (9 <= at.hour < 12 or 14 <= at.hour < 18) else 1
        row["cny"] = 0 if row["model"] == QWEN else rate * (
            row["input"] - 0.98 * (row["cached"] or 0) + 4 * row["output"]) / 1e6


def restore_question_ids(raw, allowed):
    """Restore omitted namespaces only for a unique, complete one-to-one match."""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return raw, 0
    items = payload.get("verdicts") if isinstance(payload, dict) else None
    if not isinstance(items, list) or len(items) != len(allowed):
        return raw, 0
    seen = set()
    count = 0
    for item in items:
        key = item.get("question_id") if isinstance(item, dict) else None
        if not isinstance(key, str) or not key:
            return raw, 0
        if key not in allowed:
            matches = [name for name in allowed if name.endswith(":" + key)]
            if len(matches) != 1:
                return raw, 0
            key = item["question_id"] = matches[0]
            count += 1
        if key in seen:
            return raw, 0
        seen.add(key)
    if not count or seen != set(allowed):
        return raw, 0
    return json.dumps(payload, ensure_ascii=False), count


def review_stream(lines, body, row):
    """Reassemble the judge's JSON across SSE chunks. Leave other frames intact."""
    lines = list(lines)
    parts = []
    for i, line in enumerate(lines):
        if not line.startswith("data:") or line[5:].strip() == "[DONE]":
            continue
        frame = json.loads(line[5:])
        for choice in frame.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                parts.append((i, frame, delta))
    if parts and row.get("schema") == "verdicts":
        schema = body["response_format"]["json_schema"]["schema"]
        allowed = schema["properties"]["verdicts"]["items"]["properties"]["question_id"]["enum"]
        raw = "".join(delta["content"] for _, _, delta in parts)
        fixed, count = restore_question_ids(raw, allowed)
        if count:
            row["restored_question_ids"] = count
            for i, frame, delta in parts:
                delta["content"] = fixed if i == parts[-1][0] else ""
                lines[i] = "data: " + json.dumps(frame)
    return lines


class Gateway(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, port, root, token, deepseek, nodes):
        super().__init__(("127.0.0.1", port), Handler)
        self.root, self.token, self.deepseek, self.nodes = root, token, deepseek, nodes
        self.lock = threading.Lock()
        self.counter = 0
        self.blocked = threading.Event()

    def log(self, **row):
        with self.lock, (self.root / "meter.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    def target(self, role):
        if role == "score":
            with self.lock:
                selected = self.counter % len(self.nodes)
                self.counter += 1
            return self.nodes[selected]
        return self.deepseek


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, data):
        raw = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def role(self, suffix):
        role = self.path.split("/")[1]
        prefix = f"/{role}" + ("/openrouter" if role in {"pa", "sim"} else "") + "/v1"
        if (role not in ROLE_MODELS or self.path != prefix + suffix
                or not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + self.server.token)):
            self.send(403, {})
            return None
        return role

    def do_GET(self):
        role = self.role("/models")
        if role:
            self.send(200, {"data": [{"id": ROLE_MODELS[role], "supported_parameters": [
                "response_format", "temperature", "max_tokens", "tools", "tool_choice"]}]})

    def do_POST(self):
        role = self.role("/chat/completions")
        if not role:
            return
        if self.server.blocked.is_set():
            return self.send(403, {"error": {"message": "Metering requires review"}})
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            body = wire(role, data)
        except ValueError:
            self.server.log(t=time.time(), role=role, event="model_mismatch")
            return self.send(400, {"error": {"message": "model mismatch"}})
        endpoint, key, index = self.server.target(role)
        row = dict(id=uuid.uuid4().hex, start=time.time(), role=role, model=body["model"],
                   thinking=body.get("thinking", {}).get("type"), effort=body.get("reasoning_effort"),
                   temperature=body["temperature"],
                   node=index, stream=bool(body.get("stream")), tools=len(body.get("tools") or []),
                   schema=((body.get("response_format") or {}).get("json_schema") or {}).get("name"))
        self.server.log(event="start", **row)
        started = False
        disconnected = False
        try:
            with httpx.Client(timeout=570, trust_env=False, transport=httpx.HTTPTransport(
                    retries=1, trust_env=False)) as client, client.stream(
                    "POST", endpoint + "/chat/completions", json=body,
                    headers={"Authorization": "Bearer " + key}) as resp:
                row["status"] = resp.status_code
                if resp.status_code != 200:
                    err = resp.read().decode(errors="replace").lower()
                    row["issue"] = next((k for k in ("context length", "context_length", "max_tokens",
                        "tool_choice", "tools", "reasoning", "temperature", "schema", "model", "quota",
                        "rate limit", "auth", "response_format", "messages", "unsupported") if k in err), "http")
                    if resp.status_code >= 500 and body["model"] == MODEL:
                        row["unknown"] = True
                        self.server.blocked.set()
                    return self.send(resp.status_code, {"error": {"message": row["issue"]}})
                if not row["stream"]:
                    payload = json.loads(resp.read())
                    meter(row, payload)
                    self.send(200, payload)
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    started = True
                    lines = resp.iter_lines()
                    if role == "review":
                        lines = review_stream(lines, body, row)
                    for line in lines:
                        if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
                            meter(row, json.loads(line[5:]))
                        if not disconnected:
                            try:
                                self.wfile.write((line + "\n").encode())
                                self.wfile.flush()
                            except (ConnectionError, OSError):
                                disconnected = True
                                row["disconnected"] = True
        except Exception as exc:
            row["issue"] = type(exc).__name__
            if not started:
                self.send(502, {"error": {"message": row["issue"]}})
        finally:
            if "cny" not in row and row.get("status", 200) == 200:
                row["unknown"] = True
                if row["model"] == MODEL:
                    self.server.blocked.set()
            self.server.log(event="end", end=time.time(), **row)


def ready(node):
    endpoint, key, index = node
    try:
        with httpx.Client(timeout=6, trust_env=False, headers={"Authorization": "Bearer " + key}) as client:
            return (client.get(endpoint[:-3] + "/ready").status_code == 200 and
                    QWEN in {d["id"] for d in client.get(endpoint + "/models").json()["data"]})
    except (httpx.HTTPError, KeyError, ValueError):
        return False
