"""Count the inserted history in the Flash 1017 non-thinking chat format.

The chat template comes from DeepSeek-V4.1-Flash-1017, revision
08c8657f02291e11b6f6b63e0e16014f8e748518, under the MIT License.

Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from collections.abc import Callable, Sequence
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Any

MODEL = "deepseek-v4.1-flash-1017"
DEFAULT_PATH = Path("workspace/eval-sdk/flash-1017/tokenizer.json")
TOKENIZER_SHA256 = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"

_ASSISTANT = "<｜Assistant｜></think>"


def tokenizer_data() -> bytes:
    """Return only the verified local tokenizer JSON, without loading publisher code."""
    path = os.environ.get("DREAMSKILL_FLASH_TOKENIZER") or DEFAULT_PATH
    try:
        data = Path(path).expanduser().read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read {path}. Set DREAMSKILL_FLASH_TOKENIZER to the Flash 1017 tokenizer.json") from exc
    if sha256(data).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("DREAMSKILL_FLASH_TOKENIZER does not match the Flash 1017 tokenizer.json SHA-256")
    return data


@lru_cache(maxsize=1)
def load_counter(data: bytes) -> Callable[[list[dict[str, Any]]], int]:
    """Share the verified tokenizer across learners without loading publisher code."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(data.decode("utf-8"))
    return lambda messages: len(tokenizer.encode(render_messages(messages), add_special_tokens=False))


def _invocation(function: dict[str, Any]) -> str:
    arguments = function["arguments"]
    for _ in range(2):
        if not isinstance(arguments, str):
            break
        try:
            arguments = json.loads(arguments)
        except (ValueError, RecursionError):
            break
    if not isinstance(arguments, dict):
        arguments = {"arguments": function["arguments"]}
    fields = []
    for name, value in arguments.items():
        string = isinstance(value, str)
        content = value if string else json.dumps(value, ensure_ascii=False)
        fields.append(
            f'<｜DSML｜ parameter name="{name}" string="{str(string).lower()}">{content}</｜DSML｜ parameter>'
        )
    return f'<｜DSML｜ invoke name="{function["name"]}">\n' + "\n".join(fields) + "\n</｜DSML｜ invoke>"


def render_messages(messages: Sequence[dict[str, Any]]) -> str:
    """Render ordered PA messages, including DSML calls and consecutive result blocks."""
    parts = []
    previous = None
    for message in messages:
        role = message["role"]
        text = message.get("content") or ""
        if role == "system":
            parts.append("<｜System｜>" + text)
        elif role in ("user", "tool"):
            parts.append("\n\n" if previous in ("user", "tool") else "<｜User｜>")
            parts.append(text if role == "user" else f"<tool_result>{text}</tool_result>")
        elif role == "assistant":
            parts.append(_ASSISTANT + text)
            if calls := message.get("tool_calls"):
                block = "\n".join(_invocation(call["function"]) for call in calls)
                parts.append(f"\n\n<｜DSML｜ calls>\n{block}\n</｜DSML｜ calls>")
            parts.append("<｜end▁of▁sentence｜>")
        else:
            raise ValueError("unsupported Flash chat message")
        previous = role
    return "".join(parts)
