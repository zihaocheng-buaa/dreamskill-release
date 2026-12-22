"""Measure the actual Qwen4 chat template before dispatch, with optional recall kept separate."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

from .models_evidence import ModelCallError

_FILES = {
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
}


class ContextOverflow(ModelCallError):
    """Even the required material would exceed the configured context."""


@lru_cache(maxsize=1)
def _encoder(directory: Path):
    try:
        import tiktoken
    except ImportError:
        raise ValueError("Qwen4 context measurement requires tiktoken in the evaluation environment") from None
    assets = {}
    for name, digest in _FILES.items():
        try:
            data = (directory / name).read_bytes()
        except OSError:
            raise ValueError(f"cannot read {name} under DREAMSKILL_QWEN4_TOKENIZER_DIR") from None
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Qwen4 tokenizer digest mismatch for {name}")
        assets[name] = data
    ranks = {
        base64.b64decode(token): int(rank)
        for token, rank in (line.split() for line in assets["tiktoken.model"].splitlines() if line)
    }
    config = json.loads(assets["tokenizer_config.json"])
    tokenizer = tiktoken.Encoding(
        name="qwen4", pat_str=config["pretokenize_regex"], mergeable_ranks=ranks,
        special_tokens={entry["content"]: int(i) for i, entry in config["added_tokens_decoder"].items()},
    )

    class Counter:
        def tokenize_segment(self, text, *, allow_special=False):
            return tokenizer.encode(text, allowed_special="all") if allow_special else tokenizer.encode_ordinary(text)

    module = ModuleType("_dreamskill_pinned_qwen4")
    sys.modules[module.__name__] = module
    exec(compile(assets["encoding_qwen4.py"], "encoding_qwen4.py", "exec"), module.__dict__)
    encoder = module.Qwen4ChatEncoder(Counter())
    encoder.strict_arguments = False
    return encoder


@dataclass(frozen=True)
class ContextBudget:
    encoder: Any
    window: int
    output: int
    effort: str
    preserve_thinking: bool | None

    @classmethod
    def load(cls, settings) -> ContextBudget | None:
        if settings.context_window is None:
            return None
        if settings.model.rsplit("/", 1)[-1].lower() != "qwen4-35b-a3b":
            raise ValueError("context_window requires the verified Qwen4-35B-A3B chat template")
        output = settings.max_completion_tokens
        if output is None or output >= settings.context_window:
            raise ValueError("context_window must exceed the configured max_completion_tokens")
        template = settings.chat_template_kwargs
        effort = template.reasoning_effort if template else settings.reasoning_effort
        if effort not in ("high", "low", "xhigh"):
            raise ValueError("Qwen4 context measurement requires a supported explicit reasoning_effort")
        location = os.environ.get("DREAMSKILL_QWEN4_TOKENIZER_DIR")
        if not location:
            raise ValueError("set DREAMSKILL_QWEN4_TOKENIZER_DIR for context_window")
        encoder = _encoder(Path(location).expanduser().resolve())
        return cls(encoder, settings.context_window, output, effort, template.preserve_thinking if template else None)

    def limit(self, tools) -> int:
        """Allow for tool argument serialization differences at the serving boundary."""
        return self.window - self.output - (64 if tools else 0)

    def count(self, messages, tools) -> int:
        options = {} if self.preserve_thinking is None else {"preserve_thinking": self.preserve_thinking}
        return len(self.encoder.render_tokens(
            list(messages), tools=list(tools or ()), reasoning_effort=self.effort, add_generation_prompt=True, **options,
        ))

    def check(self, messages, tools) -> int:
        count = self.count(messages, tools)
        limit = self.limit(tools)
        if count > limit:
            raise ContextOverflow(f"input needs {count} tokens, limit {limit} after reserving output and tools")
        return count


def fit_notes(request, entries, direct, budget: ContextBudget | None):
    """Preserve exact in-budget input. On overflow prefer direct hits, rendering in original order."""
    def prefix(texts):
        text = "".join(texts)
        return [{"role": "system", "content": "Conversation memories for reference:\n" + text}] if text else []

    full = prefix(text for _, text in entries)
    if budget is None:
        return full, {}

    def count(extra):
        messages = [request.messages[0], *extra, *request.messages[1:]]
        return budget.count(messages, request.tools)

    original = count(full)
    limit = budget.limit(request.tools)
    if original <= limit:
        return full, {"input_tokens": original, "kept_tokens": original, "removed": 0}
    unique = dict(entries)
    ranked = list(dict.fromkeys([*direct, *unique]))

    def select(n):
        keep = set(ranked[:n])
        return prefix(text for index, text in unique.items() if index in keep)

    extra = select(len(ranked))
    kept = count(extra)
    if kept > limit:
        budget.check(request.messages, request.tools)
        low, high = 0, len(ranked)
        while high - low > 1:
            mid = (low + high) // 2
            if count(select(mid)) <= limit:
                low = mid
            else:
                high = mid
        extra = select(low)
        kept = count(extra)
        ranked = ranked[:low]
    return extra, {
        "input_tokens": original, "kept_tokens": kept, "removed": len(entries) - len(ranked),
        "duplicates": len(entries) - len(unique), "dropped_unique": len(unique) - len(ranked),
        "kept_indices": ranked,
    }
