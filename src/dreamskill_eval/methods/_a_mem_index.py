"""Offline MiniLM encoding and the SimpleEmbeddingRetriever cosine ranking from A-MEM."""

from __future__ import annotations

from hashlib import file_digest, sha256
import os
from pathlib import Path
from time import perf_counter
from typing import Any

from ..method import Resources

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
_FILES = {
    "1_Pooling/config.json": "4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23",
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "config_sentence_transformers.json": "061ca9d39661d6c6d6de5ba27f79a1cd5770ea247f8d46412a68a498dc5ac9f3",
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
    "sentence_bert_config.json": "fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def model_directory(variable: str) -> Path:
    """Check weights, model configuration and tokenizer without importing an SDK."""
    value = os.environ.get(variable)
    if not value:
        raise ValueError(f"set {variable} to the local {MODEL} directory at {REVISION}")
    path = Path(value).expanduser().resolve()
    for name, expected in _FILES.items():
        try:
            with (path / name).open("rb") as source:
                actual = file_digest(source, "sha256").hexdigest()
        except OSError as exc:
            raise ValueError(f"{variable}: missing or unreadable {name}") from exc
        if actual != expected:
            raise ValueError(f"{variable}: {name} does not match {MODEL} at {REVISION}")
    return path


class Encoder:
    """Share only the local inference model across one person's independent indices."""

    def __init__(self, variable: str, resources: Resources):
        path = model_directory(variable)
        from sentence_transformers import SentenceTransformer

        self.resources = resources
        self.model = SentenceTransformer(
            str(path), local_files_only=True, trust_remote_code=False,
            model_kwargs={"use_safetensors": True}, device="cpu",
        )
        resources.record("a_mem_encoder", model=MODEL, revision=REVISION, device="cpu", files=_FILES)

    def encode(self, text: str, operation: str, source: str) -> Any:
        """Count one local encoding separately from managed generation, including failures."""
        started = perf_counter()
        vector = tokens = None
        try:
            tokens = int(self.model.preprocess([text])["attention_mask"].sum())
            vector = self.model.encode([text])[0]
            return vector
        finally:
            self.resources.record(
                "a_mem_embedding", model=MODEL, revision=REVISION, operation=operation, source=source,
                input_sha256=sha256(text.encode()).hexdigest(), input_tokens=tokens,
                dimensions=len(vector) if vector is not None else None,
                status="succeeded" if vector is not None else "failed",
                latency_ms=(perf_counter() - started) * 1000,
            )

    @staticmethod
    def rank(query: Any, vectors: list[Any], k: int) -> list[tuple[int, float]]:
        """Preserve the author's float precision, argsort and reverse-order tie behavior."""
        import numpy as np
        from sklearn.metrics.pairwise import cosine_similarity

        scores = cosine_similarity([query], np.stack(vectors))[0]
        return [(int(i), float(scores[i])) for i in np.argsort(scores)[-k:][::-1]]
