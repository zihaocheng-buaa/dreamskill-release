"""Use the pinned AutoSkill SDK with local embeddings and runner-owned generation."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from time import perf_counter

from autoskill import AutoSkill, AutoSkillConfig
from autoskill.interactive import InteractiveConfig, LLMQueryRewriter, LLMSkillSelector
from autoskill.interactive.retrieval import retrieve_hits_by_scope
from autoskill.interactive.session import InteractiveSession, _format_hit, _top_reference_from_hits
from autoskill.interactive.usage_tracking import LLMSkillUsageJudge, build_query_key
from autoskill.management.extraction import _candidate_from_obj
from autoskill.management.maintenance import _normalize_action
from autoskill.management.stores.inmemory import InMemorySkillStore
from autoskill.render import render_skills_context, select_skills_for_context
from autoskill.utils.json import json_from_llm_text
from json_repair import loads

from ..method import Resources
from ..models import InvalidOutput

_MAINTENANCE = {
    "You are AutoSkill's Skill Set Manager.": "maintain",
    "You are AutoSkill's capability identity judge.": "identity",
    "You are AutoSkill's Skill Merger.": "merge",
}


def connector(config):
    """Supply the same scoped provider to the SDK extractor and maintainer."""
    return config["provider_instance"]


class Provider:
    """Bridge a blocking SDK operation to the current model scope and join it on cancellation."""

    def __init__(self, resources: Resources, role: str):
        self.model = resources.model
        self.role = role
        self.loop = asyncio.get_running_loop()
        self.active = None
        self.stopped = False
        self.error = None
        self.outputs = {}

    async def run(self, operation, **kwargs):
        """Surface provider failures even where the SDK catches them and returns a fallback."""
        task = asyncio.create_task(asyncio.to_thread(operation, **kwargs))
        try:
            value = await asyncio.shield(task)
        except asyncio.CancelledError:
            self.stopped = True
            if self.active is not None:
                self.active.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
        except RuntimeError as exc:
            if self.error is not None and exc.__cause__ is self.error:
                raise self.error
            raise
        if self.error is not None:
            raise self.error
        return value

    def complete(self, *, system: str, user: str, temperature: float = 0.0) -> str:
        """Run the author's messages on the trajectory event loop, including repair requests."""
        if self.error is not None:
            raise self.error
        try:
            call = self._generate(system, user)
            return asyncio.run_coroutine_threadsafe(call, self.loop).result()
        except Exception as exc:
            self.error = exc
            raise

    async def _generate(self, system, user):
        if self.stopped:
            raise asyncio.CancelledError
        self.active = asyncio.current_task()
        role = _MAINTENANCE.get(system.partition("\n")[0], self.role)
        if system.startswith("You are a JSON output fixer."):
            role += "_repair"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            return await self.model.parsed(f"autoskill_{role}", messages, lambda text: self._parse(role, text))
        finally:
            self.active = None

    def _parse(self, role, text):
        if role == "rewrite":
            return text
        data = loads(text)
        array = isinstance(data, list) and role.startswith(("select", "extract"))
        if array:
            items = json_from_llm_text(text)
            if not isinstance(items, list):
                raise ValueError(f"Invalid AutoSkill {role} array")
            if role.startswith("select") and not all(isinstance(item, str) and item.strip() for item in items):
                raise ValueError("AutoSkill requires an array of skill IDs")
            key = "selected_skill_ids" if role.startswith("select") else "skills"
            data = {key: items}
        if not isinstance(data, dict):
            raise ValueError(f"Invalid AutoSkill {role} response")
        if role.startswith("extract") or role == "usage":
            if not isinstance(data.get("skills"), list):
                raise ValueError("AutoSkill requires a skills array")
            if role.startswith("extract") and data["skills"]:
                try:
                    candidate = _candidate_from_obj(data["skills"][0], source=None)
                except TypeError as exc:
                    raise ValueError(f"Invalid AutoSkill candidate: {exc}") from exc
                if candidate is None:
                    raise ValueError("AutoSkill returned no usable candidate")
        elif role.startswith("select"):
            if not isinstance(data.get("selected_skill_ids"), list):
                raise ValueError("AutoSkill requires selected_skill_ids")
        elif role == "maintain" and not _normalize_action(data.get("action")):
            raise ValueError("Invalid AutoSkill maintenance action")
        elif role == "identity" and not isinstance(data.get("same_capability"), bool):
            raise ValueError("Invalid AutoSkill identity decision")
        elif role == "merge" and not (data.get("prompt") or data.get("instructions")):
            raise ValueError("Missing merged AutoSkill instructions")
        self.outputs[role] = data
        return text if array else json.dumps(data, ensure_ascii=False, allow_nan=False)


class Embeddings:
    """Provide normalized 384-dimensional MiniLM vectors without a keyword-only fallback."""

    def __init__(self, path, resources: Resources):
        from sentence_transformers import SentenceTransformer

        self.resources = resources
        self.model = SentenceTransformer(
            str(path), device="cpu", local_files_only=True, trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )
        self.error = None

    def embed(self, texts):
        """Retain errors because the SDK can otherwise silently drop vector scoring."""
        started = perf_counter()
        status = "failed"
        try:
            vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            if vectors.shape != (len(texts), 384) or not ((vectors ** 2).sum(axis=1) > 0.99).all():
                raise ValueError("Invalid MiniLM vectors")
            result = vectors.tolist()
            status = "succeeded"
            return result
        except Exception as exc:
            self.error = exc
            raise
        finally:
            self.resources.record(
                "autoskill_embedding", inputs=len(texts), latency_ms=(perf_counter() - started) * 1000,
                status=status,
            )


@dataclass(frozen=True)
class Bank:
    """One ready version of the SDK's index, usage counters and follow-up merge hint."""

    store: InMemorySkillStore
    last_id: str | None = None

    def checkpoint(self):
        return {
            "last_id": self.last_id, "records": {k: asdict(v) for k, v in self.store._records.items()},
            "bm25": self.store._bm25_docs_by_id, "usage": self.store._usage_stats_by_user,
        }

    def restore(self, data):
        from autoskill.management.stores.inmemory import _Record
        from autoskill.models import Skill, SkillExample, SkillStatus

        for key, record in data["records"].items():
            skill = record["skill"]
            skill["examples"] = [SkillExample(**example) for example in skill["examples"]]
            skill["status"] = SkillStatus(skill["status"])
            self.store._records[key] = _Record(Skill(**skill), record["vector"], record["raw"])
        self.store._bm25_docs_by_id = data["bm25"]
        self.store._usage_stats_by_user = data["usage"]
        return Bank(self.store, data["last_id"])

    def fork(self) -> InMemorySkillStore:
        """Copy the pinned in-memory store's data without copying its lock or encoder."""
        store = InMemorySkillStore(embeddings=self.store._embeddings, bm25_weight=self.store._bm25_weight)
        store._records = deepcopy(self.store._records)
        store._bm25_docs_by_id = self.store._bm25_docs_by_id.copy()
        store._usage_stats_by_user = deepcopy(self.store._usage_stats_by_user)
        return store


class Runtime:
    """Bind the interactive algorithms to one opaque person and a private SDK store."""

    def __init__(self, settings, resources: Resources, embeddings: Embeddings):
        self.resources = resources
        self.settings = settings
        self.embeddings = embeddings
        self.user = resources.person_ref
        self.config = InteractiveConfig(
            user_id=self.user, store_dir=str(resources.workspace), skill_scope="user",
            ingest_window=settings.ingest_window, extract_turn_limit=settings.extract_turn_limit,
            top_k=settings.top_k, min_score=settings.min_score,
        )

    def sdk(self, store, provider):
        """Keep SDK provider resolution local to each operation."""
        return AutoSkill(AutoSkillConfig(
            llm={"provider": "managed", "connector_factory": f"{__name__}:connector",
                 "provider_instance": provider},
            store={"provider": "inmemory", "path": self.config.store_dir},
            embeddings={"provider": "sentence-transformers", "model": self.settings.embedding_model},
            bm25_weight=self.settings.bm25_weight, max_context_chars=self.settings.max_context_chars,
            extra={"raise_on_llm_extract_error": True},
        ), store=store)

    async def rewrite(self, query, messages):
        provider = Provider(self.resources, "rewrite")
        return await provider.run(LLMQueryRewriter(provider).rewrite, query=query, messages=messages)

    async def retrieve(self, bank, query):
        provider = Provider(self.resources, "search")
        result = await provider.run(
            retrieve_hits_by_scope, sdk=self.sdk(bank.store, provider), query=query, user_id=self.user,
            scope="user", top_k=self.config.top_k, min_score=self.config.min_score,
        )
        if self.embeddings.error:
            raise self.embeddings.error
        if result["errors"]:
            raise RuntimeError("AutoSkill retrieval failed")
        hits = result["hits"]
        rows = [_format_hit(hit, rank=i) for i, hit in enumerate(hits, 1)]
        return hits, rows, _top_reference_from_hits(hits, user_id=self.user)

    async def select(self, bank, query, messages, search_query, hits):
        """Keep model selections distinct from the SDK's fallback and final context budget."""
        if not hits:
            return [], [], None, False, ""
        provider = Provider(self.resources, "select")
        selected = await provider.run(
            LLMSkillSelector(provider).select, query=query, messages=messages, skills=[h.skill for h in hits],
        )
        repaired = "select_repair" in provider.outputs
        decision = provider.outputs["select_repair" if repaired else "select"]
        options = dict(query=search_query, max_chars=self.settings.max_context_chars)
        actual = select_skills_for_context(selected, **options)
        system = ""
        if actual:
            context = render_skills_context(actual, **options)
            session = InteractiveSession(sdk=self.sdk(bank.store, provider), config=self.config)
            system, _ = session._build_assistant_inputs(context=context, use_skills=True)
        return actual, [s.id for s in selected], decision["selected_skill_ids"], repaired, system

    async def extract(self, bank, messages, metadata):
        """Run the two ingest steps explicitly so the runner owns the provenance journal."""
        provider = Provider(self.resources, "extract")
        store = bank.fork()
        sdk = self.sdk(store, provider)
        candidates = await provider.run(
            sdk.extract_candidates, user_id=self.user, messages=messages,
            retrieved_reference=metadata["extraction_reference"],
        )
        if not candidates:
            data = provider.outputs.get("extract_repair", provider.outputs.get("extract"))
            if data is None or data["skills"] != []:
                raise InvalidOutput("AutoSkill returned no usable candidate for a nonempty or invalid response")
            return bank, {"decision": "empty"}
        updated = await provider.run(
            sdk.maintainer.apply, candidates=candidates, user_id=self.user,
            metadata={**metadata, "previous_skill_id": bank.last_id},
        )
        if self.embeddings.error:
            raise self.embeddings.error
        details = {"candidate": candidates[0].name, "maintenance": provider.outputs.get("maintain")}
        if not updated:
            return bank, {**details, "decision": "discard"}
        skill, = updated
        previous = bank.store.get(skill.id)
        return Bank(store, skill.id), {
            **details, "decision": "merge" if previous else "add", "id": skill.id,
            "previous_version": previous.version if previous else None, "version": skill.version,
            "name": skill.name, "description": skill.description, "instructions": skill.instructions,
        }

    async def audit(self, bank, query, answer, hits, selected):
        """Apply the author's usage judgments and automatic pruning to a private copy."""
        provider = Provider(self.resources, "usage")
        judgments = await provider.run(
            LLMSkillUsageJudge(provider).judge, query=query, assistant_reply=answer, hits=hits,
            selected_for_context_ids=selected,
        )
        key = build_query_key(query)
        for row in judgments:
            row["query_key"] = key
        store = bank.fork()
        result = store.record_skill_usage_judgments(
            user_id=self.user, judgments=judgments, prune_min_retrieved=self.config.usage_prune_min_retrieved,
            prune_max_used=self.config.usage_prune_max_used,
        )
        return Bank(store, bank.last_id), {**result, "judgments": judgments}
