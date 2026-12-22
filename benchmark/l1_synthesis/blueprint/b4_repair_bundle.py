from hashlib import sha256
import json
from pathlib import Path

from benchmark.data import read_json, require
from eval.dataset import load_selected_dataset

from .api_metrics import snapshot_metrics_offsets, summarize_api_metrics
from .b4_audit import b4_audit_prompt_digest
from .b4_editor import validate_session_record
from .b4_grading import build_eval_rubric_items
from .b4_sessions import (
    approved_session_round,
    matches_frozen_session_checkpoint,
    prepare_session_specs,
    session_dataset_rows,
    validate_session_prompt,
    validate_session_rubric,
)
from .b4_verify import review_inputs
from .common import is_text, user_id_for


TURN1_BUNDLE_FORMAT = "noskill-turn1-parallel-v3"
PREVIOUS_TURN1_BUNDLE_FORMAT = "noskill-turn1-parallel-v2"


def _normalize_persisted_blueprint(blueprint: dict) -> dict:
    b1 = blueprint.get("b1")
    if not isinstance(b1, dict) or "workflows" in b1 or "task_domains" not in b1:
        return blueprint
    workflows = [
        dict(
            workflow_id=wf["workflow_id"],
            name=wf["name"],
            deliverable=wf["deliverable"],
            typical_matters=wf["typical_matters"],
            session_refs=list(domain.get("session_refs", ())),
            preferences=list(domain.get("preferences", ())),
        )
        for domain in b1["task_domains"]
        for wf in domain["workflows"]
    ]
    flat_b1 = {k: v for k, v in b1.items() if k != "task_domains"}
    flat_b1["workflows"] = workflows
    return dict(
        blueprint,
        b1=flat_b1,
        b2=[{k: v for k, v in row.items() if k != "domain_id"} for row in blueprint.get("b2", ())],
        learning_sessions=[{k: v for k, v in row.items() if k != "domain_id"}
                           for row in blueprint.get("learning_sessions", ())],
        terminal_sessions=[{k: v for k, v in row.items() if k != "domain_id"}
                           for row in blueprint.get("terminal_sessions", ())],
    )


def specs_with_voices(pid: int | str, blueprint: dict, voices_by_pub_sid: dict[str, list[str]], *, level=1) -> list[dict]:
    raw = {"pid": pid, "profile": blueprint["b1"]["profile"], "utterance_pool": [], "sessions": {}}
    specs = prepare_session_specs(raw, blueprint, level=level)
    for spec in specs:
        pub_sid = spec["public_session_id"]
        require(pub_sid in voices_by_pub_sid, f"missing user_card voices for {pub_sid}")
        spec["voice_samples"] = list(voices_by_pub_sid[pub_sid])
    return specs


def load_persona_source(source_run_dir, pid, dataset_dir: Path | None = None, *, level=1):
    persona_dir = source_run_dir / "personas" / str(pid)
    blueprint = _normalize_persisted_blueprint(read_json(persona_dir / "blueprint.json"))
    require(blueprint.get("pid") == pid, f"blueprint pid mismatch for {pid}")
    uid = user_id_for(pid)
    dataset, = load_selected_dataset(dataset_dir or source_run_dir / "dataset", level=level, user_ids=[uid])
    voices = {sid: card.raw_user_utterances for sid, card in dataset.user_cards.items()}
    specs = specs_with_voices(pid, blueprint, voices, level=level)
    require([spec["public_session_id"] for spec in specs] == [row.session_id for row in dataset.public.all_sessions()],
            f"{uid}: assembled dataset sessions differ from the blueprint")
    return persona_dir, blueprint, dataset, specs


def _require_current_session(persona_dir, spec, inputs, saved, audit_path, *, approval_required):
    sid = spec["session_id"]
    if audit_path is not None:
        audit = read_json(audit_path)
        if audit_path.parent.parent == persona_dir / "semantic_audit" and audit.get("status") == "reviewed":
            audit = dict(audit, status="passed")
        context = audit.get("source", {}).get("context", {})
        digests = [row["audit_prompt_digest"] for row in (audit, context) if "audit_prompt_digest" in row]
        require((digests or not approval_required)
                and all(d == b4_audit_prompt_digest(level=spec.get("level", 1)) for d in digests),
                f"{sid}: B4 audit prompt digest is stale. "
                "Review the session through the blueprint command and verify the assembled dataset.")
        if audit.get("category") == "b4_static":
            final = audit["rounds"][-1] if audit["rounds"] else {}
            approved = (audit["subject_id"] == sid and audit["pending"] is None
                        and ("status" not in audit or audit["status"] == "passed")
                        and final.get("verdict") == {"decision": "pass", "findings": []}
                        and final.get("candidate") == {k: saved[k] for k in ("session_id", "prompt", "rubric")}
                        and context.get("spec") == inputs["spec"]
                        and ("inputs" not in audit or audit["inputs"] == inputs))
        else:
            approved = audit.get("inputs") == inputs and approved_session_round(audit, saved) is not None
        require(approved,
                f"{sid}: B4 audit is stale, incomplete, or does not match the current blueprint and session. "
                "Review the session through the blueprint command and verify the assembled dataset.")
        return
    require(not (persona_dir / "sessions" / f"{sid}_audit_attempt.json").exists(), f"{sid}: B4 audit is incomplete")
    if approval_required:
        workflow_receipt = f"b3_{spec['workflow_id']}_audit.json"
        require(not (persona_dir / workflow_receipt).exists() and matches_frozen_session_checkpoint(spec, saved),
                f"{sid}: missing current B4 audit or a matching frozen checkpoint. "
                "Review the session through the blueprint command and verify the assembled dataset.")


def load_session_evidence(persona_dir, dataset, specs, selected, *, bind_source, require_published=True):
    published = {row.session_id: row for row in dataset.public.all_sessions()}
    records, source_inputs = {}, {}
    for spec in selected:
        sid, pub_sid = spec["session_id"], spec["public_session_id"]
        saved = read_json(persona_dir / "sessions" / f"{sid}.json")
        require(saved.get("session_id") == sid, f"{sid}: mismatched session_id")
        expected_dims = [slot["dimension_id"] for slot in spec["active_slots"]]
        if "teaching_notes" in saved["rubric"]:
            record = validate_session_record(spec, {k: saved[k] for k in ("session_id", "prompt", "rubric")})
        else:
            record = dict(session_id=sid, prompt=validate_session_prompt(saved["prompt"], spec["voice_samples"]),
                          rubric=validate_session_rubric(saved["rubric"], expected_dims))
        public, card, rubric = session_dataset_rows(spec, record)
        audit_filename = f"{sid}_audit.json"
        audit_paths = (persona_dir / "sessions" / audit_filename,
                       persona_dir / "semantic_audit" / "sessions" / audit_filename)
        audit_path = next((path for path in audit_paths if path.is_file()), None)
        check_publication = require_published or audit_path is None
        if check_publication:
            require(public == published.get(pub_sid) and card == dataset.user_cards.get(pub_sid),
                    f"{pub_sid}: B4 session prompt or user card differs from assembled dataset")
            session_items = build_eval_rubric_items(spec, saved["rubric"])
            require([(item["item_id"], item["requirement"]) for item in session_items]
                    == [(item.item_id, item.requirement) for item in dataset.rubrics[pub_sid].rubric_items],
                    f"{pub_sid}: B4 session rubric differs from assembled dataset rubric")
        inputs = review_inputs(spec, specs)
        _require_current_session(persona_dir, spec, inputs, saved, audit_path, approval_required=bind_source)
        if bind_source:
            require(not check_publication or rubric == dataset.rubrics[pub_sid],
                    f"{pub_sid}: B4 session grading inputs differ from assembled dataset rubric")
            source_inputs[sid] = dict(inputs=inputs, record=record, active_facts=rubric.active_facts)
        records[sid] = record
    binding = None
    if bind_source:
        source = json.dumps(source_inputs, ensure_ascii=False, sort_keys=True)
        binding = sha256(source.encode("utf-8")).hexdigest()
    return records, binding


def slot_version(sid: str, phase: str, dim_id: str, ledger: dict) -> str:
    replaced_in = ledger[dim_id]["replaced_in"]
    if phase == "learning" and replaced_in is not None and int(sid[1:]) < int(replaced_in[1:]):
        return "earlier"
    return "final"


def load_source_bundle(source_run_dir: Path, noskill_dir: Path, pid: int):
    uid = f"p{pid}"
    run_path = noskill_dir / "run.json"
    meta = read_json(run_path)
    require(isinstance(meta, dict), "NoSkill run.json must contain a manifest object")
    require(meta.get("system_name") == "noskill",
            f"expected zero-history system_name 'noskill', got {meta.get('system_name')!r}")
    bind_source = meta.get("format_version") == TURN1_BUNDLE_FORMAT
    versioned = bind_source or meta.get("format_version") == PREVIOUS_TURN1_BUNDLE_FORMAT
    run_id = meta.get("run_id")
    if versioned:
        require(is_text(run_id), "NoSkill run is missing its run_id")
    if versioned or "run_status" in meta:
        complete = ("completed",) if versioned else ("completed", "completed_with_errors")
        require(meta.get("run_status") in complete, f"NoSkill run is not complete: {meta.get('run_status')!r}")

    persona_dir, blueprint, dataset, specs = load_persona_source(source_run_dir, pid)
    dataset_dir = source_run_dir / "dataset"
    rubric_path = Path("private") / "rubrics" / f"{uid}.json"
    recorded_facts = None
    if recorded_dir := meta.get("dataset_dir"):
        recorded_dir = Path(recorded_dir)
        if recorded_dir.exists():
            for path in (Path("public") / f"{uid}.json", Path("private") / "user_cards" / f"{uid}.json"):
                require((recorded_dir / path).read_bytes() == (dataset_dir / path).read_bytes(),
                        f"{uid}: NoSkill dataset differs from source dataset: {path}")
            if (recorded_dir / rubric_path).read_bytes() != (dataset_dir / rubric_path).read_bytes():
                recorded_rubrics = read_json(recorded_dir / rubric_path)["rubrics"]
                recorded_facts = {row["session_id"]: row["active_facts"] for row in recorded_rubrics}
                for row in recorded_rubrics:
                    del row["active_facts"]
                source_rubrics = read_json(dataset_dir / rubric_path)["rubrics"]
                for row in source_rubrics:
                    del row["active_facts"]
                require(not bind_source and recorded_rubrics == source_rubrics,
                        f"{uid}: NoSkill dataset differs from source dataset: {rubric_path}")

    expected_ids = {spec["public_session_id"] for spec in specs}
    if versioned or "session_ids" in meta:
        selection = meta.get("session_ids")
        require(isinstance(selection, list) and all(map(is_text, selection))
                and len(selection) == len(expected_ids) and set(selection) == expected_ids,
                f"{uid}: NoSkill selection does not cover the full persona")
    if bind_source:
        require(meta.get("full_persona") is True, f"{uid}: NoSkill repair requires a run without --sessions")
    if versioned:
        require(meta.get("user_ids") == [uid] and all(
            meta.get(f"completed_{phase}_sessions") == sum(spec["phase"] == phase for spec in specs)
            for phase in ("learning", "terminal")
        ), f"{uid}: NoSkill completion counts do not match the persona")
    if "plan" in meta:
        require(isinstance(meta["plan"], dict), "NoSkill manifest plan must contain a persona mapping")
        plan = meta["plan"].get(uid)
        require(isinstance(plan, dict) and all(
            plan.get(f"{phase}_session_ids") == [spec["public_session_id"] for spec in specs if spec["phase"] == phase]
            for phase in ("learning", "terminal")
        ), f"{uid}: NoSkill plan does not cover the full persona")

    filenames = [f"{idx:04d}_{spec['public_session_id']}.json" for idx, spec in enumerate(specs)]
    score_rows_by_sid = {}
    scores_dir = noskill_dir / "report" / "scores"
    score_paths = [scores_dir / name for name in filenames] if versioned else sorted(scores_dir.glob("*.json"))
    for score_path in score_paths:
        require(score_path.is_file(), f"missing NoSkill report score: {score_path.name}")
        score_row = read_json(score_path)
        if versioned:
            require(score_row.get("run_id") == run_id, f"{score_path.name}: score belongs to a different NoSkill run")
            require(score_row.get("user_id") == uid and score_row.get("session_id") == score_path.stem.split("_", 1)[1]
                    and isinstance(score_row.get("rubric_items"), list), f"{score_path.name}: invalid NoSkill score")
        items = score_row.get("rubric_items")
        if score_row.get("user_id") == uid and isinstance(items, list) and all(
            isinstance(item, dict) and is_text(item.get("item_id")) and is_text(item.get("requirement")) for item in items
        ):
            pub_sid = score_row["session_id"]
            require(pub_sid in expected_ids, f"{pub_sid}: unexpected NoSkill report score")
            require(pub_sid not in score_rows_by_sid, f"{pub_sid}: duplicate NoSkill report score")
            score_rows_by_sid[pub_sid] = score_row

    session_records, binding = load_session_evidence(persona_dir, dataset, specs, specs, bind_source=bind_source)
    if bind_source:
        require(meta.get("source_binding") == binding, f"{uid}: NoSkill source binding differs from the current source")

    traj_dir = noskill_dir / "trajectories" / uid / "sessions"
    turn1_by_pub_sid: dict[str, dict] = {}
    traj_paths = [traj_dir / name for name in filenames] if versioned else sorted(traj_dir.glob("*.json"))
    for path in traj_paths:
        require(path.is_file(), f"missing NoSkill trajectory: {path.name}")
        traj = read_json(path)
        pub_sid = traj["session_id"]
        if versioned:
            require(traj.get("run_id") == run_id, f"{pub_sid}: trajectory belongs to a different NoSkill run")
            require(traj.get("user_id") == uid and pub_sid == path.stem.split("_", 1)[1],
                    f"{pub_sid}: trajectory does not match NoSkill selection")
        require(pub_sid in expected_ids, f"{pub_sid}: unexpected NoSkill trajectory")
        require(pub_sid not in turn1_by_pub_sid, f"duplicate trajectory for {pub_sid}")
        messages = traj.get("messages") or []
        replies = traj.get("assistant_replies") or []
        require(bool(messages) and bool(replies), f"{pub_sid}: incomplete turn-1 trajectory")
        reply_meta = replies[0].get("metadata") or {}
        require("prior_session_count" not in reply_meta,
                f"{pub_sid}: trajectory includes prior-session history rather than zero-history NoSkill")
        sim_turns = traj.get("simulator_turns") or []
        first_check = (sim_turns[0].get("rubric_check") or {}) if sim_turns else {}
        checks_list = first_check.get("item_checks", [])
        require(is_text(messages[0].get("content")) and is_text(replies[0].get("content")),
                f"{pub_sid}: missing first prompt or reply text")
        turn1_by_pub_sid[pub_sid] = dict(
            initial_prompt=messages[0]["content"],
            reply=replies[0]["content"],
            checks=checks_list,
            phase=traj.get("phase"),
            session_kind=traj.get("session_kind"),
        )

    anomalies_by_sid: dict[str, dict] = {}
    for spec in specs:
        sid, pub_sid = spec["session_id"], spec["public_session_id"]
        require(pub_sid in turn1_by_pub_sid, f"missing NoSkill trajectory for {pub_sid}")
        rec = session_records[sid]
        t1 = turn1_by_pub_sid[pub_sid]
        require(
            t1["initial_prompt"].strip() == rec["prompt"]["initial_prompt"].strip(),
            f"{pub_sid}: trajectory initial_prompt differs from B4 session prompt",
        )
        session_items = build_eval_rubric_items(spec, rec["rubric"])
        checks = t1["checks"]
        score_row = score_rows_by_sid.get(pub_sid, {})
        if score_row:
            pairs = [(item["item_id"], item["requirement"]) for item in session_items]
            require(pairs == [(item["item_id"], item["requirement"]) for item in score_row["rubric_items"]],
                    f"{pub_sid}: NoSkill report score rubric differs from B4 session rubric")
        grading_items = session_items
        if not versioned:
            _, _, grading_rubric = session_dataset_rows(spec, rec)
            grading_items = [item.model_dump(mode="json") for item in grading_rubric.rubric_items]
        trusted = (
            isinstance(checks, list) and all(isinstance(check, dict) and check.get("status") in ("pass", "fail")
                                             and is_text(check.get("reason")) for check in checks)
            and [check.get("item_id") for check in checks] == [item["item_id"] for item in session_items]
            and score_row.get("rubric_items") == grading_items
            and score_row.get("active_facts") == spec["active_facts"]
            and (recorded_facts is None or recorded_facts.get(pub_sid) == spec["active_facts"])
            and all(score_row.get(key) == t1[key] == spec[key] for key in ("phase", "session_kind"))
            and (versioned or (score_row.get("turn1_score_status") == "scored" and score_row.get("turn1_grades") == checks))
        )
        if bind_source:
            require(trusted, f"{pub_sid}: NoSkill grades or grading inputs differ from B4 session")
        t1["checks"] = {check["item_id"]: check for check in checks} if trusted else None
        if trusted:
            anomalies_by_sid[sid] = session_anomalies(blueprint, spec, rec, t1["checks"])

    require(read_json(run_path) == meta, "NoSkill run changed while reading its evidence")
    voices_by_pub_sid = {sid: card.raw_user_utterances for sid, card in dataset.user_cards.items()}
    return blueprint, voices_by_pub_sid, specs, session_records, turn1_by_pub_sid, anomalies_by_sid


def session_anomalies(blueprint, spec, record, checks):
    sid, rubric = spec["session_id"], record["rubric"]
    failed_tasks, working_tasks = [], []
    for idx, item in enumerate(rubric["task_items"], 1):
        iid = f"T{idx}"
        check = checks[iid]
        entry = dict(item_id=iid, requirement=item["requirement"], check_reason=check["reason"])
        (working_tasks if check["status"] == "pass" else failed_tasks).append(entry)

    hit_pers, working_pers = [], []
    for slot, p_item in zip(spec["active_slots"], rubric["personalization_items"]):
        dim = slot["dimension_id"]
        iid = f"P_{dim}"
        check = checks[iid]
        entry = dict(
            item_id=iid, dimension_id=dim, version=slot_version(sid, spec["phase"], dim, blueprint["dimension_ledger"]),
            state=slot["state"], scope=slot["scope"], prefer=slot["prefer"], requirement=p_item["requirement"],
            check_reason=check["reason"],
        )
        (hit_pers if check["status"] == "pass" else working_pers).append(entry)
    return dict(failed_tasks=failed_tasks, hit_personalizations=hit_pers, working_tasks=working_tasks,
                working_personalizations=working_pers)


def inspect_persona_anomalies(source_run_dir: Path, noskill_dir: Path, pid: int) -> dict:
    _, _, specs, _, _, anomalies_by_sid = load_source_bundle(source_run_dir, noskill_dir, pid)
    clean_ids, anomalous, regrade_ids = [], [], []
    total_failed_tasks = total_hit_pers = 0
    for spec in specs:
        sid = spec["session_id"]
        if sid not in anomalies_by_sid:
            regrade_ids.append(sid)
            continue
        anom = anomalies_by_sid[sid]
        ft, hp = anom["failed_tasks"], anom["hit_personalizations"]
        if not ft and not hp:
            clean_ids.append(sid)
            continue
        total_failed_tasks += len(ft)
        total_hit_pers += len(hp)
        anomalous.append(dict(
            session_id=sid,
            public_session_id=spec["public_session_id"],
            failed_task_ids=[row["item_id"] for row in ft],
            hit_personalization_items=[row["item_id"] for row in hp],
        ))
    return dict(
        pid=pid,
        clean_session_ids=clean_ids,
        sessions_requiring_regrade=regrade_ids,
        anomalous_sessions=anomalous,
        total_failed_task_items=total_failed_tasks,
        total_hit_personalization_items=total_hit_pers,
    )
