from contextlib import contextmanager
from hashlib import sha256
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from eval.dataset import (
    PrivateRubricFile,
    PrivateUserCard,
    PrivateUserCardsFile,
    PublicSession,
    PublicTrajectory,
    RubricItem,
    SessionRubric,
    load_selected_dataset,
)

from benchmark.data import read_json, require, write_json

from .common import user_id_for
from .pipeline import client_for_checkpoints


def session_dataset_rows(spec, record):
    from .b4_sessions import with_teaching_notes

    if "teaching_notes" in record["rubric"]:
        spec = with_teaching_notes(spec, record)
    pub_sid = spec["public_session_id"]
    prompt, rubric = record["prompt"], record["rubric"]
    public = PublicSession(session_id=pub_sid, phase=spec["phase"], initial_prompt=prompt["initial_prompt"])
    card = PrivateUserCard(
        session_id=pub_sid, task_goal=prompt["task_goal"], raw_user_utterances=spec["voice_samples"],
        on_demand_facts=prompt["on_demand_facts"],
    )
    items = [
        RubricItem(
            item_id=f"T{idx}", category="task", requirement=item["requirement"], source_session_ids=[], applies_when=None,
        )
        for idx, item in enumerate(rubric["task_items"], 1)
    ]
    for slot, p_item in zip(spec["active_slots"], rubric["personalization_items"], strict=True):
        items.append(RubricItem(
            item_id=f"P_{slot['dimension_id']}", category="personalization", mode="apply",
            requirement=p_item["requirement"], source_session_ids=slot["source_session_ids"],
            applies_when=None, teaching_note=slot["teaching_note"],
        ))
    return public, card, SessionRubric(
        session_id=pub_sid, session_kind=spec["session_kind"], rubric_items=items, active_facts=spec["active_facts"],
    )


def _backup_files(root, backup, paths):
    for path in paths:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            previous = backup / path
            previous.parent.mkdir(parents=True, exist_ok=True)
            previous.hardlink_to(target)


def _restore_files(root, backup, paths):
    for path in paths:
        target, previous = root / path, backup / path
        if not previous.exists():
            target.unlink(missing_ok=True)
        elif not target.exists() or not target.samefile(previous):
            restore = previous.parent / ".backup" / path.name
            restore.parent.mkdir(exist_ok=True)
            restore.unlink(missing_ok=True)
            restore.hardlink_to(previous)
            os.replace(restore, target)


def _install_files(staging, root, paths):
    for path in paths:
        source, target = staging / path, root / path
        if not target.exists() or not source.samefile(target):
            os.replace(source, target)


@contextmanager
def staged_user_dataset(pid: int | str, specs: list[dict], session_results: list[dict], dataset_dir: Path, *, level=1):
    uid = user_id_for(pid)
    by_sid = {row["session_id"]: row for row in session_results}
    require(len(by_sid) == len(session_results) == len(specs)
            and by_sid.keys() == {s["session_id"] for s in specs}, "session records must match the candidate exactly")
    learning_pub, terminal_pub, cards, rubrics = [], [], [], []

    for spec in specs:
        public, card, rubric = session_dataset_rows(spec, by_sid[spec["session_id"]])
        (learning_pub if spec["phase"] == "learning" else terminal_pub).append(public)
        cards.append(card)
        rubrics.append(rubric)

    files = {
        Path("public") / f"{uid}.json": PublicTrajectory(
            user_id=uid, level=level, learning_sessions=learning_pub, terminal_sessions=terminal_pub,
        ),
        Path("private/user_cards") / f"{uid}.json": PrivateUserCardsFile(user_id=uid, level=level, user_cards=cards),
        Path("private/rubrics") / f"{uid}.json": PrivateRubricFile(user_id=uid, level=level, rubrics=rubrics),
    }
    max_active = max(len(s["active_slots"]) for s in specs)
    high_load = [s["public_session_id"] for s in specs if len(s["active_slots"]) >= 5]
    summary = dict(
        user_id=uid,
        learning_sessions=len(learning_pub),
        terminal_sessions=len(terminal_pub),
        total_rubric_items=sum(len(r.rubric_items) for r in rubrics),
        max_active_preferences_per_session=max_active,
        sessions_with_5plus_active_preferences=high_load,
    )
    dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".publish-{uid}-", dir=dataset_dir.parent) as directory:
        staging = Path(directory)
        for path, model in files.items():
            write_json(staging / path, model.model_dump(mode="json"))
        bundles = load_selected_dataset(staging, level=level, user_ids=[uid])
        require(len(bundles) == 1, f"{uid}: expected one validated dataset bundle")
        yield staging, files.keys(), summary, bundles[0]


def assemble_user_dataset(pid: int | str, specs: list[dict], session_results: list[dict], dataset_dir: Path, *, level=1) -> dict:
    with staged_user_dataset(pid, specs, session_results, dataset_dir, level=level) as (staging, paths, summary, _):
        install_staged_dataset(staging, dataset_dir, paths)
        return summary


def install_staged_dataset(staging, dataset_dir, paths):
    backup = staging / ".backup"
    _backup_files(dataset_dir, backup, paths)
    try:
        _install_files(staging, dataset_dir, paths)
    except BaseException:
        _restore_files(dataset_dir, backup, paths)
        raise


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def publication_inputs(persona, client, args, *, level=1):
    model_options = {k: getattr(args, k) for k in (
        "model", "reasoning_effort", "max_tokens", "no_stream", "no_json_mode",
    )}
    model_options["base_url"] = str(client.api.base_url)
    prompts = {p.name: sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*prompts.py")
               if p.name not in {"b4_frozen_prompts.py", "b4_calibration_prompts.py", "b4_repair_prompts.py"}}
    raw = json.dumps(persona, ensure_ascii=False, allow_nan=False).encode()
    inputs = dict(raw_persona_digest=sha256(raw).hexdigest(), options=model_options, prompt_digests=prompts)
    if level == 2:
        inputs["level"] = level
        directory = Path(__file__).parents[2] / "l2_synthesis" / "blueprint"
        prompts.update({f"l2/{p.name}": sha256(p.read_bytes()).hexdigest() for p in directory.glob("*prompts.py")})
    return inputs


def checkpoint_paths(root):
    return {path.relative_to(root) for pattern in (
        "b1_workflows.json", "b1_domains.json", "blueprint.json", "b2_*.json", "b3_*.json", "sessions/*.json",
    ) for path in root.glob(pattern)}


def _digests(root, files):
    return {str(path): sha256((root / path).read_bytes()).hexdigest() for path in sorted(files)}


def checkpoint_digests(root):
    return _digests(root, checkpoint_paths(root))


def candidate_client(client, inputs, *, source=None):
    live = client.output
    candidate = live.parent.parent / "candidates" / live.name / digest(inputs)
    if candidate.exists():
        return client_for_checkpoints(client, candidate)
    receipt = live / "verified_publish.json"
    if receipt.exists():
        saved = read_json(receipt)
        if saved["inputs"] == inputs and saved["checkpoints"] == checkpoint_digests(live):
            source = live
    candidate.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=candidate.parent) as temp:
        if source is not None:
            paths = checkpoint_paths(source)
            if source != live and (source / "verified_publish.json").exists():
                saved = read_json(source / "verified_publish.json")
                require(saved["checkpoints"] == _digests(source, paths), "source differs from its publication receipt")
            for path in paths:
                target = Path(temp) / path
                target.parent.mkdir(parents=True, exist_ok=True)
                if source == live:
                    target.hardlink_to(source / path)
                else:
                    shutil.copyfile(source / path, target)
        Path(temp).rename(candidate)
    return client_for_checkpoints(client, candidate)


def _dataset_files(name, level):
    uid = user_id_for(int(name) if name.isdecimal() else name)
    folders = ["public", "private/user_cards", "private/rubrics"]
    if level == 3:
        folders.append("private/tool_envs")
    return [Path(folder) / f"{uid}.json" for folder in folders]


def _matches_install(receipt, live, dataset):
    files = _dataset_files(live.name, receipt["inputs"].get("level", 1))
    return (receipt["checkpoints"] == checkpoint_digests(live)
            and all((dataset / path).is_file() for path in files)
            and receipt["dataset"] == _digests(dataset, files))


def verified_result(live, dataset, pid, inputs):
    path = live / "verified_publish.json"
    if not path.exists():
        return None
    receipt = read_json(path)
    require(receipt["inputs"].get("level", 1) == inputs.get("level", 1),
            f"{pid}: use a separate run directory for each level")
    if receipt["inputs"] != inputs or not _matches_install(receipt, live, dataset):
        return None
    uid = user_id_for(pid)
    level = inputs.get("level", 1)
    loaded = load_selected_dataset(dataset, level=level, user_ids=[uid], verify_tool_backends=level == 3)
    require(len(loaded) == 1, f"{uid}: invalid dataset")
    return receipt["result"]


def recover_install(live, dataset):
    """Restore an interrupted installation before reading any published or candidate checkpoints."""
    backup = live / ".install_backup"
    if not backup.exists():
        return
    marker = backup / "prepared.json"
    if marker.exists():
        expected = read_json(marker)
        receipt = live / "verified_publish.json"
        committed = (receipt.is_file() and sha256(receipt.read_bytes()).hexdigest() == expected["receipt"]
                     and _matches_install(read_json(receipt), live, dataset))
        if not committed:
            previous = backup / "checkpoints"
            paths = checkpoint_paths(live) | checkpoint_paths(previous)
            _restore_files(live, previous, paths)
            _restore_files(dataset, backup / "dataset", _dataset_files(live.name, expected.get("level", 1)))
            _restore_files(live, previous, [Path("verified_publish.json")])
        marker.unlink()
    shutil.rmtree(backup)


def _install_verified(staging, live, dataset, paths, files):
    receipt = Path("verified_publish.json")
    checkpoints = staging / "checkpoints"
    previous = checkpoint_paths(live)
    backup = staging / ".backup"
    _backup_files(live, backup / "checkpoints", previous | paths | {receipt})
    _backup_files(dataset, backup / "dataset", files)
    write_json(backup / "prepared.json", dict(receipt=sha256((checkpoints / receipt).read_bytes()).hexdigest(),
                                              level=read_json(checkpoints / receipt)["inputs"].get("level", 1)))
    backup.rename(live / ".install_backup")
    try:
        for path in previous - paths:
            (live / path).unlink()
        _install_files(checkpoints, live, sorted(paths))
        _install_files(staging, dataset, files)
        _install_files(checkpoints, live, [receipt])
    except BaseException:
        recover_install(live, dataset)
        raise
    (live / ".install_backup").rename(backup)


def install_approved(candidate, live, dataset, staging, files, inputs, result):
    paths = checkpoint_paths(candidate)
    receipt = dict(inputs=inputs, checkpoints=_digests(candidate, paths), dataset=_digests(staging, files),
                   result=result)
    checkpoints = staging / "checkpoints"
    for path in paths:
        target = checkpoints / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.hardlink_to(candidate / path)
    write_json(checkpoints / "verified_publish.json", receipt)
    _install_verified(staging, live, dataset, paths, files)
    shutil.rmtree(candidate)
    return result


def publish_verified(candidate, live, dataset, raw, blueprint, specs, records, inputs, prober):
    from .audit_changes import check_workflow_approvals
    from .b4_repair_bundle import load_session_evidence
    from .b4_sessions import prepare_session_specs, session_candidate_checkpoint

    pid = raw["pid"]
    level = inputs.get("level", 1)
    original_specs = prepare_session_specs(raw, blueprint, level=level)
    require([spec["session_id"] for spec in specs] == [spec["session_id"] for spec in original_specs],
            "expected all learning and terminal sessions in blueprint order")
    check_workflow_approvals(candidate, raw, blueprint, prober, level=level,
                             reviewed_digest=inputs.get("reviewed_seed_digest"))
    with staged_user_dataset(pid, specs, list(records.values()), dataset, level=level) as (staging, files, summary, bundle):
        for spec in original_specs:
            sid = spec["session_id"]
            saved = read_json(candidate / "sessions" / f"{sid}.json")
            require(saved == session_candidate_checkpoint(spec, records[sid]), f"{sid}: stale session checkpoint")
        current, _ = load_session_evidence(candidate, bundle, original_specs, original_specs, bind_source=True)
        require(records == current, "approved B4 records differ from the candidate dataset")
        result = dict(summary, workflows=len(blueprint["b2"]), dimensions=len(blueprint["dimension_ledger"]),
                      checkpoint_dir=str(live))
        return install_approved(candidate, live, dataset, staging, files, inputs, result)
