"""User evidence, linked edits and historical snapshots under the five-field Decision contract."""

import pytest

from dreamskill import DecisionRecord, LibrarySnapshot, LibraryState, SkillVersion, build_learning_batch
from dreamskill.contracts.types import WithdrawalRecord
from dreamskill.drafting import DraftInput, build_draft_payload
from dreamskill.verification.settlement import execution_units
from dreamskill.verification.withdrawal import apply_withdrawals


def library_of(*names):
    skills = [
        SkillVersion(skill_id=f"topic{i}", version="v1", name=name, description="Use when drafting.",
                     content="## Format\n- Keep the source citations.")
        for i, name in enumerate(names)
    ]
    return LibraryState(
        snapshot=LibrarySnapshot(library_id="work", snapshot_id="s1", source_run_id=None,
                                 parent_snapshot_id=None, skills={s.skill_id: s.version for s in skills}),
        skills=skills,
    )


def editing(library, index, *refs):
    target = library.skills[index]
    return DecisionRecord(
        operation="edit", name=target.name, requirements=["Use inline sources."],
        evidence_refs=list(refs), reason=f"Updated {target.name}.",
        decision_id=f"d{index}", target_skill_id=target.skill_id, target_skill_version="v1",
    )


def affected(name, *sources, retire=False):
    return dict(name=name, source_names=list(sources), requirement="Drop footnotes.", retire=retire)


def test_shared_residual_merges_connected_topics_without_touching_independent_edits():
    library = library_of("A", "B", "C", "D", "E", "F")
    decisions = [editing(library, i, f"m{i}") for i in range(4)]
    findings = [
        affected("A", "A"), affected("B", "B"), affected("C", "C"),
        affected("E", "A", "B"), affected("F", "B", "C", retire=True),
    ]
    audit = apply_withdrawals(WithdrawalRecord(status="withdrawals_found", withdrawals=findings), decisions, library)
    linked, independent = execution_units(audit)
    assert [d.name for d in linked] == ["A", "B", "C", "E", "F"]
    assert independent == [decisions[3]]
    assert audit.record.cleanup_decision_ids == ["cleanup-0", "cleanup-1"]
    assert audit.retire == {"cleanup-1"}
    assert linked[-2].evidence_refs == ["m0", "m1"]
    assert linked[-1].evidence_refs == ["m1", "m2"]
    assert decisions[0].requirements == ["Use inline sources."]


def test_cleanup_on_existing_target_preserves_new_rule_and_its_own_evidence():
    library = library_of("A", "B")
    changes = [editing(library, 0, "m0"), editing(library, 1, "f1")]
    audit = apply_withdrawals(WithdrawalRecord(
        status="withdrawals_found", withdrawals=[affected("A", "A"), affected("B", "A")],
    ), changes, library)
    assert len(audit.decisions) == 2 and not audit.record.cleanup_decision_ids
    assert audit.decisions[1].requirements == ["Use inline sources.", "Drop footnotes."]
    assert audit.decisions[1].evidence_refs == ["m0", "f1"]
    batch = build_learning_batch([
        {"messages": [{"role": "user", "content": "Remove footnotes.", "message_id": "m0"}]},
        {"messages": [{"role": "user", "content": "Revise report.", "message_id": "m1"}],
         "feedback": [{"feedback_id": "f1", "content": "Put sources inline."}]},
        {"messages": [{"role": "user", "content": "Unrelated.", "message_id": "m2"}]},
    ])
    payload = build_draft_payload(DraftInput(
        decision=audit.decisions[1], training_batch=batch, target_skill_id="topic1", prior_skill=library.skills[1],
    ))
    assert len(payload["sessions"]) == 2 and "Unrelated." not in str(payload)
    assert payload["feedback"][0]["content"] == "Put sources inline."


def test_edit_that_also_receives_another_withdrawal_includes_both_changes():
    library = library_of("Reports", "Signatures")
    signature = editing(library, 1, "m1").model_copy(update={"requirements": ["Remove phone numbers."]})
    changes = [editing(library, 0, "m0"), signature]
    combined = "Remove footnotes and phone numbers from reports."
    audit = apply_withdrawals(WithdrawalRecord(status="withdrawals_found", withdrawals=[
        affected("Reports", "Reports", "Signatures") | {"requirement": combined},
        affected("Signatures", "Signatures") | {"requirement": "Remove phone numbers."},
    ]), changes, library)
    assert audit.decisions[0].requirements == ["Use inline sources.", combined]
    assert audit.decisions[0].evidence_refs == ["m0", "m1"]
    assert audit.sources["d0"] == ["d0", "d1"]


@pytest.mark.parametrize("operation", ["refine", "delete"])
def test_retirement_is_never_a_model_decision(operation):
    with pytest.raises(ValueError):
        DecisionRecord(decision_id="d0", operation=operation, name="writing", requirements=[],
                       reason="Forget", evidence_refs=["m0"])
