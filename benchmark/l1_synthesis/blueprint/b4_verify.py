def review_inputs(spec, specs):
    local_ids = {row["public_session_id"]: f"learning/{row['workflow_step']}" for row in specs
                 if row["phase"] == "learning" and row["workflow_id"] == spec["workflow_id"]}

    def local_sources(row):
        return dict(row, source_session_ids=[local_ids[sid] for sid in row["source_session_ids"]])

    omitted = {"active_facts", "identity_facts", "session_id", "public_session_id", "voice_samples",
               "frozen_role_style_md", "frozen_applications"}
    local_spec = dict({key: value for key, value in spec.items() if key not in omitted},
                      active_slots=[local_sources(slot) for slot in spec["active_slots"]])
    return dict(spec=local_spec)
