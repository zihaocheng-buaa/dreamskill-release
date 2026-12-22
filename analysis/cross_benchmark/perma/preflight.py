"""Exercise the three checkpoints on artificial data with a loopback provider."""

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pilot_check import local_only
from pilot_core import message, read


def verify(method, jobs, execute):
    sys.addaudithook(local_only)
    os.environ["PILOT_KEY"] = "local"
    calls = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            schema = (
                body.get("response_format", {})
                .get("json_schema", {})
                .get("name", "text")
            )
            msgs = str(body["messages"])
            calls.append((self.path, schema, msgs))
            text = '{"facts":[],"memory":[],"skills":[],"skill_ids":[],"candidates":[]}'
            if self.path.startswith("/score/"):
                text = "VERDICT: True"
            elif self.path.startswith("/sim/"):
                text = "TERMINATE"
            elif method == "mem0" and "DATE_MARK" in msgs and "REPORT_T" not in msgs:
                text = '{"memory":[{"event":"ADD","id":"0","text":"DATE_MARK"}]}'
            elif method == "mem0" and "SOURCE_ONLY" in msgs:
                text = '{"facts":["DATE_MARK"]}'
            elif method == "skillnet_dsh":
                text = "[]"
            elif schema == "DecisionOutput":
                step = dict(
                    operation="create",
                    name="Reporting",
                    requirements=["Start with a date."],
                    reason="Date requested.",
                    evidence_refs=["m0"],
                )
                if "FILLER_TEST" in msgs:
                    step = dict(
                        operation="skip",
                        name=None,
                        requirements=[],
                        reason=None,
                        evidence_refs=[],
                    )
                text = json.dumps(dict(decisions=[step]))
            elif schema == "CandidateDraft":
                text = json.dumps(
                    dict(
                        description="Writing reports.",
                        content="## Opening\n- Start with a date.",
                    )
                )
            elif schema == "SelectionReview":
                text = json.dumps(dict(skill_ids=["reporting"]))
            data = json.dumps(
                dict(
                    id="test",
                    created=1,
                    object="chat.completion",
                    model="deepseek-v4.1-flash-1017",
                    choices=[
                        dict(
                            index=0,
                            message=message("assistant", text),
                            finish_reason="stop",
                        )
                    ],
                    usage=dict(prompt_tokens=10, completion_tokens=3, total_tokens=13),
                )
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    dialogs = [
        [message("user", q), message("assistant", "OK")]
        for q in ["Start reports with the date. SOURCE_ONLY", "FILLER_TEST"]
    ]
    sample = {}
    for i in [1, 2, 3]:
        ex = next(row for row in jobs.values() if row["point"] == i)
        sample[str(i)] = dict(
            person="a",
            scope="single",
            point=i,
            slot=1,
            history=i - 1,
            question=f"REPORT_T{i}",
            fields=dict(
                demographic_profile="PRIVATE",
                preference_str="PRIVATE",
                task_description="PRIVATE",
                task_goal="PRIVATE",
                user_use_topic_dialog="PAST_DIALOG",
            ),
            feedback=ex["feedback"],
            verdict=ex["verdict"],
        )
    with (
        ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server,
        tempfile.TemporaryDirectory() as tmp,
    ):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            root = Path(tmp)
            ok = asyncio.run(
                execute(
                    root,
                    None,
                    f"http://127.0.0.1:{server.server_port}",
                    method,
                    ({"a": dialogs}, sample),
                )
            )
            if not ok:
                for path in root.glob("*/*/result.json"):
                    status = read(path)
                    if status["status"] != "done":
                        print(status)
                raise RuntimeError("synthetic replay failed")
            assert all(
                read(root / "tests" / i / "result.json")["completion"] for i in sample
            )
            for path, schema, msgs in calls:
                if path.startswith("/memory/"):
                    assert "PRIVATE" not in msgs and "PAST_DIALOG" not in msgs
                    if "REPORT_T1" in msgs:
                        assert "SOURCE_ONLY" not in msgs and "FILLER_TEST" not in msgs
                    if "REPORT_T2" in msgs:
                        assert "FILLER_TEST" not in msgs
                if path.startswith("/sim/"):
                    assert ("PAST_DIALOG" in msgs) == ("REPORT_T1" not in msgs)
            if method == "dreamskill":
                assert read(root / "tests/2/result.json")["loaded"] == 1
            if method == "mem0":
                assert any("DATE_MARK" in m and "REPORT_T2" in m for _, _, m in calls)
                assert not any(
                    "DATE_MARK" in m and "REPORT_T1" in m for _, _, m in calls
                )
            if method == "full_history":
                assert any("SOURCE_ONLY" in m and "REPORT_T2" in m for _, _, m in calls)
                assert any("FILLER_TEST" in m and "REPORT_T3" in m for _, _, m in calls)
            assert sum(p.startswith("/score/") for p, _, _ in calls) == 3
            print("Loopback OK", len(calls))
        finally:
            server.shutdown()
