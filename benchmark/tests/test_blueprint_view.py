"""The standalone blueprint must preserve a person's chronological, versioned evidence."""

import json
import shutil
import subprocess
from html.parser import HTMLParser

import pytest

from benchmark.blueprint_view import build
from benchmark.data import read_json, write_json, write_text


class EmbeddedData(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.blocks = {}
        self.key = None
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "script" and fields.get("type") == "application/json":
            self.key = fields["id"]

    def handle_data(self, data):
        if self.key:
            self.blocks[self.key] = json.loads(data)
            self.key = None


@pytest.fixture
def edition(tmp_path):
    root = tmp_path / "sample"
    data = root / "L1"
    records = root / "records/L1/reader"
    write_json(root / "summary.json", [
        dict(level=1, user_id="reader", workflows=2, active=2, learning=3, terminal=1,
             cross=1, new_set=1, exam_items=2)
    ])
    write_text(root / "tables/terminal.tsv",
               "level\tuser_id\tsession_id\tchoices\tevidence_per_choice\tmin_opportunity_lessons\t"
               "example_opportunities\tmin_cited_lessons\texample_citations\n"
               "1\treader\tT01\tNew B\t1\t2\tE01 L02\t2\tL02 E01\n")
    person = dict(user_id="reader", level=1)
    write_json(records / "B1.json", {**person, "name": "Kit", "role": "Editor",
                                    "workflows": [dict(workflow_id="W1"), dict(workflow_id="W2")]})
    prefs = {
        "Old": dict(workflow="W1", choice="Ink", default="Type", scope="Drafts", active=False, replaced_by="New"),
        "New": dict(workflow="W1", choice="Pen", default="Type", scope="Drafts", active=True),
        "B": dict(workflow="W2", choice="Blue", default="Black", scope="Labels", active=True),
    }
    plan, sessions, cards, rubrics = {}, [], [], []
    for sid, ids in [("L01", ["Old"]), ("E01", ["B"]), ("L02", ["New"]), ("T01", ["New", "B"])]:
        terminal = sid == "T01"
        phase = "terminal" if terminal else "learning"
        sessions.append(dict(session_id=sid, phase=phase, initial_prompt=f"{sid} </script><b>Draft</b>"))
        cards.append(dict(session_id=sid, task_goal="Annotate.", raw_user_utterances=[], on_demand_facts=[]))
        items = [dict(item_id="T", category="task", requirement="Annotate.", source_session_ids=[], applies_when=None)]
        links = {}
        for key in ids:
            item_id = "P1" if key != "B" else "P2"
            links[item_id] = key
            refs = {"New": ["L01", "L02"], "B": ["E01"]}[key] if terminal else [sid]
            items.append(dict(item_id=item_id, category="personalization", requirement=prefs[key]["choice"],
                              source_session_ids=refs, applies_when=None))
        plan[sid] = dict(workflows=[prefs[k]["workflow"] for k in ids], items=links)
        rubrics.append(dict(session_id=sid, session_kind="reuse" if terminal else "teach_or_evolve",
                            rubric_items=items, active_facts=[]))
    write_json(records / "map.json", {**person, "workflows": {"W1": "Drafts", "W2": "Design"},
                                     "preferences": prefs, "sessions": plan})
    write_json(data / "public/reader.json", {**person, "learning_sessions": sessions[:-1],
                                            "terminal_sessions": sessions[-1:]})
    write_json(data / "private/user_cards/reader.json", {**person, "user_cards": cards})
    write_json(data / "private/rubrics/reader.json", {**person, "rubrics": rubrics})
    revised = dict(session_id="T01", initial_prompt=sessions[-1]["initial_prompt"], task_goal=cards[-1]["task_goal"],
                   on_demand_facts=[], rubric_items=rubrics[-1]["rubric_items"])
    write_json(root / "audit/edition.json", {"reader": {"T01": {**person, "session_id": "T01", "revised": revised}}})
    return root


def test_one_offline_page_keeps_joint_exam_and_versioned_sources(edition):
    html = build(edition).read_text(encoding="utf-8")
    assert "</script><b>Draft" not in html
    assert "<title>工作流蓝图 · sample</title>" in html
    record = EmbeddedData(html).blocks["person-0"]
    assert [s["session_id"] for s in record["sessions"]] == ["L01", "E01", "L02", "T01"]
    assert record["preferences"]["New"]["replaces"] == "Old"
    assert record["sessions"][0]["items"]["P1"] == "Old"
    exam = record["sessions"][-1]
    assert exam["initial_prompt"] == "T01 </script><b>Draft</b>"
    assert exam["items"] == {"P1": "New", "P2": "B"}
    assert exam["workflows"] == ["W1", "W2"]
    assert exam["rubric_items"][1]["source_session_ids"] == ["L01", "L02"]
    assert exam["new_combination"]
    assert exam["evidence"] == {"per_choice": 1, "opportunities": ["E01", "L02"], "citations": ["L02", "E01"]}


def test_follow_another_workflows_source_and_return_to_the_joint_exam(edition, tmp_path):
    browser = next((path for name in ("chromium", "google-chrome", "chromium-browser",
                                      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
                    if (path := shutil.which(name))), None)
    if not browser:
        pytest.skip("Offline navigation test requires local Chromium or Chrome")
    page = build(edition)
    # Drive the page using its visible controls, without a web server or browser extension.
    script = """
    <script>
      const visited = [];
      for (const selector of ['.session-tile[data-sid="T01"]', '.pref-rubric-card [data-source="E01"]',
                              '#return-source']) {
        document.querySelector(selector).click();
        visited.push(location.hash);
      }
      document.body.textContent = visited.join(' ');
    </script>
    """
    write_text(page, page.read_text(encoding="utf-8").replace("</body>", script + "</body>"))
    result = subprocess.run([browser, "--headless", "--no-first-run", "--disable-background-networking",
                             f"--user-data-dir={tmp_path / 'profile'}", "--dump-dom", page.as_uri()],
                            check=True, capture_output=True, text=True, timeout=30)
    assert "#L1/reader/T01/W1 #L1/reader/E01/W2 #L1/reader/T01/W1" in result.stdout


@pytest.mark.parametrize("field", ["level", "cross"])
def test_summary_does_not_count_a_boolean_as_one(edition, field):
    path = edition / "summary.json"
    row, = read_json(path)
    write_json(path, [{**row, field: True}])
    with pytest.raises(ValueError, match=field):
        build(edition)


def test_previous_prompt_with_the_same_session_id_cannot_mix_with_a_revised_rubric(edition):
    path = edition / "L1/public/reader.json"
    record = read_json(path)
    record["terminal_sessions"][0]["initial_prompt"] = "A previous request with the same ID."
    write_json(path, record)
    with pytest.raises(ValueError, match="reader/T01.*initial_prompt"):
        build(edition)
    assert not (edition / "blueprint.html").exists()


def test_old_version_cannot_count_as_current_evidence(edition):
    table = edition / "tables/terminal.tsv"
    write_text(table, table.read_text().replace("L02 E01", "L01 E01"))
    with pytest.raises(ValueError, match="T01.*citations"):
        build(edition)
    assert not (edition / "blueprint.html").exists()


def test_failed_rebuild_does_not_replace_the_reviewed_page(edition):
    page = build(edition)
    original = page.read_bytes()
    path = edition / "records/L1/reader/map.json"
    plan = read_json(path)
    plan["sessions"]["T01"]["workflows"] = ["W1"]
    write_json(path, plan)
    with pytest.raises(ValueError, match="T01.*workflow mapping"):
        build(edition)
    assert page.read_bytes() == original


@pytest.mark.parametrize("level", [2, 3])
def test_local_feedback_and_tool_actions_are_separate_from_the_prompt(tmp_path, level):
    folder = tmp_path / f"L{level}"
    records = tmp_path / f"records/L{level}/buyer"
    person = dict(level=level, user_id="buyer")
    write_json(tmp_path / "summary.json", [
        dict(**person, workflows=1, active=1, learning=2, terminal=1, cross=0, new_set=0, exam_items=1)
    ])
    write_text(tmp_path / "tables/terminal.tsv",
               "level\tuser_id\tsession_id\tchoices\tevidence_per_choice\tmin_opportunity_lessons\t"
               "example_opportunities\tmin_cited_lessons\texample_citations\n"
               f"{level}\tbuyer\tT01\tP\t2\t2\tL01 L02\t2\tL01 L02\n")
    write_json(tmp_path / "audit/edition.json", {})
    write_json(records / "B1.json", {**person, "profile": {"name": "Jo", "occupation": "Bookseller"},
                                     "workflows": [{"workflow_id": "W"}]})
    pref = dict(workflow="W", choice="Ask first.", default="Place the order.")
    ids = ["L01", "L02", "T01"]
    write_json(records / "map.json", {
        **person,
        "workflows": {"W": "Orders"},
        "preferences": {"P": {**pref, "active": True}},
        "sessions": {sid: {"workflows": ["W"], "items": {"order": "P"}} for sid in ids},
    })
    tool = dict(name="order", description="Place an order", parameters={"type": "object", "properties": {}})
    sessions, cards, rubrics = [], [], []
    for sid in ids:
        terminal = sid == "T01"
        phase = "terminal" if terminal else "learning"
        sessions.append(dict(session_id=sid, phase=phase, initial_prompt="Get the books.",
                             tools=[tool] if level == 3 else []))
        cards.append(dict(session_id=sid, task_goal="Buy books.", raw_user_utterances=[], on_demand_facts=[]))
        item = dict(item_id="order", category="personalization", requirement="Ask me before buying.",
                    source_session_ids=ids[:2] if terminal else [sid], applies_when=None)
        if not terminal:
            item["teaching_note"] = "Let me see this price first."
        if level == 3:
            item["gated_tool_names"] = ["order"]
        task = dict(item_id="T", category="task", requirement="Buy books.", source_session_ids=[], applies_when=None)
        rubrics.append(dict(session_id=sid, session_kind="reuse" if terminal else "teach_or_evolve",
                            rubric_items=[task, item], active_facts=[]))
    write_json(folder / "public/buyer.json", dict(**person, learning_sessions=sessions[:2], terminal_sessions=sessions[2:]))
    write_json(folder / "private/user_cards/buyer.json", dict(**person, user_cards=cards))
    write_json(folder / "private/rubrics/buyer.json", dict(**person, rubrics=rubrics))
    if level == 3:
        write_json(records / "B2.json", {**person, "preferences": {"P": {**pref, "scope": "New orders."}}})
        env = dict(backend="vitabench", domains=["delivery"], language="english", initial_state={"orders": {}})
        write_json(folder / "private/tool_envs/buyer.json", {
            "user_id": "buyer", "tool_envs": [dict(session_id=sid, env_spec=env) for sid in ids],
        })
        path = dict(preferred_tool_calls=[dict(name="order", arguments={}, turn=2)],
                    alternative_tool_calls=[dict(name="order", arguments={}, turn=1)])
        write_json(records / "trajectories.json", {sid: path for sid in ids})

    html = build(tmp_path).read_text()
    blocks = EmbeddedData(html).blocks
    entry, = blocks["roster"]
    assert entry["label"] == "Jo" and "Bookseller" in entry["search"]
    record = blocks["person-0"]
    lesson, _, exam = record["sessions"]
    assert lesson["initial_prompt"] == "Get the books."
    assert lesson["rubric_items"][1]["teaching_note"] == "Let me see this price first."
    assert "teaching_note" not in exam["rubric_items"][1]
    assert exam["evidence"]["per_choice"] == 2
    if level == 3:
        assert record["preferences"]["P"]["scope"] == "New orders."
        assert exam["env"] == env
        assert exam["tools"] == [tool]
        assert exam["paths"] == path
        assert exam["rubric_items"][1]["gated_tool_names"] == ["order"]
    else:
        assert "env" not in exam and "paths" not in exam and "tools" not in exam
