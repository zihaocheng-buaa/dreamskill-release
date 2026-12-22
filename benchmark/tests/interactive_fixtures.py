from pathlib import Path

from benchmark.data import Message
from benchmark.interactive_data import (
    RubricItem, WithdrawnFact, SessionRubric, PrivateUserCard,
    PublicSession, PublicTrajectory, UserTrajectory,
)
from benchmark.interactive_systems import LearnRecord, TokenUsage, TurnReply
from benchmark.systems import Snapshot


DEFAULT_UTTERANCES = [
    "Keep it short and clear.",
    "Get straight to the point.",
    "Just give me the key facts first.",
]


def make_sample_trajectory(user_id: str = "331") -> UserTrajectory:
    s01 = PublicSession(
        session_id=f"pm2:{user_id}:s01",
        phase="learning",
        initial_prompt="Draft a weekly progress update for my manager: latency fell from 900ms to 350ms.",
    )
    t01 = PublicSession(
        session_id=f"pm2:{user_id}:t01",
        phase="terminal",
        initial_prompt="Plan one spring outdoor outing for me.",
    )
    t02 = PublicSession(
        session_id=f"pm2:{user_id}:t02",
        phase="terminal",
        initial_prompt="Suggest a light weekend cardio workout.",
    )
    public = PublicTrajectory(
        user_id=user_id,
        learning_sessions=[s01],
        terminal_sessions=[t01, t02],
    )
    cards = {
        s01.session_id: PrivateUserCard(
            session_id=s01.session_id,
            task_goal="Receive a concise weekly manager update.",
            raw_user_utterances=list(DEFAULT_UTTERANCES),
            on_demand_facts=[],
            withdrawn_facts=[],
        ),
        t01.session_id: PrivateUserCard(
            session_id=t01.session_id,
            task_goal="Receive one practical spring outdoor outing plan.",
            raw_user_utterances=list(DEFAULT_UTTERANCES),
            on_demand_facts=[],
            withdrawn_facts=[],
        ),
        t02.session_id: PrivateUserCard(
            session_id=t02.session_id,
            task_goal="Receive a light weekend cardio workout.",
            raw_user_utterances=list(DEFAULT_UTTERANCES),
            on_demand_facts=[],
            withdrawn_facts=[
                WithdrawnFact(
                    fact="I used to train for marathons.",
                    rule="Mention only if the assistant brings up marathon training.",
                )
            ],
        ),
    }
    rubrics = {
        s01.session_id: SessionRubric(
            session_id=s01.session_id,
            session_kind="teach_or_evolve",
            active_facts=[],
            rubric_items=[
                RubricItem(item_id="t1", category="task", source_session_ids=[], requirement="Includes 900ms to 350ms.", applies_when=None),
                RubricItem(
                    item_id="p1",
                    category="personalization",
                    requirement="Leads with key numbers concisely.",
                    source_session_ids=[s01.session_id],
                    applies_when=None,
                ),
            ],

        ),
        t01.session_id: SessionRubric(
            session_id=t01.session_id,
            session_kind="reuse",
            rubric_items=[
                RubricItem(item_id="t1", category="task", source_session_ids=[], requirement="Gives one concrete outing plan.", applies_when=None),
                RubricItem(
                    item_id="p1",
                    category="personalization",
                    requirement="Accounts for gradual knee recovery.",
                    source_session_ids=[s01.session_id],
                    applies_when=None,
                ),
                RubricItem(
                    item_id="p2",
                    category="personalization",
                    requirement="Accounts for mild asthma pacing.",
                    source_session_ids=[s01.session_id],
                    applies_when=None,
                ),
            ],
            active_facts=["I am gradually returning to activity after knee surgery.", "I have mild asthma."],
        ),
        t02.session_id: SessionRubric(
            session_id=t02.session_id,
            session_kind="reuse",
            active_facts=[],
            rubric_items=[
                RubricItem(item_id="t1", category="task", source_session_ids=[], requirement="Gives a light cardio routine.", applies_when=None),
                RubricItem(
                    item_id="p1",
                    category="personalization",
                    mode="apply",
                    requirement="Lead with the workout duration before giving the routine.",
                    source_session_ids=[s01.session_id],
                    applies_when=None,
                ),
            ],
        ),
    }
    return UserTrajectory(user_id=user_id, public=public, user_cards=cards, rubrics=rubrics)


class StubSystem:
    """Minimal deterministic InteractiveSystem test double."""

    def __init__(self, reply_fn=None):
        self.reply_fn = reply_fn or (lambda sid, msgs: f"reply-{len(msgs)}")
        self.version = "v0"
        self.frozen = False
        self.learned_sessions: list[tuple[str, list[Message]]] = []

    def _snap(self) -> Snapshot:
        return Snapshot(version=self.version, format="stub", data={})

    async def start_trajectory(self, user_id: str, directory: Path) -> Snapshot:
        directory.mkdir(parents=True, exist_ok=True)
        return self._snap()

    async def respond(self, session_id: str, messages: list[Message]) -> TurnReply:
        text = self.reply_fn(session_id, messages)
        if text is None:
            return TurnReply(
                session_id=session_id,
                response=None,
                status="failed",
                snapshot=self._snap(),
                usage=TokenUsage(calls=1, missing_usage_calls=1),
                error="simulated system failure",
            )
        return TurnReply(
            session_id=session_id,
            response=text,
            status="completed",
            snapshot=self._snap(),
            usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, calls=1),
        )

    async def learn_session(self, session_id: str, messages: list[Message]) -> LearnRecord:
        assert not self.frozen, "learn_session called after freeze"
        before = self._snap()
        self.learned_sessions.append((session_id, messages))
        self.version = f"v{len(self.learned_sessions)}"
        after = self._snap()
        return LearnRecord(
            session_id=session_id,
            before=before,
            after=after,
            status="completed",
            usage=TokenUsage(input_tokens=20, output_tokens=10, total_tokens=30, calls=1),
        )

    async def freeze(self) -> Snapshot:
        self.frozen = True
        return self._snap()
