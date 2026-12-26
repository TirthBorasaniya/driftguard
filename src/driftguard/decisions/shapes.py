"""Types of the review API; the web page takes its own types from them."""

from typing import Any, Literal

from pydantic import BaseModel, Field, SecretStr

Decision = Literal["normal", "attack"]
Verdict = Literal["normal", "attack", "unsure"]
Role = Literal["reviewer", "viewer"]

# ============= Session =============


class SignIn(BaseModel):
    """Name and password of an account."""

    name: str = Field(min_length=1, max_length=64)
    password: SecretStr = Field(min_length=1, max_length=1024)


class SignedIn(BaseModel):
    """Who is signed in, and for how long."""

    name: str
    role: Role = Field(description="a reviewer answers questions, a viewer only reads")
    expires_at: int = Field(description="wall-clock time in epoch ms")


# ============= Groups =============


class Group(BaseModel):
    """Near-identical events that went to review; times are event times in epoch ms."""

    id: str
    reason: str
    segment: str
    model_version: str
    model_decision: Decision
    threshold: float = Field(description="score from which the model raises an alarm")
    review_threshold: float | None = Field(
        description="score from which an event without an alarm goes to review"
    )
    low_score: float
    high_score: float
    first_ms: int
    last_ms: int
    events: int
    waiting: int = Field(description="events without a decision")
    question: int = Field(description="number of the newest question")
    newest_event: str


class GroupList(BaseModel):
    """The groups that wait for an answer, the oldest first."""

    dataset: str
    waiting: int
    groups: list[Group]


class Range(BaseModel):
    """Lowest and highest value of an input in a group, and what is usual for normal traffic."""

    name: str
    low: float
    high: float
    usual_low: float | None
    usual_high: float | None


class Question(BaseModel):
    """When a group asked, and how many events the question covers."""

    number: int
    asked_ms: int
    events: int


class GivenAnswer(BaseModel):
    """An answer that a reviewer gave; the newest one that covers a question counts."""

    number: int
    question: int = Field(description="newest question that it covers")
    verdict: Verdict
    reviewer: str
    answered_at: int = Field(description="wall-clock time in epoch ms")
    seen: int = Field(description="events of the group by then")


class Example(BaseModel):
    """One event of a group, and why it is shown."""

    event_id: str
    event_time: int
    score: float
    why: str
    values: dict[str, float]
    hosts: dict[str, str] = Field(description="salted keys, so that hosts can be told apart")


class Action(BaseModel):
    """Something that the retraining strategy or the segment hold did."""

    at_ms: int
    kind: str
    reason: str
    evidence: dict[str, Any]


class GroupDetail(Group):
    """A group with everything that helps to decide about it."""

    common: list[Range]
    hosts: dict[str, int] = Field(description="different hosts of each kind, counted up to 20")
    asks_again_at: int | None = Field(
        description="growth after which it asks again; None where every event asks for itself"
    )
    questions: list[Question]
    answers: list[GivenAnswer]
    examples: list[Example]
    actions: list[Action] = Field(description="what the system did since the group began")


class Answer(BaseModel):
    """What a reviewer decided about a group."""

    verdict: Verdict
    question: int = Field(ge=1, description="newest question that the reviewer saw")
    reviewer: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="who decided; for scripts, since somebody who has signed in answers by name",
    )
    change: bool = Field(default=False, description="replace the last answer of the group")


class Answered(BaseModel):
    """What an answer did."""

    decided: int = Field(description="events that it decided")


# ============= Decisions =============


class Outcome(BaseModel):
    """
    What is decided about one event, and by whom.

    An event in review has no decision yet. If the reviewer was not sure, the model's decision
    stands and the reviewer is named.
    """

    event_id: str
    event_time: int
    decision: Decision | None
    decided_by: Literal["model", "reviewer", "in review"]
    model_decision: Decision
    score: float
    threshold: float
    model_version: str
    segment: str
    unusual: str | None
    review_reason: str | None
    group: str | None
    reviewer: str | None
    answered_at: int | None
    label: Decision | None


class OutcomeList(BaseModel):
    """Events in the order in which something was last decided about them."""

    dataset: str
    decisions: list[Outcome]
    next: str = Field(description="value of `after` for the next call")


# ============= Status =============


class ModelStatus(BaseModel):
    """The model that serves."""

    version: str
    since_ms: int
    threshold: float
    review_threshold: float | None
    recall: float


class TrialStatus(BaseModel):
    """The model that runs in shadow: a candidate in its trial, or the replaced one on probation."""

    version: str
    kind: Literal["trial", "probation"]
    since_ms: int


class HeldPart(BaseModel):
    """A part of the traffic that goes to review."""

    part: str
    since_ms: int
    reason: str
    confirmed: bool


class ErrorRate(BaseModel):
    """An error rate on labelled events with its 95% bounds and the limit of the strategy."""

    value: float
    low: float
    high: float
    n: int
    limit: float


class Errors(BaseModel):
    """What labels say about the serving model; None for a class without a labelled event."""

    false_alarms: ErrorRate | None
    missed: ErrorRate | None


class DriftEvent(BaseModel):
    """A window in which the drift signals passed their limits."""

    window_id: str
    detected_at: int
    severity: str
    signals: dict[str, float]


class QuestionStatus(BaseModel):
    """Questions that wait, and what the newest day has asked and still has room for."""

    waiting: int
    asked: int | None = Field(description="None while the counters cannot be read")
    room: int | None


class Status(BaseModel):
    """What serves, what is tried and held, how good it is, and how much waits."""

    dataset: str
    strategy: str | None = Field(description="None before the strategy has started")
    newest_event_ms: int | None
    judged_ms: int | None = Field(description="day up to which the strategy has judged the model")
    model: ModelStatus | None
    trial: TrialStatus | None
    held: list[HeldPart]
    errors: Errors
    drift: list[DriftEvent] = Field(description="newest first")
    questions: QuestionStatus


class ActionList(BaseModel):
    """Actions of the strategy and the hold, the oldest first."""

    dataset: str
    actions: list[Action]
