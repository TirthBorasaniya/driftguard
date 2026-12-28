"""How often a rule was right: on past traffic, compared with labels, answers, and the model."""

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from driftguard.common.clock import DAY_MS
from driftguard.decisions.live import LiveLog
from driftguard.decisions.reviews import ReviewQueue
from driftguard.decisions.tables import migrate
from driftguard.features.offline import OfflineStore
from driftguard.recovery.parts import HELD_PART
from driftguard.rules.book import SILENT, Version
from driftguard.rules.conditions import Condition, Rule
from driftguard.rules.record import RuleRecords
from tests.unit.test_decision_writer import SEGMENTS, _label, _prediction

pytestmark = pytest.mark.unit
TABLES = {"flow_features": ["duration", "size"], "flow_behavior": ["rate"]}
SLOW = Rule((Condition("duration", ">", 60), Condition("rate", "<", 5)), 1)
FAST = Rule((Condition("duration", "<", 10),), 0)
FIRST = 17_000 * DAY_MS
COUNTS = ("hits", "right", "wrong", "unknown")


@pytest.fixture
def log():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    migrate(engine)
    return LiveLog(engine, "kyoto", SEGMENTS)


@pytest.fixture
def records(log, tmp_path):
    return RuleRecords(log.engine, "kyoto", OfflineStore(tmp_path), TABLES, ["size"])


def served(log, records, events):
    """
    Put scored events into the log and their inputs into the offline store.

    An event is (number, time in days from the first one, duration, model decision, truth), and what
    else its prediction says. The truth is a label, `None`, or an answer such as `("ana", 1)`.
    """
    rows, predictions, labels, answers = [], [], [], []
    for number, days, duration, decision, truth, *more in events:
        at_ms = FIRST + int(days * DAY_MS)
        rows.append({"event_id": f"e{number}", "at": at_ms, "duration": duration, "size": number})
        o_person = isinstance(truth, tuple)
        asked = {"review": o_person, "review_reason": HELD_PART if o_person else None}
        asked |= more[0] if more else {}
        predictions.append(_prediction(number, at_ms, decision=decision, **asked))
        if o_person:
            answers.append((f"e{number}", truth[1]))
        elif truth is not None:
            labels.append(_label(number, truth))
    log.store(predictions, labels, {})
    for event_id, verdict in answers:
        ReviewQueue(log.engine, "kyoto").answer(event_id, verdict, 1, "ana", 1)
    frame = pd.DataFrame(rows).assign(rate=1.0)
    frame["event_timestamp"] = pd.to_datetime(frame.pop("at"), unit="ms", utc=True)
    for table, names in TABLES.items():
        part = frame[["event_id", "event_timestamp", *names]]
        records.offline.append("kyoto", table, part)
        # an event that was delivered twice is stored twice
        records.offline.append("kyoto", table, part.head(1))


def counts(count):
    return tuple(getattr(count, name) for name in COUNTS)


def test_past_hits_are_compared_with_the_model_and_with_what_is_known(log, records):
    served(
        log,
        records,
        [
            (1, 0.1, 90, 0, 1),  # an attack that only the rule sees
            (2, 0.2, 90, 0, 0),  # a false alarm that the rule would add
            (3, 0.3, 90, 0, None),  # nobody knows yet
            (4, 0.4, 90, 1, 1),  # the model sees it as well
            (5, 0.5, 30, 0, 1),  # an attack that both miss
            (6, 0.6, 30, 1, 0),  # a false alarm of the model; this rule has nothing to do with it
            (7, 1.5, 90, 0, ("ana", 1)),  # the next day, known from an answer
        ],
    )
    record = records.past(SLOW, FIRST, FIRST + 2 * DAY_MS)
    first, second = record.days
    assert (first.day_ms, first.events, first.left) == (FIRST, 6, 1)
    assert counts(first.changed) == (3, 1, 1, 1) and counts(first.same) == (1, 1, 0, 0)
    assert counts(second.changed) == (1, 1, 0, 0) and second.left == 0
    total = record.total
    assert (total.events, total.left) == (7, 1)
    assert counts(total.changed) == (4, 2, 1, 1) and counts(total.same) == (1, 1, 0, 0)


def test_a_rule_for_normal_traffic_is_compared_with_false_alarms(log, records):
    served(
        log,
        records,
        [
            (1, 0.1, 5, 1, 0),  # a false alarm that the rule takes back
            (2, 0.2, 5, 1, 1),  # an attack that it would hide
            (3, 0.3, 5, 0, 0),  # the model says normal as well
            (4, 0.4, 90, 1, 0),  # a false alarm that stays
        ],
    )
    (day,) = records.past(FAST, FIRST, FIRST + DAY_MS).days
    assert counts(day.changed) == (2, 1, 1, 0) and counts(day.same) == (1, 1, 0, 0)
    assert day.left == 1


def test_a_silent_rule_is_measured_by_the_events_that_it_has_met(log, records):
    """The same events as in the run over the past, but only those since the rule is checked."""
    since_ms = FIRST + DAY_MS // 4
    version = Version(3, 2, "slow", SLOW, FIRST, SILENT, 0.0, since_ms, FIRST + 14 * DAY_MS)
    met = {"rule_hits": [{"rule": 3, "version": 2, "decided": False}]}
    other = {"rule_hits": [{"rule": 3, "version": 1, "decided": False}]}
    served(
        log,
        records,
        [
            (1, 0.1, 90, 0, 1, met),  # met before the version was switched on
            (2, 0.3, 90, 0, 1, met),
            (3, 0.4, 90, 1, 1, met),
            (4, 0.5, 90, 0, 0, met),
            (5, 0.6, 90, 0, 1, other),  # an older version of the rule
            (6, 1.5, 90, 0, None, met),
            (7, 1.6, 30, 0, 1),
        ],
    )
    record = records.live(version, FIRST + 2 * DAY_MS)
    first, second = record.days
    assert (record.first_ms, first.day_ms, first.events, first.left) == (since_ms, FIRST, 4, 1)
    assert counts(first.changed) == (2, 1, 1, 0) and counts(first.same) == (1, 1, 0, 0)
    assert counts(second.changed) == (1, 0, 0, 1) and (second.events, second.left) == (2, 1)
    (mistake,) = record.examples
    assert mistake["event_id"] == "e4" and mistake["values"]["duration"] == 90


def test_the_newest_mistakes_are_shown_with_their_inputs(log, records):
    served(log, records, [(n, 0.05 * n, 90, 0, 0) for n in range(1, 26)])
    record = records.past(SLOW, FIRST, FIRST + 2 * DAY_MS)
    assert record.total.changed.wrong == 25
    assert [example["event_id"] for example in record.examples] == [
        f"e{n}" for n in range(25, 15, -1)
    ]
    newest = record.examples[0]
    assert newest["values"] == {"duration": 90.0, "rate": 1.0, "size": 25}
    assert (newest["decision"], newest["truth"]) == (0, 0)


def test_only_scored_events_of_the_asked_days_count(log, records):
    served(log, records, [(1, 0.5, 90, 0, 1), (2, 1.5, 90, 0, 1), (3, 2.5, 90, 0, 1)])
    # its inputs are stored, but it could not be scored
    lost = {"event_id": ["lost"], "duration": [90.0], "size": [1.0], "rate": [1.0]}
    frame = pd.DataFrame(lost).assign(event_timestamp=pd.Timestamp(FIRST, unit="ms", tz="UTC"))
    for table, names in TABLES.items():
        records.offline.append("kyoto", table, frame[["event_id", "event_timestamp", *names]])
    record = records.past(SLOW, FIRST + DAY_MS // 2, FIRST + 2 * DAY_MS)
    assert record.first_ms == FIRST and record.total.events == 2
    assert counts(record.total.changed) == (2, 2, 0, 0)
    assert records.past(SLOW, FIRST - DAY_MS, FIRST).days == []
