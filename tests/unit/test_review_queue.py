"""Tests for the review queue: groups, what an answer covers, and what readers of it see."""

import json

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from driftguard.common.clock import DAY_MS
from driftguard.decisions.live import LiveLog
from driftguard.decisions.reviews import (
    FIRST,
    IN_REVIEW,
    MODEL,
    MOST_DIFFERENT,
    MOST_HOSTS,
    NEWEST,
    REVIEWER,
    RULE,
    AnsweredError,
    OutdatedError,
    ReviewQueue,
)
from driftguard.decisions.tables import MIGRATIONS, migrate
from driftguard.recovery.parts import HELD_PART, NEAR_THRESHOLD
from tests.unit.test_decision_writer import EDGES, SEGMENTS, _label, _prediction

pytestmark = pytest.mark.unit


@pytest.fixture
def log():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    migrate(engine)
    return LiveLog(engine, "kyoto", SEGMENTS)


@pytest.fixture
def queue(log):
    return ReviewQueue(log.engine, "kyoto")


def passed(number, question=1, group="e1", at_ms=None, **changes):
    """An event that the model passed narrowly; it belongs to a group of such events."""
    event = {"review": True, "review_reason": NEAR_THRESHOLD, "decision": 0, "score": 0.3}
    event |= {"review_group": group, "review_question": question, "review_threshold": 0.2}
    return _prediction(number, number if at_ms is None else at_ms, **event | changes)


def decided(queue, *numbers):
    """Who decided these events, and how."""
    outcomes = [queue.outcome(f"e{number}") for number in numbers]
    return [(outcome["decided_by"], outcome["decision"]) for outcome in outcomes]


# ----- groups of one event -----


def test_the_queue_lists_the_oldest_first_and_keeps_the_first_answer(log, queue):
    held = [_prediction(i, 100 - i, review=True, segment="udp/dns") for i in (1, 2, 3)]
    log.store([*held, _prediction(4, 200)], [], {})
    assert [group["id"] for group in queue.waiting()] == ["e3", "e2", "e1"] and queue.count() == 3
    (oldest,) = queue.waiting(1)
    assert (oldest["segment"], oldest["reason"], oldest["decision"]) == ("udp/dns", HELD_PART, 1)
    assert queue.answer("e2", 0, 1, "ana", 5) == 1
    with pytest.raises(AnsweredError):
        queue.answer("e2", 1, 1, "ben", 6)
    for unknown in ("e4", "nothing"):  # e4 was never in review
        with pytest.raises(KeyError):
            queue.answer(unknown, 1, 1, "ana", 7)
    assert queue.count() == 2 and decided(queue, 2) == [(REVIEWER, 0)]
    other = ReviewQueue(log.engine, "cicids2017")
    assert other.waiting() == []
    with pytest.raises(KeyError):
        other.answer("e1", 1, 1, "ana", 8)


def test_a_held_event_has_no_decision_until_a_person_gives_one(log, queue):
    log.store([_prediction(1, review=True), _prediction(4)], [_label(4, 0)], {})
    waiting = queue.outcome("e1")
    assert decided(queue, 1) == [(IN_REVIEW, None)] and waiting["model_decision"] == 1
    queue.answer("e1", 0, 1, "ana", 5)
    assert decided(queue, 1, 4) == [(REVIEWER, 0), (MODEL, 1)]
    assert (queue.outcome("e1")["reviewer"], queue.outcome("e4")["label"]) == ("ana", 0)
    assert queue.outcome("e4")["group"] is None


# ----- what an answer covers -----


def test_an_answer_counts_for_later_events_until_the_group_asks_again(log, queue):
    log.store([passed(1), passed(2)], [], {})
    assert queue.answer("e1", 0, 1, "ana", 5) == 2 and queue.count() == 0
    log.store([passed(3)], [], {})
    assert decided(queue, 1, 2, 3) == [(REVIEWER, 0)] * 3 and queue.count() == 0
    log.store([passed(4), passed(5, question=2)], [], {})
    assert decided(queue, 4, 5) == [(REVIEWER, 0), (IN_REVIEW, None)] and queue.count() == 1
    (group,) = queue.waiting()
    assert (group["events"], group["waiting"], group["question"]) == (5, 1, 2)
    assert queue.answer("e1", 1, 2, "ben", 6) == 1
    # the first answer stays for the events that it decided
    assert decided(queue, 1, 5) == [(REVIEWER, 0), (REVIEWER, 1)]


def test_an_answer_covers_every_question_that_is_still_open(log, queue):
    log.store([passed(1), passed(2, question=2), passed(3, question=3)], [], {})
    assert queue.answer("e1", 1, 3, "ana", 5) == 3
    log.store([passed(4, question=2)], [], {})  # from a partition that was behind
    assert decided(queue, 1, 2, 3, 4) == [(REVIEWER, 1)] * 4 and queue.count() == 0


def test_a_late_event_gets_the_answer_to_its_own_question(log, queue):
    log.store([passed(1)], [], {})
    queue.answer("e1", 0, 1, "ana", 5)
    log.store([passed(2, question=2)], [], {})
    queue.answer("e1", 1, 2, "ana", 6)
    log.store([passed(3), passed(4, question=2)], [], {})
    assert decided(queue, 3, 4) == [(REVIEWER, 0), (REVIEWER, 1)]


def test_an_answer_to_an_older_state_of_the_group_is_refused(log, queue):
    log.store([passed(1), passed(2, question=2)], [], {})
    with pytest.raises(OutdatedError):
        queue.answer("e1", 0, 1, "ana", 5)
    assert decided(queue, 1, 2) == [(IN_REVIEW, None)] * 2
    assert queue.group("e1")["answers"] == []


def test_a_changed_answer_decides_the_same_events_and_both_stay(log, queue):
    log.store([passed(1), passed(2)], [], {})
    queue.answer("e1", 0, 1, "ana", 5)
    log.store([passed(3)], [], {})
    assert queue.answer("e1", 1, 1, "ben", 6, o_change=True) == 3
    log.store([passed(4)], [], {})
    assert decided(queue, 1, 2, 3, 4) == [(REVIEWER, 1)] * 4
    answers = queue.group("e1")["answers"]
    assert [(a["verdict"], a["reviewer"], a["seen"]) for a in answers] == [
        (0, "ana", 2),
        (1, "ben", 3),
    ]


def test_a_reviewer_who_is_not_sure_leaves_the_decision_to_the_model(log, queue):
    log.store([passed(1)], [], {})
    queue.answer("e1", None, 1, "ana", 5)
    assert decided(queue, 1) == [(MODEL, 0)] and queue.count() == 0
    assert queue.outcome("e1")["reviewer"] == "ana"
    log.store([_prediction(2, review=True, segment="udp/dns")], [], {})
    queue.answer("e2", None, 1, "ana", 6)
    assert log.new_verdicts(EDGES).event_ids == []


def test_an_event_that_is_stored_twice_counts_once_in_its_group(log, queue):
    log.store([passed(1), passed(1)], [], {})
    log.store([passed(1), passed(2)], [], {})
    (group,) = queue.waiting()
    assert (group["events"], group["waiting"]) == (2, 2)


# ----- evidence for the hold -----


def test_a_verdict_is_evidence_once_and_counts_for_every_event_of_its_group(log, queue):
    held = {"review_reason": HELD_PART, "segment": "udp/dns", "decision": 1, "score": 0.9}
    log.store([passed(3, group="e3", **held), passed(1, **held), passed(2, **held)], [], {})
    assert log.new_verdicts(EDGES).event_ids == []
    queue.answer("e1", 1, 1, "ana", 5)
    queue.answer("e1", 0, 1, "ana", 6, o_change=True)  # the hold hears the changed answer
    verdicts = log.new_verdicts(EDGES)
    assert verdicts.event_ids == ["e1", "e2"] and verdicts.wrong.tolist() == [1, 1]
    assert verdicts.part.tolist() == [5, 5]  # udp/dns, alarm
    log.save_step(DAY_MS, {}, used=verdicts.event_ids)
    assert log.new_verdicts(EDGES).event_ids == []


def test_answers_about_single_events_say_nothing_about_a_held_part(log, queue):
    """They are no sample of their part, and the hold was evaluated without them."""
    log.store([passed(1, segment="udp/dns"), _prediction(2, review=True)], [], {})
    assert log.reviews_per_part(0, EDGES).sum() == 1
    queue.answer("e1", 1, 1, "ana", 5)
    assert log.new_verdicts(EDGES).event_ids == []
    assert queue.outcome("e1")["review_reason"] == NEAR_THRESHOLD


# ----- what a reviewer sees -----


def test_a_group_shows_what_its_events_have_in_common(log, queue):
    def details(size, source):
        hosts = {"source": source, "destination": "web"}
        return json.dumps({"values": {"bytes": size, "packets": 3}, "hosts": hosts})

    many = [
        passed(i, review_details=details(100 + i, f"h{i}"), score=(i + 5) % 30 / 100)
        for i in range(30)
    ]
    log.store([{**event, "review_group": "e0"} for event in many[:3]], [], {})
    odd = passed(30, group="e0", at_ms=10, score=0.05, review_details=details(4000, "h0"))
    log.store([*({**event, "review_group": "e0"} for event in many[3:]), odd], [], {})
    group = queue.group("e0")
    assert group["common"]["values"] == {"bytes": [100, 4000], "packets": [3, 3]}
    assert group["common"]["hosts"]["destination"] == ["web"]
    assert len(group["common"]["hosts"]["source"]) == MOST_HOSTS
    assert (group["low_score"], group["high_score"]) == (0.0, 0.29)
    assert (group["first_ms"], group["last_ms"], group["newest_event"]) == (0, 29, "e29")
    assert (group["threshold"], group["review_threshold"]) == (0.8, 0.2)
    assert group["questions"] == [{"number": 1, "asked_ms": 0, "events": 31}]
    shown = {example["why"]: example["event_id"] for example in group["examples"]}
    assert shown == {NEWEST: "e29", FIRST: "e0", MOST_DIFFERENT: "e30"}
    with pytest.raises(KeyError):
        queue.group("e5")


def test_a_group_of_one_event_shows_it_once(log, queue):
    log.store([_prediction(1, review=True)], [], {})
    (example,) = queue.group("e1")["examples"]
    assert (example["why"], example["event_id"], example["details"]) == (NEWEST, "e1", {})


# ----- readers that follow the decisions -----


def test_a_reader_of_the_changes_sees_every_decision_once_it_is_made(log, queue):
    log.store([_prediction(3), passed(1), passed(2)], [], {})
    seen, place = [], (0, "")
    for _ in range(2):
        outcomes, place = queue.changes(place, limit=2)
        seen += [(o["event_id"], o["decided_by"]) for o in outcomes]
    assert seen == [("e1", IN_REVIEW), ("e2", IN_REVIEW), ("e3", MODEL)]
    assert queue.changes(place) == ([], place)
    queue.answer("e1", 1, 1, "ana", 5)
    log.store([_prediction(4), passed(5)], [], {})
    outcomes, place = queue.changes(place)
    assert [(o["event_id"], o["decided_by"]) for o in outcomes] == [
        ("e1", REVIEWER),
        ("e2", REVIEWER),
        ("e4", MODEL),
        ("e5", REVIEWER),
    ]
    assert queue.changes(place) == ([], place)
    assert ReviewQueue(log.engine, "cicids2017").changes() == ([], (0, ""))


def test_a_person_comes_before_the_rules_and_the_rules_before_the_model(log, queue):
    asked = {"review": True, "decision": 0, "rule_decision": 1}
    events = [_prediction(n, n, **asked) for n in (11, 12, 13)]
    log.store([*events, _prediction(14, 14, decision=0, rule_decision=1)], [], {})
    queue.answer("e11", 0, 1, "ana", 1)
    queue.answer("e12", None, 1, "ana", 1)  # not sure, so the rule decides
    assert decided(queue, 11, 12, 13, 14) == [
        (REVIEWER, 0),
        (RULE, 1),
        (IN_REVIEW, None),
        (RULE, 1),
    ]
    outcome = queue.outcome("e14")
    assert (outcome["model_decision"], outcome["rule_decision"]) == (0, 1)


# ----- migration -----


def _at(engine, revision, downgrade=False):
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        (command.downgrade if downgrade else command.upgrade)(config, revision)


def test_the_migration_keeps_what_is_in_the_queue_and_what_was_answered():
    engine = create_engine("sqlite://", poolclass=StaticPool)
    _at(engine, "0003")
    decision = (
        "INSERT INTO decisions (event_id, source, event_time, model_version, score, threshold, "
        "decision, segment) VALUES (:id, 'kyoto', 7, '1', 0.9, 0.8, 1, 'udp/dns')"
    )
    review = (
        "INSERT INTO reviews (event_id, source, event_time, verdict, reviewer, answered_at) "
        "VALUES (:id, 'kyoto', 7, :verdict, :reviewer, :at)"
    )
    with engine.begin() as connection:
        connection.execute(text(decision), [{"id": f"e{i}"} for i in (1, 2, 3)])
        answered = {"verdict": 0, "reviewer": "ana", "at": 5}
        waits = dict.fromkeys(answered)
        connection.execute(text(review), [{"id": "e1", **answered}, {"id": "e2", **waits}])
    migrate(engine)
    queue = ReviewQueue(engine, "kyoto")
    assert decided(queue, 1, 2, 3) == [(REVIEWER, 0), (IN_REVIEW, None), (MODEL, 1)]
    assert [group["id"] for group in queue.waiting()] == ["e2"]
    assert queue.group("e1")["answers"][0]["answered_at"] == 5
    assert [o["event_id"] for o in queue.changes()[0]] == ["e1", "e2", "e3"]
    queue.answer("e2", 1, 1, "ben", 6)
    _at(engine, "0003", downgrade=True)
    with engine.connect() as connection:
        rows = connection.execute(text("SELECT event_id, verdict, reviewer FROM reviews")).all()
    assert sorted(rows) == [("e1", 0, "ana"), ("e2", 1, "ben")]


def test_reviews_from_before_the_detector_belong_to_held_parts():
    engine = create_engine("sqlite://", poolclass=StaticPool)
    _at(engine, "0002")
    with engine.begin() as connection:
        waiting = "INSERT INTO reviews (event_id, source, event_time) VALUES ('a', 'kyoto', 1)"
        connection.execute(text(waiting))
    migrate(engine)
    with engine.connect() as connection:
        assert connection.execute(text("SELECT reason FROM reviews")).scalar_one() == HELD_PART
