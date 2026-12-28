"""Tests for the thread that fills the decision log, and for the queries of the live strategy."""

from types import SimpleNamespace

import numpy as np
import pytest
from confluent_kafka import KafkaError, KafkaException
from sqlalchemy import create_engine, select
from sqlalchemy.exc import DataError, OperationalError

from driftguard.common.clock import DAY_MS
from driftguard.decisions.live import LiveLog
from driftguard.decisions.tables import (
    decisions,
    labels,
    migrate,
    progress,
    reviews,
    rule_hits,
)
from driftguard.decisions.writer import DECISIONS, LABELS, DecisionWriter
from driftguard.recovery.parts import BANDS, HELD_PART, part_of

pytestmark = pytest.mark.unit
SEGMENTS = ["tcp/smtp", "udp/dns"]
EDGES = [0.4, 1.0]


@pytest.fixture
def log(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'log.db'}")
    migrate(engine)
    return LiveLog(engine, "kyoto", SEGMENTS)


def _prediction(number, at_ms=0, **changes):
    return {
        "event_id": f"e{number}",
        "dataset": "kyoto",
        "event_time": at_ms,
        "model_version": "1",
        "score": 0.9,
        "decision": 1,
        "threshold": 0.8,
        "shadow_score": None,
        "shadow_version": None,
        "segment": "tcp/smtp",
        "review": False,
        "unusual": None,
        "review_reason": HELD_PART if changes.get("review") else None,
        "review_group": f"e{number}",
        "review_question": 1,
        "review_details": None,
        "review_threshold": None,
        "rule_hits": [],
        "rule_decision": None,
        **changes,
    }


def _label(number, value=1, at_ms=0):
    return {"event_id": f"e{number}", "label": value, "label_family": "", "label_time": at_ms}


def _message(topic, value, partition=0, error=None):
    return SimpleNamespace(
        topic=lambda: topic,
        value=lambda: value,
        partition=lambda: partition,
        offset=lambda: 7,
        error=lambda: error,
    )


class FakeConsumer:
    """
    Returns the given polls once, then stops the writer.

    Like the real client it refuses a commit when no message has arrived since the last one.
    """

    def __init__(self, *polls):
        self.polls, self.commits, self.o_closed = list(polls), 0, False
        self.o_new, self.refusals = False, []

    def consume(self, num_messages, timeout):
        if not self.polls:
            self.writer.stop()
            return []
        poll = self.polls.pop(0)
        self.o_new |= any(not message.error() for message in poll)
        return poll

    def commit(self, asynchronous):
        assert not asynchronous
        if self.refusals or not self.o_new:
            code = self.refusals.pop() if self.refusals else KafkaError._NO_OFFSET
            raise KafkaException(KafkaError(code))
        self.commits, self.o_new = self.commits + 1, False

    def close(self):
        self.o_closed = True


def _writer(log, *polls, decode=dict):
    consumer = FakeConsumer(*polls)
    streams = {"predictions": (DECISIONS, decode), "labels": (LABELS, dict)}
    consumer.writer = DecisionWriter(consumer, streams, log, retry_s=0.0)
    return consumer.writer, consumer


def _all(log, table):
    with log.engine.connect() as connection:
        return connection.execute(select(table)).all()


# ----- writer -----


def test_decisions_labels_reviews_and_positions_arrive_together(log):
    poll = [
        _message("predictions", _prediction(1, 50, review=True), partition=0),
        _message("predictions", _prediction(2, 40, shadow_score=0.3, shadow_version="2"), 1),
        _message("predictions", _prediction(1, 50, review=True), partition=0),
        _message("labels", _label(1, 0, at_ms=60), partition=3),
    ]
    writer, consumer = _writer(log, poll)
    writer.run()
    assert {row.event_id for row in _all(log, decisions)} == {"e1", "e2"}
    assert [row.event_id for row in _all(log, reviews)] == ["e1"] and consumer.commits == 1
    assert len(_all(log, labels)) == 1 and log.repeats == 1 and consumer.o_closed
    positions = {(r.stream, r.partition): r.position_ms for r in _all(log, progress)}
    assert positions == {("decisions", 0): 50, ("decisions", 1): 40, ("labels", 3): 60}
    row = log.labelled(0, 100)
    assert row.model.tolist() == ["1"] and np.isnan(row.shadow_score).all()


@pytest.mark.parametrize("o_same_poll", [True, False])
def test_a_repeated_event_changes_neither_its_decision_nor_the_review_queue(log, o_same_poll):
    """The second scoring held the event back; the first decision had already gone out."""
    first = _message("predictions", _prediction(1, score=0.9, review=False))
    second = _message("predictions", _prediction(1, score=0.1, decision=0, review=True))
    writer, _ = _writer(log, *([[first, second]] if o_same_poll else [[first], [second]]))
    writer.run()
    assert log.repeats == 1
    (row,) = _all(log, decisions)
    assert (row.score, row.decision) == (0.9, 1) and _all(log, reviews) == []


def test_an_outage_of_the_database_repeats_the_batch_and_loses_nothing(log):
    writer, consumer = _writer(log, [_message("predictions", _prediction(1))])
    store, failures = log.store, [OperationalError("insert", {}, Exception("down"))] * 3

    def flaky(*args):
        if failures:
            assert consumer.commits == 0
            raise failures.pop()
        return store(*args)

    log.store = flaky
    writer.run()
    assert not failures and consumer.commits == 1 and len(_all(log, decisions)) == 1


def test_a_topic_that_does_not_exist_yet_does_not_end_the_writer(log):
    """Until the bootstrap has created the topics, the client returns nothing but errors."""
    missing = _message("predictions", None, error="unknown topic or partition")
    writer, consumer = _writer(log, [missing], [_message("predictions", _prediction(1))])
    writer.run()
    assert consumer.commits == 1 and len(_all(log, decisions)) == 1


def test_a_refused_commit_brings_the_messages_again_and_changes_nothing(log):
    """After an outage longer than the poll interval the group has dropped this consumer."""
    poll = [_message("predictions", _prediction(1, score=0.9))]
    writer, consumer = _writer(log, poll, poll, [_message("predictions", _prediction(2))])
    consumer.refusals = [KafkaError.UNKNOWN_MEMBER_ID]
    writer.run()
    assert consumer.commits == 2 and log.repeats == 1
    assert {row.event_id for row in _all(log, decisions)} == {"e1", "e2"}


def test_a_record_that_the_database_refuses_does_not_stop_the_log(log):
    """Postgres refuses a key that is too long; everything around it is stored."""
    poll = [_message("predictions", _prediction(n, at_ms=n)) for n in range(5)]
    poll += [_message("labels", _label(n, at_ms=n)) for n in range(5)]
    writer, consumer = _writer(log, poll)
    store = log.store

    def strict(new_decisions, new_labels, positions):
        if any(row["event_id"] == "e3" for row in new_decisions):
            raise DataError("insert", {}, Exception("value too long for type character varying"))
        return store(new_decisions, new_labels, positions)

    log.store = strict
    writer.run()
    assert {row.event_id for row in _all(log, decisions)} == {"e0", "e1", "e2", "e4"}
    assert len(_all(log, labels)) == 5 and consumer.commits == 1


def test_records_that_cannot_be_read_or_belong_to_another_source_are_skipped(log):
    def decode(value):
        if value == b"poison":
            raise ValueError("bad magic byte")
        return dict(value)

    old = {
        name: value
        for name, value in _prediction(3).items()
        if name not in ("segment", "unusual") and not name.startswith(("review", "rule"))
    }
    poll = [
        _message("predictions", b"poison"),
        _message("predictions", _prediction(1, dataset="cicids2017")),
        _message("predictions", None, error="broker down"),
        _message("predictions", old),  # written before these fields existed
        _message("predictions", _prediction(2)),
    ]
    writer, consumer = _writer(log, poll, decode=decode)
    writer.run()
    assert {(r.event_id, r.segment) for r in _all(log, decisions)} == {
        ("e2", "tcp/smtp"),
        ("e3", "unknown"),
    }
    log.add_labels(np.array(["e2", "e3"]), np.array([1, 1]), np.array([5, 5]))
    assert log.labelled(0, 10).keys.tolist() == ["e2"]  # an unknown segment is not judged


def test_the_rules_that_an_event_has_met_are_stored_with_its_decision_and_only_once(log):
    silent, live = ({"rule": n, "version": 1, "decided": n == 2} for n in (1, 2))
    met = _message("predictions", _prediction(1, 50, rule_hits=[silent, live]))
    poll = [met, _message("predictions", _prediction(2, 60)), met]
    writer, _ = _writer(log, poll, [met])
    writer.run()
    rows = [(r.event_id, r.rule, r.version, r.event_time, r.decided) for r in _all(log, rule_hits)]
    assert sorted(rows) == [("e1", 1, 1, 50, 0), ("e1", 2, 1, 50, 1)]


# ----- finished days -----


def test_a_day_is_over_once_every_partition_of_both_streams_has_passed_it(log):
    assert log.closed_day() is None and log.next_day(0) is None
    day = 10 * DAY_MS
    log.store([_prediction(1, day + 5)], [], {("decisions", 0): day + 5})
    assert log.closed_day() == 9 * DAY_MS  # no label yet: at most one day behind the newest event
    log.store([], [_label(1, at_ms=day + 7)], {("labels", 0): day + 7})
    assert log.closed_day() == day
    log.store([], [], {("decisions", 1): day - 9 * DAY_MS})
    assert log.closed_day() == 9 * DAY_MS  # a slow partition holds it back, by one day at most
    log.store([], [], {("decisions", 1): day + 1, ("decisions", 0): day - 3 * DAY_MS})
    assert log.closed_day() == day  # a repeated old event moves nothing back
    assert log.next_day(0) == day and log.next_day(day + DAY_MS) is None


# ----- queries of the hold -----


def test_parts_are_counted_in_the_database_as_the_hold_computes_them(log):
    rng = np.random.default_rng(0)
    n = 400
    score, threshold = rng.random(n).round(2), rng.choice([0.5, 0.8], n)
    segment, time = rng.integers(0, 2, n), rng.integers(0, 3, n) * DAY_MS
    o_review, version = rng.random(n) < 0.3, rng.choice(["1", "2"], n)
    batch = [
        _prediction(
            i,
            int(time[i]),
            score=float(score[i]),
            threshold=float(threshold[i]),
            decision=int(score[i] >= threshold[i]),
            segment=SEGMENTS[segment[i]],
            review=bool(o_review[i]),
            model_version=str(version[i]),
        )
        for i in range(n)
    ]
    log.store(batch, [], {})
    part = part_of(segment, score, threshold, EDGES)
    size = {"minlength": len(SEGMENTS) * len(BANDS)}
    # what another model decided, or this one at another threshold, does not count
    own = (time >= DAY_MS) & (time < 2 * DAY_MS) & (version == "2") & (threshold == 0.5)
    np.testing.assert_array_equal(
        log.part_counts(DAY_MS, 2 * DAY_MS, EDGES, "2", 0.5), np.bincount(part[own], **size)
    )
    later = (time >= DAY_MS) & o_review
    np.testing.assert_array_equal(
        log.reviews_per_part(DAY_MS, EDGES), np.bincount(part[later], **size)
    )


def test_a_finished_step_is_saved_whole_and_the_actions_stay_in_order(log):
    assert log.load_state() is None
    first = {"kind": "wait", "reason": "a", "evidence": {"x": [1, 2]}}
    log.save_step(DAY_MS, {"n": 1}, [first, {**first, "kind": "retrain"}])
    log.save_step(DAY_MS, {"n": 2}, [{**first, "kind": "replaced"}])  # the same day again
    log.save_step(2 * DAY_MS, {"n": 3})
    assert log.load_state() == {"n": 3}
    assert [a["kind"] for a in log.taken()] == ["wait", "retrain", "replaced"]
    assert log.taken(2 * DAY_MS) == [] and log.taken()[0]["evidence"] == {"x": [1, 2]}
