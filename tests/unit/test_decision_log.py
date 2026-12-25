"""Tests for the decision log: one contract for both stores, the schema, and the crash window."""

import fakeredis
import numpy as np
import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine
from sqlalchemy.dialects import postgresql

from driftguard.consumer.idempotency import IdempotencyStore
from driftguard.decisions.log import Decisions, Labelled, ReplayLog, SqlDecisionLog
from driftguard.decisions.tables import decisions, metadata, migrate

from .test_consumer import FakeScorer, _messages, _processor, _records

pytestmark = pytest.mark.unit
SEGMENTS = ["tcp/smtp", "udp/dns", "icmp/other"]
TIMES = np.arange(10, dtype=np.int64) * 1000


def _sql(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'log.db'}")
    migrate(engine)
    return SqlDecisionLog(engine, "kyoto", SEGMENTS)


@pytest.fixture(params=["sql", "arrays"])
def log(request, tmp_path):
    """Both stores behind the same interface."""
    return _sql(tmp_path) if request.param == "sql" else ReplayLog(TIMES)


def _batch(positions, score, model="1"):
    keys = np.asarray(positions)
    return Decisions(
        keys,
        TIMES[keys],
        np.full(len(keys), score),
        np.full(len(keys), int(score > 0.5)),
        np.asarray(keys % 3, dtype=np.int16),
        model,
        0.5,
    )


def _keys(rows: Labelled) -> list[int]:
    return [int(key) for key in rows.keys]


# ----- contract of both stores -----


def test_a_repeated_event_keeps_its_first_decision(log):
    assert log.record(_batch([0, 1, 2], 0.9)) == 3
    assert log.record(_batch([1, 2, 3], 0.1, model="2")) == 1
    assert log.repeats == 2
    log.add_labels(np.array([0, 1, 2, 3]), np.array([1, 0, 1, 0]), np.array([5, 6, 7, 8]))
    rows = log.labelled(0, 100)
    assert _keys(rows) == [0, 1, 2, 3]
    assert rows.score.tolist() == [0.9, 0.9, 0.9, 0.1] and rows.decision.tolist() == [1, 1, 1, 0]
    assert rows.segment.tolist() == [0, 1, 2, 0] and rows.label.tolist() == [1, 0, 1, 0]


def test_a_repeated_label_keeps_the_first_one(log):
    log.record(_batch([4], 0.9))
    assert log.add_labels(np.array([4]), np.array([1]), np.array([50])) == 1
    assert log.add_labels(np.array([4]), np.array([0]), np.array([60])) == 0
    rows = log.labelled(0, 100)
    assert rows.label.tolist() == [1] and rows.label_time.tolist() == [50]


def test_reads_return_only_labels_that_had_arrived(log):
    log.record(_batch(range(6), 0.9))
    log.add_labels(np.arange(6), np.ones(6, dtype=int), np.array([10, 20, 20, 30, 40, 50]))
    assert _keys(log.labelled(0, 20)) == [0, 1, 2]
    assert _keys(log.labelled(20, 40)) == [3, 4]  # the lower bound is exclusive
    assert len(log.labelled(60, 90)) == 0


def test_an_event_needs_both_a_decision_and_a_label(log):
    log.record(_batch([0, 1], 0.9))
    log.add_labels(np.array([1, 2]), np.array([0, 1]), np.array([5, 6]))
    assert _keys(log.labelled(0, 100)) == [1]


def test_labelled_rows_can_be_filtered_and_joined(log):
    log.record(_batch(range(4), 0.9))
    log.add_labels(np.arange(4), np.array([0, 1, 0, 1]), np.arange(4) + 1)
    rows = log.labelled(0, 100)
    attacks = rows.take(rows.label == 1)
    assert _keys(attacks) == [1, 3]
    assert _keys(Labelled.concat([attacks, rows.take(np.array([0]))])) == [1, 3, 0]


# ----- schema -----


def test_migration_matches_the_tables_and_can_run_again(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'log.db'}")
    migrate(engine)
    migrate(engine)
    with engine.connect() as connection:
        context = MigrationContext.configure(
            connection, opts={"version_table": "decision_log_version"}
        )
        assert compare_metadata(context, metadata) == []


def test_postgres_insert_ignores_a_repeated_event():
    statement = postgresql.insert(decisions).on_conflict_do_nothing(index_elements=["event_id"])
    sql = str(statement.compile(dialect=postgresql.dialect()))
    assert sql.endswith("ON CONFLICT (event_id) DO NOTHING")


# ----- crash between publishing and marking events done -----


class Killed(BaseException):
    """The consumer process dies."""


def test_consumer_killed_after_publishing_leaves_one_decision_per_event(tmp_path, monkeypatch):
    redis, topic, log = fakeredis.FakeRedis(decode_responses=True), [], _sql(tmp_path)
    records = _records(20)

    def consumer(name):
        processor = _processor(redis, FakeScorer(), [], topic, [])
        processor.idempotency = IdempotencyStore(redis, name, lease_s=120)
        return processor

    first = consumer("a")
    with monkeypatch.context() as patch, pytest.raises(Killed):
        patch.setattr(first.idempotency, "mark_done", lambda ids: (_ for _ in ()).throw(Killed()))
        first.process(_messages(records))
    assert len(topic) == 20  # published, but no event is marked done
    for record in records:  # the dead consumer's leases run out
        redis.delete(f"dg:seen:{record['event_id']}")
    consumer("b").process(_messages(records))
    assert len(topic) == 40  # the raw topic holds every event twice

    for start in range(0, len(topic), 7):  # batch boundaries do not line up with the crash
        part = topic[start : start + 7]
        log.record(
            Decisions(
                np.array([p["event_id"] for p in part]),
                np.array([p["event_time"] for p in part]),
                np.array([p["score"] for p in part]),
                np.array([p["decision"] for p in part]),
                np.zeros(len(part), dtype=np.int16),
                part[0]["model_version"],
                part[0]["threshold"],
            )
        )
    ids = np.array([r["event_id"] for r in records])
    log.add_labels(ids, np.zeros(20, dtype=int), np.full(20, 5))
    rows = log.labelled(0, 10)
    assert sorted(rows.keys) == sorted(ids) and log.repeats == 20
