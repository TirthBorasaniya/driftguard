"""Integration: a consumer killed mid-stream loses no event and leaves one decision for each."""

import threading

import pytest

from driftguard.data.registry import dataset_config, feature_names
from driftguard.recovery.segments import Segmenter

from .helpers import DATASET, collect_predictions, compose, log_rows, produce_synthetic, wait_for

pytestmark = pytest.mark.integration


def _stored(event_ids):
    """Decision, score, and label per event of these ids, as the log holds them."""
    rows = log_rows(
        "SELECT d.event_id, d.decision, d.score, d.segment, l.label FROM decisions d "
        "LEFT JOIN labels l USING (event_id) JOIN wanted USING (event_id)",
        event_ids,
    )
    return {row[0]: row[1:] for row in rows}


def test_a_killed_consumer_leaves_one_decision_per_event():
    """
    The container dies while it scores and while it fills the log. After the restart the topic may
    hold an event twice; the log holds every event once, with the decision that was published first.
    """
    produced: dict = {}
    thread = threading.Thread(
        target=lambda: produced.update(ids=produce_synthetic(10_000, 0.0, rate_eps=500, seed=11)[0])
    )
    before = int(log_rows("SELECT count(*) FROM decisions")[0][0])
    thread.start()
    assert wait_for(
        lambda: int(log_rows("SELECT count(*) FROM decisions")[0][0]) > before + 2000, 180
    )
    compose("kill", "-s", "SIGKILL", "consumer")
    compose("start", "consumer")
    thread.join()
    ids = produced["ids"]
    # events that the dead consumer had claimed wait until its leases run out
    assert wait_for(lambda: len(_stored(ids)) == 10_000, 600, interval_s=5)
    assert wait_for(lambda: all(row[3] for row in _stored(ids).values()), 120, interval_s=5)

    stored, first = _stored(ids), {}
    for prediction in collect_predictions(set(ids), timeout_s=300):
        first.setdefault(prediction["event_id"], prediction)
    assert first.keys() == stored.keys()
    names = set(Segmenter.from_config(dataset_config(DATASET).data, feature_names(DATASET)).names)
    for event_id, (decision, score, segment, _label) in stored.items():
        published = first[event_id]
        assert int(decision) == published["decision"], event_id
        assert float(score) == pytest.approx(published["score"], abs=1e-12)
        assert segment == published["segment"] and segment in names
