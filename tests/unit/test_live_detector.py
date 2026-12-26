"""The unknown-attack detector in the live services: training, scoring, routing, and the queue."""

import numpy as np
import pytest
from sqlalchemy import select

from driftguard.benchmark.unknown_attacks import in_order
from driftguard.common.clock import DAY_MS
from driftguard.common.mlflow_client import CHAMPION
from driftguard.data.synthetic import UNKNOWN_FAMILY, synthetic_flows, synthetic_unknown
from driftguard.decisions.tables import decisions, reviews
from driftguard.novelty.detector import EXTREME
from driftguard.producer.replay import flow_record
from driftguard.recovery.parts import HELD_PART
from driftguard.streamfeatures.offline import replay_features

from .live import LiveStack
from .streams import day_ms
from .test_live_strategy import live_configs

pytestmark = pytest.mark.unit
DATASET, START_MS = "cicids2017", day_ms("2017-08-01")
N = 4000


def serve_a_day(folder, configs, change=lambda frame: frame, **options):
    """
    A stack with its first model after one day of ordinary traffic.

    `configs` is what `live_configs` returns, and `change` puts something into the day.
    """
    policy, hold, model, options["novelty"] = configs
    stack = LiveStack(folder, "error_triggered", policy, hold, model, 1, DATASET, **options)
    span = {"start_time_ms": START_MS - 30 * DAY_MS, "step_ms": 30 * DAY_MS // 6000}
    past = synthetic_flows(DATASET, 6000, attack_rate=0.1, seed=7, **span)
    stack.bootstrap(replay_features(past, stack.behaviour(), 500), np.ones(len(past), bool))
    frame = change(synthetic_flows(DATASET, N, 0.05, 3, START_MS, DAY_MS // N, id_tag="-day"))
    names = stack.processor.features
    stack.score([flow_record(row, DATASET, names) for row in frame.to_dict("records")])
    stack.write()
    return stack, frame


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """
    An attack of an unknown kind starts at noon, and only the detector asks for reviews.

    Every event asks for itself, as in E9.
    """
    configs, folder = live_configs(DATASET, o_detector=True), tmp_path_factory.mktemp("detector")
    configs[0]["review_budget"] = None
    stack, frame = serve_a_day(folder, configs, synthetic_unknown, o_groups=False)
    return stack, frame, (frame["label_family"] == UNKNOWN_FAMILY).to_numpy()


def stored(stack, table):
    """Rows of a table of the decision log by their event id."""
    with stack.engine.connect() as connection:
        return {row.event_id: row for row in connection.execute(select(table))}


def test_an_unknown_attack_reaches_the_review_queue_with_its_reason(served):
    stack, frame, attack = served
    log, queue = stored(stack, decisions), stored(stack, reviews)
    assert len(log) == N
    unknown = frame.loc[attack, "event_id"].tolist()
    assert all(EXTREME in log[event_id].unusual for event_id in unknown)
    passed = [event_id for event_id in unknown if not log[event_id].decision]
    sent = [event_id for event_id in passed if event_id in queue]
    # half of the day has left room for a hundred reviews, and more follow as events arrive
    assert len(passed) > 200 and len(sent) > 0.8 * 0.05 * N
    assert queue[sent[0]].reason == log[sent[0]].unusual != HELD_PART
    listed = stack.queue.waiting(limit=5)
    assert all(group["reason"] == log[group["id"]].unusual for group in listed)
    assert len(queue) <= 0.05 * N


def test_the_live_services_send_what_the_offline_comparison_sends(served):
    """E9 measures the detector, the cap, and the order that the consumer uses."""
    stack, frame, _ = served
    champion = stack.models.get(CHAMPION)
    x = replay_features(frame, stack.behaviour(), 500)[stack.features].to_numpy(np.float32)
    passed = champion.score(tuple(stack.features), x) < champion.threshold
    flagged = champion.detector.flags(x) > 0
    expected = in_order(
        frame["event_time"].to_numpy(np.int64), flagged & passed, float(stack.hold["cap"])
    )
    queue = stored(stack, reviews)
    np.testing.assert_array_equal(frame["event_id"].isin(queue).to_numpy(), expected)
    log = stored(stack, decisions)
    unusual = [log[event_id].unusual is not None for event_id in frame["event_id"]]
    np.testing.assert_array_equal(unusual, flagged)


def test_a_retrained_model_brings_its_own_detector(served):
    """A rollback and a promotion then always change both together."""
    stack, frame, _ = served
    first = stack.models.get(CHAMPION).detector
    labels = [
        {
            "event_id": row.event_id,
            "label": int(row.label),
            "label_family": row.label_family,
            "label_time": int(row.event_time),
        }
        for row in frame.itertuples()
    ]
    stack.send_labels(labels)
    trigger = {"dataset": DATASET, "trigger_id": "t1", "window_end_ms": START_MS + DAY_MS}
    stack._run_flow(trigger, "t1")
    version = stack.registry.find_trigger(stack.name, "t1")
    stack.registry.set_alias(stack.name, CHAMPION, version)
    stack.models.refresh()
    second = stack.models.get(CHAMPION).detector
    assert second is not None and second.thresholds != first.thresholds
