"""Reviews near the threshold in the live services: training, scoring, routing, and the queue."""

import numpy as np
import pytest

from driftguard.benchmark.unknown_attacks import in_order
from driftguard.common.mlflow_client import CHAMPION
from driftguard.decisions.tables import decisions, reviews
from driftguard.recovery.parts import NEAR_THRESHOLD
from driftguard.streamfeatures.offline import replay_features

from .test_live_detector import DATASET, serve_a_day, stored
from .test_live_strategy import live_configs

pytestmark = pytest.mark.unit


def test_the_events_just_below_the_threshold_wait_for_a_person(tmp_path):
    """With the switches of the repository: these reviews are on, and the detector is off."""
    configs = live_configs(DATASET)
    assert configs[0]["review_budget"] is not None and configs[3] is None
    stack, frame = serve_a_day(tmp_path, configs)
    champion = stack.models.get(CHAMPION)
    x = replay_features(frame, stack.behaviour(), 500)[stack.features].to_numpy(np.float32)
    score = champion.score(tuple(stack.features), x)
    near = (score >= champion.review_threshold) & (score < champion.threshold)
    expected = in_order(frame["event_time"].to_numpy(np.int64), near, float(stack.hold["cap"]))
    queue = stored(stack, reviews)
    assert expected.sum() > 20
    np.testing.assert_array_equal(frame["event_id"].isin(queue).to_numpy(), expected)
    assert {row.reason for row in queue.values()} == {NEAR_THRESHOLD}
    # the model has passed all of them, and the log says so
    log = stored(stack, decisions)
    assert all(log[event_id].decision == 0 for event_id in queue)
