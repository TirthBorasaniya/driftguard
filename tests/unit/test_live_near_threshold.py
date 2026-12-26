"""Reviews near the threshold in the live services: training, scoring, questions, and the queue."""

import json

import numpy as np
import pytest

from driftguard.common.mlflow_client import CHAMPION
from driftguard.data.registry import dataset_config
from driftguard.decisions.reviews import IN_REVIEW, REVIEWER
from driftguard.decisions.tables import decisions, reviews
from driftguard.producer.replay import flow_record
from driftguard.recovery.parts import NEAR_THRESHOLD
from driftguard.recovery.questions import Day, Questions
from driftguard.streamfeatures.offline import replay_features

from .test_live_detector import DATASET, serve_a_day, stored
from .test_live_strategy import live_configs

pytestmark = pytest.mark.unit
RULE = Questions(dataset_config(DATASET)["reviews"]["groups"])


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """A day with the switches of the repository: these reviews are on, the detector is off."""
    configs = live_configs(DATASET)
    assert configs[0]["review_budget"] is not None and configs[3] is None
    return serve_a_day(tmp_path_factory.mktemp("near"), configs)


def test_the_events_just_below_the_threshold_wait_in_the_groups_of_the_rule(served):
    """E10 measures the rule that the consumer runs."""
    stack, frame = served
    champion = stack.models.get(CHAMPION)
    x = replay_features(frame, stack.behaviour(), 500)[stack.features].to_numpy(np.float32)
    score = champion.score(tuple(stack.features), x)
    near = (score >= champion.review_threshold) & (score < champion.threshold)
    segment = stack.segmenter.codes(x)
    sizes = RULE.ranges(x[:, [stack.features.index(name) for name in RULE.columns]])
    stream = [
        (i + 1, (segment[i], *sizes[i]), frame["event_id"][i], int(frame["event_time"][i]))
        for i in np.flatnonzero(near).tolist()
    ]
    day = Day()
    places = RULE.ask(stream, day)
    expected = {event[2]: place for event, place in zip(stream, places, strict=True) if place}
    queue = stored(stack, reviews)
    assert len(expected) > 20 and day.questions > 10
    assert {i: (r.group_id, r.question) for i, r in queue.items()} == {
        event_id: (place.group, place.question) for event_id, place in expected.items()
    }
    assert {row.reason for row in queue.values()} == {NEAR_THRESHOLD}
    # the model has passed all of them, and the log says so
    log = stored(stack, decisions)
    assert all(log[event_id].decision == 0 for event_id in queue)
    shown = json.loads(next(iter(queue.values())).details)
    config = dataset_config(DATASET)["reviews"]
    assert set(shown["values"]) == {*config["show"], *config["groups"]["columns"]}
    assert set(shown["hosts"]) == {"source", "destination"}
    # reviewers can tell hosts apart, but no address reaches the log
    details = "".join(row.details for row in queue.values())
    assert not any(address in details for address in {*frame["src_ip"], *frame["dst_ip"]})
    (oldest,) = stack.queue.waiting(1)
    assert oldest["review_threshold"] == champion.review_threshold


def test_one_answer_decides_a_flood_of_near_identical_events_and_what_follows(served):
    stack, frame = served
    asked = stored(stack, reviews)
    row = frame[frame["event_id"].isin(asked)].iloc[-1]
    record = flow_record(row.to_dict(), DATASET, stack.processor.features)
    start = int(frame["event_time"].max()) + 60_000
    copies = [
        {**record, "event_id": f"copy{i:03d}", "event_time": start + 15_000 * i} for i in range(200)
    ]
    stack.score(copies[:150])
    stack.write()
    flood = [g for g in stack.queue.waiting(1000) if g["newest_event"].startswith("copy")]
    (group,) = flood
    assert group["waiting"] > 100 and group["question"] == 3
    waits = [i for i in stored(stack, reviews) if i.startswith("copy")]
    assert {stack.queue.outcome(i)["decided_by"] for i in waits} == {IN_REVIEW}
    decided = stack.queue.answer(group["id"], 1, group["question"], "ana", 1)
    assert decided == group["waiting"]
    stack.score(copies[150:])
    stack.write()
    later = [i for i in stored(stack, reviews) if i.startswith("copy") and i not in waits]
    outcomes = [stack.queue.outcome(event_id) for event_id in later]
    assert later and {(o["decided_by"], o["decision"]) for o in outcomes} == {(REVIEWER, 1)}
