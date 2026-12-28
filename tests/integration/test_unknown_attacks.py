"""Integration: an attack of an unknown kind waits for a person, unless the model catches it."""

import itertools
import uuid
from collections import Counter
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from driftguard.benchmark.live_break import (
    ATTACKS,
    FIRST_DAY_MS,
    NEW_FIRST_MODEL,
    TCP,
    passed_narrowly,
)
from driftguard.common.clock import DAY_MS, MINUTE_MS, day_start
from driftguard.common.mlflow_client import CHAMPION, MlflowRegistry, model_name
from driftguard.common.settings import get_settings
from driftguard.data.registry import dataset_config
from driftguard.data.synthetic import synthetic_burst, synthetic_flows, synthetic_strengths
from driftguard.recovery.parts import HELD_PART
from driftguard.recovery.questions import Questions

from .helpers import DATASET, collect_predictions, log_rows, metric_value, produce, wait_for

pytestmark = pytest.mark.integration
# ordinary events of the day, and events of the attack among them
EVENTS, COPIES = 3000, 60
SCORES = "SELECT event_id, score FROM decisions JOIN wanted USING (event_id)"
# questions that these events have asked, and all events of their days
ASKED = "SELECT count(DISTINCT (group_id, question)) FROM reviews JOIN wanted USING (event_id)"
SCORED = f"""
SELECT count(*) FROM decisions WHERE event_time / {DAY_MS} IN
(SELECT event_time / {DAY_MS} FROM decisions JOIN wanted USING (event_id))
"""
REASONS = """
SELECT event_id, r.reason, d.decision
FROM reviews r JOIN decisions d USING (event_id) JOIN wanted USING (event_id)
"""
# what can become of an event that nobody has to look at
CAUGHT, NO_ROOM, MISSED = "caught by the model", "no room for a question", "missed"


@pytest.fixture(scope="module")
def api() -> Iterator[httpx.Client]:
    """The review API for a script, which has no account."""
    settings = get_settings()
    headers = {"Authorization": f"Bearer {settings.admin_token.get_secret_value()}"}
    with httpx.Client(base_url=settings.reviews_url, headers=headers, timeout=10) as client:
        yield client


@pytest.fixture(scope="module")
def day(api) -> SimpleNamespace:
    """
    A day of ordinary traffic with an attack of an unknown kind that the model passes narrowly.

    How a model scores a given attack depends on what it has learned, also from the tests before
    this one. So the attack is weakened for the model in service. No event gets a label: an attack
    with labels is not unknown, and the next model would catch it at almost every strength.

    Returns
    -------
    day : namespace
        The `model` in service, the `predictions` by event id, and the ids of the `versions` of the
        attack that were tried and of the `attack` that came of it.
    """
    settings = get_settings()
    model = MlflowRegistry(settings.mlflow_tracking_uri).get_alias(model_name(DATASET), CHAMPION)
    assert model.review_threshold is not None, (
        f"version {model.version} is older than these reviews and stores no limit for them; "
        f"{NEW_FIRST_MODEL}"
    )
    metrics = f"{settings.serving_url}/metrics"
    served = {"alias": CHAMPION, "version": model.version}
    assert wait_for(
        lambda: metric_value(metrics, "driftguard_model_info", **served) == 1.0, 60
    ), f"the router has not loaded version {model.version}"

    newest = api.get("/status").raise_for_status().json()["newest_event_ms"]
    # a day of its own, so that no group of an earlier run goes on
    start_ms = FIRST_DAY_MS if newest is None else day_start(newest) + DAY_MS
    tag, minutes, versions = uuid.uuid4().hex[:8], itertools.count(), []

    def tried(attack: pd.Series, strengths: np.ndarray) -> pd.DataFrame:
        minute = next(minutes)
        at_ms, name = start_ms + minute * MINUTE_MS, f"-{tag}-{minute}"
        part = synthetic_strengths(attack, strengths, at_ms, 1000, name, o_unknown=True)
        ids = part["event_id"].tolist()
        produce(part, label_coverage=0.0)
        assert wait_for(
            lambda: len(log_rows(SCORES, ids)) == len(ids), 60
        ), f"not all of the {len(ids)} versions of the attack have a score after a minute"
        versions.extend(ids)
        return part.assign(score=part["event_id"].map(dict(log_rows(SCORES, ids))).astype(float))

    attacks = synthetic_flows(DATASET, ATTACKS, attack_rate=1.0, seed=31)
    # a traffic type that nothing else uses: a hold on another one can last from an earlier test
    attacks = attacks.assign(protocol=np.float32(TCP), dst_port=np.float32(8443))
    event = passed_narrowly(attacks, tried, model.review_threshold, model.threshold)

    later_ms = start_ms + 60 * MINUTE_MS
    traffic = synthetic_flows(DATASET, EVENTS, seed=31, start_time_ms=later_ms, id_tag=f"-{tag}")
    # in the second half, when others have asked questions already
    middle_ms, end_ms = (int(traffic["event_time"].iloc[i]) for i in (EVENTS // 2, -1))
    attack = synthetic_burst(event, COPIES, middle_ms, (end_ms - middle_ms) // COPIES, f"-{tag}")
    traffic = pd.concat([traffic, attack]).sort_values("event_time", ignore_index=True)
    produce(traffic, rate_eps=500, label_coverage=0.0)
    sent = {*versions, *traffic["event_id"]}
    predictions = {p["event_id"]: p for p in collect_predictions(sent, timeout_s=120)}
    assert set(predictions) == sent, f"{len(sent - set(predictions))} events have no prediction"
    used = {p["model_version"] for p in predictions.values()}
    assert used == {model.version}, f"the model changed during the test: versions {sorted(used)}"
    ids = attack["event_id"].tolist()
    return SimpleNamespace(model=model, predictions=predictions, versions=versions, attack=ids)


def became(prediction: dict[str, Any]) -> str:
    """What became of an event: why it waits for a person, or what the model decided alone."""
    if prediction["review"]:
        return f"waits, {prediction['review_reason']}"
    if prediction["decision"]:
        return CAUGHT
    return NO_ROOM if prediction["score"] >= prediction["review_threshold"] else MISSED


def test_an_unknown_attack_waits_for_a_person(api, day):
    """Its events are near the threshold, or unusual where the detector is switched on."""
    # a hold that an earlier test has left behind sends events for its own reason
    sent = [p for p in day.predictions.values() if p["review_reason"] not in (None, HELD_PART)]
    waiting = {p["event_id"]: p["review_reason"] for p in sent}
    model, events = day.model, Counter(became(day.predictions[i]) for i in day.attack)
    assert set(day.attack) <= set(waiting), (
        f"events of the attack by what became of them: {dict(events)}; version {model.version} "
        f"sends scores from {model.review_threshold:.3f} to {model.threshold:.3f} to a person"
    )
    # an alarm needs no review, and what finds no room for a question stays with the model
    assert all(p["decision"] == 0 for p in sent)

    ids = [*day.attack, *(set(waiting) - set(day.attack))]
    assert wait_for(lambda: len(log_rows(REASONS, ids)) == len(ids), 60)
    for event_id, reason, decision in log_rows(REASONS, ids):
        assert reason == waiting[event_id] and decision == "0"
    rule = Questions(dataset_config(DATASET)["reviews"]["groups"])
    asked, scored = (int(log_rows(query, ids)[0][0]) for query in (ASKED, SCORED))
    assert 0 < asked <= rule.most(scored)

    def get(path):
        return api.get(path).raise_for_status().json()

    outcome = get(f"/decisions/{ids[0]}")
    assert outcome["decided_by"] == "in review" and outcome["decision"] is None
    assert outcome["review_reason"] == waiting[ids[0]]
    group = get(f"/groups/{outcome['group']}")
    assert group["waiting"] > 0 and group["reason"] == waiting[ids[0]]
    body = {"verdict": "attack", "question": group["question"], "reviewer": "test"}
    answered = api.post(f"/groups/{group['id']}/answer", json=body).raise_for_status().json()
    assert answered["decided"] == group["waiting"]
    outcome = get(f"/decisions/{ids[0]}")
    assert outcome["decision"] == "attack" and outcome["decided_by"] == "reviewer"


def test_an_attack_that_raises_an_alarm_is_caught_and_not_missed(api, day):
    """
    The model catches the strongest versions of it. Nobody is asked about a catch, nor about a miss,
    and the decision tells the two apart.
    """
    decisions = {CAUGHT: "attack", MISSED: "normal"}
    events = {event_id: became(day.predictions[event_id]) for event_id in day.versions}
    assert CAUGHT in events.values(), Counter(events.values())
    for event_id, what in events.items():
        if what in decisions:
            outcome = api.get(f"/decisions/{event_id}").raise_for_status().json()
            assert outcome["decision"] == decisions[what] and outcome["decided_by"] == "model"
            assert outcome["review_reason"] is None and outcome["group"] is None
