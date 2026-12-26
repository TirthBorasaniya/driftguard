"""Tests for the review queue, its API, and the routing of held traffic while it is scored."""

import json

import fakeredis
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from driftguard.common.clock import DAY_MS
from driftguard.common.settings import Settings
from driftguard.decisions.api import create_app
from driftguard.decisions.live import LiveLog
from driftguard.decisions.tables import migrate
from driftguard.recovery.held import DAY_KEY, HELD_KEY, ReviewRouter, publish_held
from driftguard.recovery.parts import select_for_review, sent_by_holds
from tests.unit.test_decision_writer import EDGES, SEGMENTS, _label, _prediction

pytestmark = pytest.mark.unit
TOKEN = "a-long-review-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def engine():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    migrate(engine)
    log = LiveLog(engine, "kyoto", SEGMENTS)
    held = [_prediction(i, 100 - i, review=True, segment="udp/dns") for i in (1, 2, 3)]
    log.store([*held, _prediction(4, 200)], [_label(4, 0)], {})
    return engine


# ----- API -----


@pytest.fixture
def client(engine):
    settings = Settings(_env_file=None, ADMIN_TOKEN=TOKEN, DATASET="kyoto")
    with TestClient(create_app(settings, engine)) as client:
        yield client


def test_every_endpoint_about_traffic_needs_the_token(client):
    paths = [("get", path) for path in ("/reviews", "/decisions/e1", "/actions", "/strategy")]
    for method, path in [*paths, ("post", "/reviews/e1")]:
        body = {"json": {"verdict": "attack", "reviewer": "x"}} if method == "post" else {}
        assert getattr(client, method)(path, **body).status_code == 401
        wrong = {"Authorization": "Bearer something-else-entirely"}
        assert getattr(client, method)(path, headers=wrong, **body).status_code == 401
    assert client.get("/healthz").status_code == client.get("/readyz").status_code == 200


def test_a_reviewer_answers_through_the_api(client):
    listed = client.get("/reviews", params={"limit": 2}, headers=AUTH).json()
    assert listed["open"] == 3 and [r["event_id"] for r in listed["reviews"]] == ["e3", "e2"]
    assert listed["reviews"][0]["model_decision"] == "attack"
    body = {"verdict": "normal", "reviewer": "ana"}
    done = client.post("/reviews/e3", json=body, headers=AUTH)
    assert done.status_code == 200
    assert (done.json()["decision"], done.json()["decided_by"]) == ("normal", "reviewer")
    assert client.post("/reviews/e3", json=body, headers=AUTH).status_code == 409
    assert client.post("/reviews/e4", json=body, headers=AUTH).status_code == 404
    assert client.get("/decisions/none", headers=AUTH).status_code == 404
    for bad in ({"verdict": "maybe", "reviewer": "a"}, {"verdict": "attack", "reviewer": ""}):
        assert client.post("/reviews/e2", json=bad, headers=AUTH).status_code == 422
    assert client.get("/reviews", params={"limit": 501}, headers=AUTH).status_code == 422
    assert "driftguard_reviews_answered_total" in client.get("/metrics").text


def test_the_state_of_the_strategy_can_be_read(client, engine):
    assert client.get("/strategy", headers=AUTH).json()["strategy"] is None
    log = LiveLog(engine, "kyoto", SEGMENTS)
    model = {"version": "2", "threshold": 0.7, "recall": 0.9}
    keeper = {"model": model, "trial": None, "probation": {"candidate": {"version": "1"}}}
    state = {"strategy": "error_triggered", "now_ms": DAY_MS, "keeper": keeper}
    log.save_step(DAY_MS, {**state, "hold": {"holds": [{"part": 2}]}}, [])
    answer = client.get("/strategy", headers=AUTH).json()
    assert (answer["serving"], answer["shadow"], answer["day_ms"]) == (model, "1", DAY_MS)
    assert answer["held"] == ["icmp/dhcp, alarm"]


def test_the_review_api_is_not_ready_without_its_tables():
    empty = create_engine("sqlite://", poolclass=StaticPool)
    settings = Settings(_env_file=None, ADMIN_TOKEN=TOKEN, DATASET="kyoto")
    with TestClient(create_app(settings, empty)) as client:
        assert client.get("/readyz").status_code == 503
        assert client.get("/healthz").status_code == 200


# ----- routing while scoring -----


def _traffic(n, seed=0):
    rng = np.random.default_rng(seed)
    time = np.sort(rng.integers(0, 2 * DAY_MS, n))
    return time, rng.integers(0, 2, n), rng.random(n), np.full(n, 0.5)


@pytest.mark.parametrize("batch", [1, 37, 5000])
def test_routing_in_batches_sends_what_the_replay_sends(batch):
    """Also with a restarted router per batch: the counters of the day are in Redis."""
    redis = fakeredis.FakeRedis(decode_responses=True)
    left = {5: None, 3: 12}
    publish_held(redis, "kyoto", 0, left, 0.05, EDGES)
    time, segment, score, threshold = columns = _traffic(3000)
    sent = [
        ReviewRouter(redis, "kyoto").select(*(c[i : i + batch] for c in columns))[0]
        for i in range(0, 3000, batch)
    ]
    part = segment * 3 + (score >= 0.4 * threshold).astype(int) + (score >= threshold)
    first = time < DAY_MS
    expected = select_for_review(part[first], left, 0.05)
    np.testing.assert_array_equal(np.concatenate(sent)[first], expected)
    # the probe of part 3 is limited over all days, but the counter starts again with each day
    assert 0 < np.concatenate(sent)[~first].sum() <= 0.05 * (~first).sum()
    counts = redis.hgetall(DAY_KEY.format(dataset="kyoto", day=0))
    assert int(counts["events"]) == first.sum() and int(counts["reviews"]) == expected.sum()


def test_without_a_hold_nothing_is_sent_but_the_day_is_counted():
    redis = fakeredis.FakeRedis(decode_responses=True)
    router = ReviewRouter(redis, "kyoto")
    columns = _traffic(500)
    assert not router.select(*columns)[0].any()
    publish_held(redis, "kyoto", 1, {}, 0.05, EDGES)
    assert not router.select(*columns)[0].any()
    day = redis.hgetall(DAY_KEY.format(dataset="kyoto", day=0))
    assert int(day["events"]) == 2 * (columns[0] < DAY_MS).sum() and "reviews" not in day
    publish_held(redis, "kyoto", 2, {5: None}, 0.05, EDGES)
    # events before the hold count towards the cap of the day
    assert router.select(*columns)[0].any()
    assert json.loads(redis.get(HELD_KEY.format(dataset="kyoto")))


@pytest.mark.parametrize("batch", [1, 37, 5000])
def test_held_parts_and_unusual_events_share_the_cap_of_the_day(batch):
    """Also with a restarted router per batch, and before the strategy has published anything."""
    columns = _traffic(3000, seed=1)
    time, segment, score, threshold = columns
    unusual = np.random.default_rng(2).random(3000) < 0.04
    part = segment * 3 + (score >= 0.4 * threshold).astype(int) + (score >= threshold)
    first = time < DAY_MS
    for left in ({5: 40}, {}):
        redis = fakeredis.FakeRedis(decode_responses=True)
        if left:
            publish_held(redis, "kyoto", 0, left, 0.05, EDGES)
        routed = []
        for i in range(0, 3000, batch):
            events = (column[i : i + batch] for column in (*columns, unusual))
            routed.append(ReviewRouter(redis, "kyoto", 0.05).select(*events))
        review, held = (np.concatenate(column) for column in zip(*routed, strict=True))
        expected = select_for_review(part[first], left, 0.05, single=unusual[first])
        np.testing.assert_array_equal(review[first], expected)
        by_hold = sent_by_holds(part[first], expected, left)
        np.testing.assert_array_equal(held[first], by_hold)
        assert (review & ~held).any() and (held.any() == bool(left))
        assert review[first].sum() <= 0.05 * first.sum()


def test_without_a_review_queue_no_unusual_event_waits_for_a_person():
    redis = fakeredis.FakeRedis(decode_responses=True)
    review, held = ReviewRouter(redis, "kyoto").select(*_traffic(500), np.ones(500, dtype=bool))
    assert not review.any() and not held.any()
