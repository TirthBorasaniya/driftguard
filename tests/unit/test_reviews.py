"""Tests for the review queue, its API, and the routing of held traffic while it is scored."""

import json
from dataclasses import fields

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
from driftguard.novelty.detector import COMBINATION
from driftguard.recovery.held import (
    DAY_KEY,
    HELD_KEY,
    QuestionRouter,
    ReviewRouter,
    Scored,
    publish_held,
    review_router,
)
from driftguard.recovery.parts import (
    HELD_PART,
    NEAR_THRESHOLD,
    select_for_review,
    sent_by_holds,
)
from driftguard.recovery.questions import Day, Place, Questions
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


# ----- questions about groups while scoring -----

CONFIG = {
    "columns": ["bytes"],
    "range_factor": 4,
    "pause_minutes": 60,
    "ask_again_at": 10,
    "at_start": 5,
    "per_event": 0.01,
}
RULE = Questions(CONFIG)


def _batch(n, seed=0, first=0):
    """Two days of events of two segments and three sizes; a third of them pass narrowly."""
    rng = np.random.default_rng(seed)
    time, segment, score, threshold = _traffic(n, seed)
    near = (score >= 0.2) & (score < threshold)
    return Scored(
        event_id=[f"e{first + i}" for i in range(n)],
        event_time=time,
        segment=segment,
        score=score,
        threshold=threshold,
        decision=(score >= threshold).astype(int).tolist(),
        model_version=["1"] * n,
        reason=[NEAR_THRESHOLD if one else None for one in near],
        inputs=rng.choice([10.0, 100.0, 1000.0], n)[:, None],
        names=["bytes"],
    )


def _part(batch, index):
    """Some events of a batch as a batch of their own."""
    columns = {}
    for field in fields(batch):
        values = getattr(batch, field.name)
        o_list = isinstance(values, list) and field.name != "names"
        columns[field.name] = [values[i] for i in index] if o_list else values
        if isinstance(values, np.ndarray):
            columns[field.name] = values[index]
    return Scored(**columns)


@pytest.mark.parametrize("size", [1, 37, 5000])
def test_batches_ask_what_the_rule_asks_about_the_whole_stream(size):
    """Also with a new router for every batch: groups and counters are in Redis."""
    redis, batch = fakeredis.FakeRedis(decode_responses=True), _batch(3000)
    routed = []
    for start in range(0, 3000, size):
        router = QuestionRouter(redis, "cicids2017", RULE)
        routed += router.route(_part(batch, np.arange(start, min(start + size, 3000))))
    groups, days, expected = {}, {0: Day(), 1: Day()}, []
    for i in range(3000):
        day = days[int(batch.event_time[i]) // DAY_MS]
        day.events += 1
        place = None
        if batch.reason[i] is not None:
            key = batch.segment[i], batch.inputs[i, 0]
            at_ms = int(batch.event_time[i])
            place = RULE.place(key, batch.event_id[i], at_ms, day.events, day, groups)
        expected.append(place)
    assert [review.place if review else None for review in routed] == expected
    counts = redis.hgetall(DAY_KEY.format(dataset="cicids2017", day=0))
    assert (int(counts["events"]), int(counts["questions"])) == (days[0].events, days[0].questions)
    assert 5 < days[0].questions <= 5 + 0.01 * days[0].events


@pytest.mark.parametrize(
    ("column", "other"),
    [
        ("reason", COMBINATION),
        ("model_version", "2"),
        ("decision", 1),
        ("segment", 1),
        ("inputs", 1000.0),
    ],
)
def test_an_event_that_differs_in_one_respect_is_a_question_of_its_own(column, other):
    batch = Scored(
        event_id=["a", "b", "c"],
        event_time=np.arange(3),
        segment=np.zeros(3, dtype=np.int64),
        score=np.full(3, 0.3),
        threshold=np.full(3, 0.5),
        decision=[0] * 3,
        model_version=["1"] * 3,
        reason=[NEAR_THRESHOLD] * 3,
        inputs=np.full((3, 1), 10.0),
        names=["bytes"],
    )
    getattr(batch, column)[1] = other
    redis = fakeredis.FakeRedis(decode_responses=True)
    reviews = QuestionRouter(redis, "cicids2017", RULE).route(batch)
    assert [review.place.group for review in reviews] == ["a", "b", "a"]


def test_a_hold_asks_first_and_only_up_to_its_limit():
    redis = fakeredis.FakeRedis(decode_responses=True)
    batch = _batch(400)
    batch = _part(batch, np.flatnonzero(batch.event_time < DAY_MS))
    part = batch.segment * 3 + (batch.score >= 0.2).astype(int) + (batch.score >= 0.5)
    publish_held(redis, "cicids2017", 0, {1: 7, 5: None}, 0.05, EDGES)
    generous = Questions({**CONFIG, "at_start": 1000})
    reviews = []
    for index in np.array_split(np.arange(len(part)), 9):
        reviews += QuestionRouter(redis, "cicids2017", generous).route(_part(batch, index))
    held = [i for i, review in enumerate(reviews) if review and review.reason == HELD_PART]
    probe = [i for i in held if part[i] == 1]
    # the probe takes the first events of its part; the later ones still wait for their own reason
    assert probe == np.flatnonzero(part == 1)[:7].tolist()
    assert all(reviews[i].reason == NEAR_THRESHOLD for i in np.flatnonzero(part == 1)[7:])
    # a confirmed hold has no limit, and its alarms go to review as well
    assert [i for i in held if part[i] == 5] == np.flatnonzero(part == 5).tolist()
    assert not any(reviews[i] for i in np.flatnonzero(part == 2))
    # groups never mix what a hold asks for with single events
    reason_of = {}
    for review in filter(None, reviews):
        assert reason_of.setdefault(review.place.group, review.reason) == review.reason


def test_two_consumers_that_meet_a_new_group_open_it_once(monkeypatch):
    """The other consumer routes between the reads and the writes of this one."""
    redis = fakeredis.FakeRedis(decode_responses=True)
    ours, theirs = _batch(40, seed=1), _batch(40, seed=1, first=100)
    routers = [QuestionRouter(redis, "cicids2017", RULE) for _ in range(2)]
    place, meanwhile = RULE.place, []

    def interrupted(*args):
        if not meanwhile:
            meanwhile.append(None)
            meanwhile[:] = routers[1].route(theirs)
        return place(*args)

    monkeypatch.setattr(RULE, "place", interrupted)
    reviews = routers[0].route(ours)
    names = {review.place.group for review in filter(None, [*reviews, *meanwhile])}
    # the first events of the other consumer name the groups, and ours have joined them
    assert names and all(int(name[1:]) >= 100 for name in names)
    counts = redis.hgetall(DAY_KEY.format(dataset="cicids2017", day=0))
    assert int(counts["events"]) == 2 * (ours.event_time < DAY_MS).sum()


def test_without_a_review_queue_no_single_event_asks_anything():
    redis = fakeredis.FakeRedis(decode_responses=True)
    router = QuestionRouter(redis, "cicids2017", RULE, o_single=False)
    assert not any(router.route(_batch(500)))
    assert int(redis.hget(DAY_KEY.format(dataset="cicids2017", day=0), "events")) > 0


def test_a_source_without_groups_asks_about_every_event_by_itself():
    redis = fakeredis.FakeRedis(decode_responses=True)
    assert isinstance(review_router(redis, "cicids2017", 0.05), QuestionRouter)
    router = review_router(redis, "kyoto", 0.05)
    assert isinstance(router, ReviewRouter)
    reviews = router.route(_batch(500))
    waits = {i: review for i, review in enumerate(reviews) if review}
    assert waits and all(r.place == Place(f"e{i}") for i, r in waits.items())
    assert {review.reason for review in waits.values()} == {NEAR_THRESHOLD}
