"""Tests for the review API: access, questions, answers, decisions, and the status."""

import json
import runpy
import sys

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisDownError
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from driftguard.common.clock import DAY_MS
from driftguard.common.settings import REPO_ROOT, Settings, get_settings
from driftguard.decisions.api import create_app
from driftguard.decisions.live import LiveLog
from driftguard.decisions.tables import migrate
from driftguard.recovery.held import DAY_KEY
from driftguard.recovery.parts import HELD_PART, NEAR_THRESHOLD
from tests.unit.test_decision_writer import SEGMENTS, _label, _prediction

pytestmark = pytest.mark.unit
TOKEN = "a-long-review-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
BODY = {"verdict": "normal", "question": 1, "reviewer": "ana"}


def details(count, source):
    """What the consumer sends along for a reviewer."""
    return json.dumps({"values": {"count": count}, "hosts": {"source": source}})


def near(number, **changes):
    """An event of the group that the fifth one opened."""
    event = {"review": True, "review_reason": NEAR_THRESHOLD, "decision": 0, "score": 0.3}
    event |= {"review_group": "e5", "review_threshold": 0.2, "segment": "udp/dns"}
    return _prediction(number, 200 + number, **event | changes)


@pytest.fixture
def log():
    """Three held events, one that the model decided, and a group of three."""
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    migrate(engine)
    log = LiveLog(engine, "kyoto", SEGMENTS)
    held = [_prediction(i, 100 - i, review=True, segment="udp/dns") for i in (1, 2, 3)]
    group = [near(5, review_details=details(2, "a")), near(6, review_details=details(9, "b"))]
    log.store([*held, _prediction(4, 200), *group, near(7)], [_label(4, 0)], {})
    return log


@pytest.fixture
def redis():
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def client(log, redis):
    settings = Settings(_env_file=None, ADMIN_TOKEN=TOKEN, DATASET="kyoto")
    with TestClient(create_app(settings, log.engine, redis), headers=AUTH) as client:
        yield client


# ----- access -----


def test_every_endpoint_about_traffic_needs_the_token(client):
    open_paths = {"/healthz", "/readyz", "/metrics"}
    paths = {path: list(methods) for path, methods in client.app.openapi()["paths"].items()}
    assert open_paths < set(paths) and len(paths) == 10
    for path, (method,) in paths.items():
        url = path.format(group_id="e1", event_id="e1")
        body = {"json": BODY} if method == "post" else {}
        for headers in ({"Authorization": ""}, {"Authorization": "Bearer something-else"}):
            status = client.request(method, url, headers=headers, **body).status_code
            assert status == (200 if path in open_paths else 401), path


def test_the_web_page_can_take_its_types_from_every_endpoint(client):
    schema = client.app.openapi()
    for path, methods in schema["paths"].items():
        for method in methods.values():
            answer = method["responses"]["200"]["content"]["application/json"]["schema"]
            assert "$ref" in answer or path in {"/healthz", "/readyz", "/metrics"}, path


# ----- questions and answers -----


def test_a_reviewer_answers_through_the_api(client):
    listed = client.get("/groups", params={"limit": 2}).json()
    assert listed["waiting"] == 4 and [g["id"] for g in listed["groups"]] == ["e3", "e2"]
    held = listed["groups"][0]
    assert (held["model_decision"], held["reason"]) == ("attack", HELD_PART)
    assert client.post("/groups/e3/answer", json=BODY).json() == {"decided": 1}
    done = client.get("/decisions/e3").json()
    assert (done["decision"], done["decided_by"], done["reviewer"]) == ("normal", "reviewer", "ana")
    assert client.post("/groups/e3/answer", json=BODY).status_code == 409
    for unknown in ("/groups/e4/answer", "/groups/none/answer"):
        assert client.post(unknown, json=BODY).status_code == 404
    assert (
        client.get("/groups/none").status_code == client.get("/decisions/none").status_code == 404
    )
    wrong = ({"verdict": "maybe"}, {"reviewer": ""}, {"question": 0}, {"question": None})
    for change in wrong:
        assert client.post("/groups/e2/answer", json=BODY | change).status_code == 422
    assert client.get("/groups", params={"limit": 501}).status_code == 422
    assert "driftguard_reviews_answered_total" in client.get("/metrics").text


def test_an_answer_is_refused_once_the_group_has_asked_again(client, log):
    log.store([near(8, review_question=2)], [], {})
    refused = client.post("/groups/e5/answer", json=BODY)
    assert refused.status_code == 409 and "asked again" in refused.json()["detail"]
    newer = {**BODY, "question": 2, "verdict": "attack"}
    assert client.post("/groups/e5/answer", json=newer).json() == {"decided": 4}


def test_an_answer_is_changed_only_on_purpose(client):
    client.post("/groups/e5/answer", json=BODY)
    other = {**BODY, "verdict": "attack", "reviewer": "ben"}
    assert client.post("/groups/e5/answer", json=other).status_code == 409
    changed = client.post("/groups/e5/answer", json={**other, "change": True})
    assert changed.json() == {"decided": 3}
    assert client.get("/decisions/e6").json()["decision"] == "attack"
    answers = client.get("/groups/e5").json()["answers"]
    assert [(a["verdict"], a["reviewer"]) for a in answers] == [
        ("normal", "ana"),
        ("attack", "ben"),
    ]


def test_a_reviewer_can_leave_the_decision_to_the_model(client):
    client.post("/groups/e5/answer", json={**BODY, "verdict": "unsure"})
    outcome = client.get("/decisions/e5").json()
    assert (outcome["decision"], outcome["decided_by"]) == ("normal", "model")
    assert outcome["reviewer"] == "ana"
    assert client.get("/groups/e5").json()["answers"][0]["verdict"] == "unsure"


def _state(**changes):
    model = {"version": "1", "threshold": 0.8, "recall": 0.9}
    keeper = {"model": model, "since_ms": 5, "trial": None, "probation": None}
    state = {"strategy": "error_triggered", "now_ms": DAY_MS, "keeper": keeper}
    state["hold"] = {"holds": [{"part": 5, "since_ms": 7, "reason": "surge", "o_sure": True}]}
    return state | {"about": {"review_threshold": 0.2, "usual": {"count": [0, 4]}}} | changes


def test_a_group_is_shown_next_to_normal_traffic_and_what_the_system_did(client, log):
    surge = {"kind": "hold", "reason": "surge", "evidence": {"part": "udp/dns, alarm"}}
    other = {"kind": "hold", "reason": "surge", "evidence": {"part": "tcp/smtp, alarm"}}
    log.save_step(-DAY_MS, _state(), [surge, other])
    log.save_step(DAY_MS, _state(), [{"kind": "retrain", "reason": "misses", "evidence": {}}])
    group = client.get("/groups/e5").json()
    assert group["common"] == [
        {"name": "count", "low": 2, "high": 9, "usual_low": 0, "usual_high": 4}
    ]
    assert group["hosts"] == {"source": 2} and group["review_threshold"] == 0.2
    assert [example["event_id"] for example in group["examples"]] == ["e7", "e5", "e6"]
    # what began before the group is shown only if it is about the same traffic
    kinds = [(action["kind"], action["evidence"].get("part")) for action in group["actions"]]
    assert kinds == [("hold", "udp/dns, alarm"), ("retrain", None)]
    # another model has other usual values, and they are not stored
    newer = _state()
    newer["keeper"]["model"]["version"] = "2"
    log.save_step(2 * DAY_MS, newer)
    assert client.get("/groups/e5").json()["common"][0]["usual_high"] is None


# ----- decisions -----


def test_another_system_follows_the_decisions(client):
    first = client.get("/decisions", params={"limit": 4}).json()
    rest = client.get("/decisions", params={"after": first["next"]}).json()
    seen = [(o["event_id"], o["decided_by"]) for o in first["decisions"] + rest["decisions"]]
    assert dict(seen) == {**dict.fromkeys(("e1", "e2", "e3", "e5", "e6", "e7"), "in review")} | {
        "e4": "model"
    }
    client.post("/groups/e5/answer", json=BODY)
    newest = client.get("/decisions", params={"after": rest["next"]}).json()
    assert [(o["event_id"], o["decision"]) for o in newest["decisions"]] == [
        ("e5", "normal"),
        ("e6", "normal"),
        ("e7", "normal"),
    ]
    again = client.get("/decisions", params={"after": newest["next"]}).json()
    assert again["decisions"] == [] and again["next"] == newest["next"]
    for unknown in ("yesterday", f"{10**18}.e1"):
        assert client.get("/decisions", params={"after": unknown}).status_code == 422


# ----- status -----


def test_the_status_says_what_serves_how_good_it_is_and_what_waits(client, log, redis):
    empty = client.get("/status").json()
    assert empty["model"] is empty["trial"] is empty["strategy"] is empty["judged_ms"] is None
    assert empty["held"] == empty["drift"] == []
    rate = {"value": 0.01, "low": 0.0, "high": 0.02, "n": 100, "limit": 0.03}
    state = _state(errors={"false_alarms": rate})
    state["keeper"]["probation"] = {"candidate": {"version": "0"}, "since_ms": 6}
    log.save_step(DAY_MS, state)
    log.store([], [], {("decisions", 0): 5 * DAY_MS + 1})
    event = {"window_id": "w1", "detected_at": 3, "severity": "HIGH", "signals": {"psi": 0.4}}
    for _ in range(2):  # the topic may deliver it twice
        log.add_drift_event(event)
    redis.hset(DAY_KEY.format(dataset="kyoto", day=5), mapping={"events": 1000, "reviews": 20})
    status = client.get("/status").json()
    assert status["model"] == {
        "version": "1",
        "since_ms": 5,
        "threshold": 0.8,
        "review_threshold": 0.2,
        "recall": 0.9,
    }
    assert status["trial"] == {"version": "0", "kind": "probation", "since_ms": 6}
    assert status["held"] == [
        {"part": "icmp/dns, alarm", "since_ms": 7, "reason": "surge", "confirmed": True}
    ]
    assert status["errors"] == {"false_alarms": rate, "missed": None}
    assert status["drift"] == [event]
    assert (status["newest_event_ms"], status["judged_ms"]) == (5 * DAY_MS + 1, DAY_MS)
    assert status["questions"] == {"waiting": 4, "asked": 20, "room": 30}
    # two consumers can go over the cap by one batch
    redis.hset(DAY_KEY.format(dataset="kyoto", day=5), "reviews", 60)
    assert client.get("/status").json()["questions"] == {"waiting": 4, "asked": 60, "room": 0}


def test_a_source_with_groups_reports_its_room_in_questions(log, redis):
    log.store([], [], {("decisions", 0): 7})
    redis.hset(DAY_KEY.format(dataset="cicids2017", day=0), mapping={"events": 9, "questions": 8})
    settings = Settings(_env_file=None, ADMIN_TOKEN=TOKEN, DATASET="cicids2017")
    with TestClient(create_app(settings, log.engine, redis), headers=AUTH) as client:
        questions = client.get("/status").json()["questions"]
    assert questions == {"waiting": 0, "asked": 8, "room": 42}


def test_the_status_does_not_need_the_counters(client, redis, monkeypatch):
    def down(*args):
        raise RedisDownError("down")

    monkeypatch.setattr(redis, "hgetall", down)
    questions = client.get("/status").json()["questions"]
    assert questions == {"waiting": 4, "asked": None, "room": None}


def test_the_review_api_is_not_ready_without_its_tables():
    empty = create_engine("sqlite://", poolclass=StaticPool)
    settings = Settings(_env_file=None, ADMIN_TOKEN=TOKEN, DATASET="kyoto")
    with TestClient(create_app(settings, empty, fakeredis.FakeRedis())) as client:
        assert client.get("/readyz").status_code == 503
        assert client.get("/healthz").status_code == 200


# ----- command line -----


def test_the_command_line_lists_questions_and_answers_them(client, log, monkeypatch, capsys):
    settings = Settings(_env_file=None, ADMIN_TOKEN=TOKEN, DATASET="kyoto")
    get_settings.cache_clear()
    monkeypatch.setattr("driftguard.common.settings.get_settings", lambda: settings)
    monkeypatch.setattr(httpx, "Client", lambda **options: client)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["review.py", *args])
        with pytest.raises(SystemExit) as end:
            runpy.run_path(str(REPO_ROOT / "scripts" / "review.py"), run_name="__main__")
        # the services log to the same place
        return end.value.code, capsys.readouterr().out.splitlines()

    code, text = run()
    assert code == 0 and "4 questions of kyoto wait for a review" in text
    assert any(line.startswith("e5  question 1 ") and "3 of 3 events" in line for line in text)
    log.store([near(8, review_question=2)], [], {})
    code, text = run("e5", "attack")
    assert code == 1 and "asked again" in text[-1]
    code, text = run("e5", "attack", "--question", "2")
    assert (code, text[-1]) == (0, "4 events are decided: attack")
    code, text = run("e5", "normal", "--question", "2")
    assert code == 1 and "has its answer already" in text[-1]
    assert run("e5", "normal", "--question", "2", "--change")[0] == 0
