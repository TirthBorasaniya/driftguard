"""Tests for the review API: access, sessions, questions, answers, decisions, and the status."""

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
from driftguard.decisions import accounts
from driftguard.decisions.accounts import MOST_ATTEMPTS, REVIEWER, VIEWER, Accounts
from driftguard.decisions.api import COOKIE, create_app
from driftguard.decisions.live import LiveLog
from driftguard.decisions.tables import migrate
from driftguard.recovery.held import DAY_KEY
from driftguard.recovery.parts import HELD_PART, NEAR_THRESHOLD
from tests.unit.test_decision_writer import SEGMENTS, _label, _prediction

pytestmark = pytest.mark.unit
TOKEN = "a-long-review-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
BODY = {"verdict": "normal", "question": 1, "reviewer": "ana"}
PASSWORD = "correct horse battery"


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


@pytest.fixture(autouse=True)
def people(log, monkeypatch):
    """A reviewer and a viewer; their passwords are hashed with little work."""
    monkeypatch.setitem(accounts.COST, "n", 2**4)
    people = Accounts(log.engine)
    people.put("ana", REVIEWER, PASSWORD, 0)
    people.put("vic", VIEWER, PASSWORD, 0)
    return people


@pytest.fixture
def client(log, redis):
    """A script with the admin token."""
    settings = Settings(_env_file=None, ADMIN_TOKEN=TOKEN, DATASET="kyoto")
    with TestClient(create_app(settings, log.engine, redis), headers=AUTH) as client:
        yield client


@pytest.fixture
def browser(client):
    """The page in a browser, where nobody has signed in yet."""
    with TestClient(client.app) as browser:
        yield browser


def sign_in(browser, name="ana", password=PASSWORD):
    return browser.post("/session", json={"name": name, "password": password})


# ----- access -----


def test_every_endpoint_about_traffic_needs_the_token_or_a_session(client, browser):
    open_paths = {"/healthz", "/readyz", "/metrics", "/session"}
    paths = {path: list(methods) for path, methods in client.app.openapi()["paths"].items()}
    assert open_paths < set(paths) and len(paths) == 16
    protected = [(path, method) for path, methods in paths.items() for method in methods]
    for path, method in [found for found in protected if found[0] not in open_paths]:
        url = path.format(group_id="e1", event_id="e1", number=1, version=1)
        body = {"json": BODY} if method == "post" else {}
        for headers in ({"Authorization": ""}, {"Authorization": "Bearer something-else"}):
            assert client.request(method, url, headers=headers, **body).status_code == 401, path
        assert browser.request(method, url, **body).status_code == 401, path
        browser.cookies.set(COOKIE, "a-token-that-nobody-has")
        assert browser.request(method, url, **body).status_code == 401, path
    assert {browser.get(path).status_code for path in open_paths - {"/session"}} == {200}


def test_the_web_page_can_take_its_types_from_every_endpoint(client):
    schema = client.app.openapi()
    for path, methods in schema["paths"].items():
        for method in methods.values():
            if "204" in method["responses"]:
                continue
            answer = method["responses"]["200"]["content"]["application/json"]["schema"]
            assert "$ref" in answer or path in {"/healthz", "/readyz", "/metrics"}, path


def test_no_response_can_be_framed_or_cached(client):
    for path in ("/session", "/groups", "/groups/none", "/nothing"):
        headers = client.get(path).headers
        assert "frame-ancestors 'none'" in headers["content-security-policy"]
        assert headers["cache-control"] == "no-store"
        assert headers["x-content-type-options"] == "nosniff"
    # these pages would load scripts from another server
    assert client.get("/docs").status_code == client.get("/redoc").status_code == 404


def test_the_review_screen_is_served_next_to_the_api(log, redis, tmp_path):
    settings = Settings(_env_file=None, ADMIN_TOKEN=TOKEN, DATASET="kyoto")
    with TestClient(create_app(settings, log.engine, redis, tmp_path / "none")) as browser:
        assert browser.get("/").status_code == 404  # nobody has built the page
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<title>review</title>")
    (tmp_path / "assets" / "index-1a2b.js").write_text("let page;")
    with TestClient(create_app(settings, log.engine, redis, tmp_path)) as browser:
        page, script = browser.get("/"), browser.get("/assets/index-1a2b.js")
        assert page.status_code == script.status_code == 200 and "review" in page.text
        assert page.headers["cache-control"] == "no-store"
        assert "default-src 'self'" in page.headers["content-security-policy"]
        assert "immutable" in script.headers["cache-control"]
        assert browser.get("/groups").json() == {"detail": "sign in first"}
        for missing in ("/assets/none.js", "/..%2f..%2fpyproject.toml"):
            assert browser.get(missing).status_code == 404


def test_the_types_of_the_page_are_those_of_the_api(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["generate_api_types.py", "--check"])
    script = REPO_ROOT / "scripts" / "generate_api_types.py"
    with pytest.raises(SystemExit) as end:
        runpy.run_path(str(script), run_name="__main__")
    assert end.value.code == 0, capsys.readouterr().out
    type_of = runpy.run_path(str(script))["type_of"]
    assert type_of({"type": "array", "items": {"anyOf": [{"type": "null"}, {"enum": ["a"]}]}}) == (
        '(null | "a")[]'
    )
    with pytest.raises(ValueError):  # a guess would hide what the page has to handle
        type_of({"allOf": []})


# ----- signing in -----


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_a_session_is_a_cookie_that_no_script_reads_and_no_other_site_sends(client, scheme):
    with TestClient(client.app, base_url=f"{scheme}://testserver") as browser:
        assert browser.get("/session").status_code == 401
        signed_in = sign_in(browser, "Ana")
        flags = {flag.strip().lower() for flag in signed_in.headers["set-cookie"].split(";")}
        assert {"httponly", "samesite=strict", "path=/", "max-age=43200"} <= flags
        assert ("secure" in flags) == (scheme == "https")
        who = browser.get("/session").json()
        assert who == signed_in.json() and (who["name"], who["role"]) == ("ana", REVIEWER)
        assert browser.get("/groups").status_code == 200
        token = browser.cookies[COOKIE]
        assert browser.delete("/session").status_code == 204 and COOKIE not in browser.cookies
        browser.cookies.set(COOKIE, token)  # the session has ended on the server as well
        assert browser.get("/groups").status_code == 401


def test_a_reviewer_answers_under_the_own_name(browser):
    sign_in(browser)
    body = {"verdict": "attack", "question": 1}
    assert browser.post("/groups/e5/answer", json=body | {"reviewer": "ben"}).status_code == 422
    assert browser.post("/groups/e5/answer", json=body).json() == {"decided": 3}
    assert browser.get("/decisions/e5").json()["reviewer"] == "ana"


def test_a_viewer_reads_everything_and_answers_nothing(browser):
    sign_in(browser, "vic")
    for path in ("/groups", "/groups/e5", "/decisions", "/decisions/e5", "/actions", "/status"):
        assert browser.get(path).status_code == 200, path
    refused = browser.post("/groups/e5/answer", json={"verdict": "attack", "question": 1})
    assert refused.status_code == 403 and "only a reviewer" in refused.json()["detail"]
    assert browser.get("/decisions/e5").json()["decided_by"] == "in review"


def test_another_page_of_this_host_cannot_answer_with_the_cookie(browser):
    """Grafana, for example, has the same host and another port."""
    sign_in(browser)
    body = {"verdict": "attack", "question": 1}
    for origin in ("http://testserver:3000", "http://elsewhere.example", "null"):
        refused = browser.post("/groups/e5/answer", json=body, headers={"Origin": origin})
        assert refused.status_code == 403, origin
    own = {"Origin": "http://testserver"}
    assert browser.post("/groups/e5/answer", json=body, headers=own).json() == {"decided": 3}


def test_wrong_passwords_are_refused_and_then_lock_the_name(browser):
    for name in ("ana", "nobody"):
        for _ in range(MOST_ATTEMPTS):
            refused = sign_in(browser, name, "not the password")
            assert (refused.status_code, refused.json()["detail"]) == (
                401,
                "wrong name or password",
            )
        locked = sign_in(browser, name)
        assert locked.status_code == 429 and locked.json()["detail"].endswith("in 15 min")
        assert 800 < int(locked.headers["retry-after"]) <= 900
    assert COOKIE not in browser.cookies
    assert sign_in(browser, "vic").status_code == 200  # the lock is for one name


def test_people_can_sign_in_while_scripts_have_no_sound_token(log, redis):
    settings = Settings(_env_file=None, ADMIN_TOKEN="changeme", DATASET="kyoto")
    with TestClient(create_app(settings, log.engine, redis)) as browser:
        script = {"Authorization": "Bearer changeme"}
        assert browser.get("/groups", headers=script).status_code == 503
        assert sign_in(browser).status_code == 200 and browser.get("/groups").status_code == 200


def test_a_script_has_to_say_who_decided(client):
    body = {"verdict": "normal", "question": 1}
    refused = client.post("/groups/e5/answer", json=body)
    assert refused.status_code == 422 and "who decided" in refused.json()["detail"]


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


@pytest.mark.parametrize(("dataset", "growth"), [("cicids2017", 10), ("kyoto", None)])
def test_a_group_says_when_it_asks_again(log, redis, dataset, growth):
    source = LiveLog(log.engine, dataset, SEGMENTS)
    source.store([near(8, review_group="e8")], [], {})
    settings = Settings(_env_file=None, ADMIN_TOKEN=TOKEN, DATASET=dataset)
    with TestClient(create_app(settings, log.engine, redis), headers=AUTH) as client:
        assert client.get("/groups/e8").json()["asks_again_at"] == growth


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
