"""Writing a rule, running it over past traffic, and reading it back, all through the API."""

import json
import threading

import fakeredis
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from driftguard.common.clock import DAY_MS
from driftguard.common.settings import Settings
from driftguard.data.registry import feature_names
from driftguard.decisions import accounts
from driftguard.decisions.accounts import REVIEWER, VIEWER, Accounts
from driftguard.decisions.api import create_app
from driftguard.decisions.live import LiveLog
from driftguard.decisions.tables import migrate
from driftguard.features.offline import OfflineStore
from driftguard.rules.record import RuleRecords
from tests.unit.test_decision_writer import SEGMENTS, _label, _prediction
from tests.unit.test_review_api import PASSWORD, TOKEN

pytestmark = pytest.mark.unit
DATASET, NOON = "kyoto", 17_000 * DAY_MS + DAY_MS // 2
# udp traffic with many connections is an attack
SCAN = {
    "conditions": [
        {"input": "protocol", "test": "=", "value": 2},
        {"input": "count", "test": ">=", "value": 50},
    ],
    "decision": "attack",
}


@pytest.fixture
def log(monkeypatch):
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    migrate(engine)
    monkeypatch.setitem(accounts.COST, "n", 2**4)
    people = Accounts(engine)
    for name, role in (("ana", REVIEWER), ("ben", REVIEWER), ("vic", VIEWER)):
        people.put(name, role, PASSWORD, 0)
    return LiveLog(engine, DATASET, SEGMENTS)


@pytest.fixture
def app(log, tmp_path):
    settings = Settings(_env_file=None, ADMIN_TOKEN=TOKEN, DATASET=DATASET, OFFLINE_DIR=tmp_path)
    return create_app(settings, log.engine, fakeredis.FakeRedis(decode_responses=True))


@pytest.fixture
def signed_in(app):
    """A browser per person."""

    def browser(name):
        client = TestClient(app)
        client.post("/session", json={"name": name, "password": PASSWORD}).raise_for_status()
        return client

    return browser


@pytest.fixture
def traffic(log, tmp_path):
    """Three events a day on two days: an attack that the model misses, a scan, and normal ones."""
    rows, predictions = [], []
    for number in range(6):
        at_ms = NOON + (number // 3) * DAY_MS + number
        count = (90, 90, 5)[number % 3]
        rows.append({name: 0.0 for name in feature_names(DATASET)})
        rows[-1] |= {"event_id": f"e{number}", "protocol": 2.0, "count": count, "at": at_ms}
        predictions.append(_prediction(number, at_ms, decision=int(number % 3 == 1)))
    frame = pd.DataFrame(rows)
    frame["event_timestamp"] = pd.to_datetime(frame.pop("at"), unit="ms", utc=True)
    OfflineStore(tmp_path).append(DATASET, "flow_features", frame)
    log.store(predictions, [_label(0, 1), _label(1, 1), _label(3, 0)], {("decisions", 0): NOON})
    log.store([], [], {("decisions", 0): NOON + DAY_MS + 5})


def test_a_reviewer_sees_what_a_rule_would_have_done(traffic, signed_in):
    ana = signed_in("ana")
    record = ana.post("/rules/past", json={**SCAN, "days": 2}).raise_for_status().json()
    assert record["total"]["events"] == 6 and len(record["days"]) == 2
    assert record["total"]["changed"] == {"hits": 2, "right": 1, "wrong": 1, "unknown": 0}
    assert record["total"]["same"] == {"hits": 2, "right": 1, "wrong": 0, "unknown": 1}
    (mistake,) = record["examples"]
    assert mistake["event_id"] == "e3" and mistake["values"]["count"] == 90
    assert (mistake["model_decision"], mistake["truth"]) == ("normal", "normal")
    # only the newest day
    record = ana.post("/rules/past", json={**SCAN, "days": 1}).raise_for_status().json()
    assert record["total"]["events"] == 3


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"days": 29}, "at most 28 days"),
        ({"conditions": [{"input": "src_ip", "test": "=", "value": 1}]}, "no input 'src_ip'"),
    ],
)
def test_a_run_that_makes_no_sense_is_refused(traffic, signed_in, changes, message):
    refused = signed_in("ana").post("/rules/past", json={**SCAN, **changes})
    assert refused.status_code == 422 and message in refused.json()["detail"]


def test_one_rule_at_a_time_runs_over_past_traffic(traffic, signed_in, monkeypatch):
    started, go_on, past = threading.Event(), threading.Event(), RuleRecords.past

    def slow(*args):
        started.set()
        go_on.wait(10)
        return past(*args)

    monkeypatch.setattr(RuleRecords, "past", slow)
    ana, ben, answers = signed_in("ana"), signed_in("ben"), []
    run = threading.Thread(target=lambda: answers.append(ana.post("/rules/past", json=SCAN)))
    run.start()
    assert started.wait(10)
    assert ben.post("/rules/past", json=SCAN).status_code == 409
    go_on.set()
    run.join()
    assert answers[0].is_success and ben.post("/rules/past", json=SCAN).is_success


def test_a_rule_is_kept_as_a_draft_and_an_edit_as_a_new_version(traffic, signed_in):
    ana, ben = signed_in("ana"), signed_in("ben")
    first = ana.post("/rules", json={**SCAN, "name": "udp scan"}).raise_for_status().json()
    assert first["rule"] == 1 and [v["version"] for v in first["versions"]] == [1]
    (version,) = first["versions"]
    assert version["conditions"] == SCAN["conditions"] and version["decision"] == "attack"
    assert (version["state"], version["share"]) == ("draft", 0.0)
    assert version["written_ms"] == NOON + DAY_MS + 5  # everything before that could be seen
    wider = {**SCAN, "conditions": SCAN["conditions"][1:], "name": "scan", "rule": 1}
    second = ben.post("/rules", json=wider).raise_for_status().json()
    assert [v["name"] for v in second["versions"]] == ["udp scan", "scan"]
    assert [(c["version"], c["person"]) for c in second["changes"]] == [(1, "ana"), (2, "ben")]
    listed = signed_in("vic").get("/rules").raise_for_status().json()
    assert listed["rules"] == [{"rule": 1, "versions": second["versions"]}]
    assert ben.get("/rules/1").json() == second
    assert ben.get("/rules/7").status_code == 404
    assert ben.post("/rules", json={**wider, "rule": 7}).status_code == 404


def test_a_viewer_and_a_script_without_a_name_write_no_rule(app, traffic, signed_in):
    vic, body = signed_in("vic"), {**SCAN, "name": "udp scan"}
    assert vic.post("/rules", json=body).status_code == 403
    assert vic.post("/rules/past", json=SCAN).status_code == 403
    script = TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"})
    assert script.post("/rules", json=body).status_code == 422
    assert script.post("/rules", json={**body, "reviewer": "ana"}).is_success


def test_nothing_can_be_tested_before_the_first_event(signed_in):
    ana = signed_in("ana")
    assert ana.post("/rules/past", json=SCAN).status_code == 409
    assert ana.post("/rules", json={**SCAN, "name": "udp scan"}).status_code == 409


def test_the_writer_sees_what_a_condition_can_read(log, signed_in):
    log.save_step(0, {"about": {"usual": {"count": [1.0, 40.0]}}})
    options = signed_in("vic").get("/rules/options").raise_for_status().json()
    offered = {option.pop("name"): option for option in options["inputs"]}
    assert list(offered) == feature_names(DATASET)
    assert offered["count"] == {"usual_low": 1.0, "usual_high": 40.0, "named": {}}
    assert offered["protocol"]["named"] == {"icmp": 0.0, "tcp": 1.0, "udp": 2.0}
    assert (options["past_days"], options["most_past_days"]) == (7, 28)
    assert "src_ip" not in json.dumps(options)
