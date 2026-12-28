"""Tests for training runs, the shared recipe on served data, and the strategy service's edges."""

import json
import math
import threading
from types import SimpleNamespace

import fakeredis
import numpy as np
import pandas as pd
import pytest
from confluent_kafka import KafkaError, KafkaException
from prometheus_client import REGISTRY
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

from driftguard.common.clock import DAY_MS
from driftguard.common.config import load_config
from driftguard.common.mlflow_client import CHALLENGER, CHAMPION, PREVIOUS, model_name
from driftguard.common.settings import REPO_ROOT
from driftguard.data.registry import dataset_config
from driftguard.decisions.live import LiveLog
from driftguard.decisions.log import LabelledBy
from driftguard.decisions.tables import migrate
from driftguard.features.offline import OfflineStore
from driftguard.orchestrator import main as orchestrator
from driftguard.orchestrator.runs import SUBMIT_ATTEMPTS, Stopped, TrainingRuns
from driftguard.orchestrator.strategy import KINDS, REPLACED, StrategyService, labels_stored
from driftguard.orchestrator.triggers import PAUSE_KEY, SIGNAL_ONLY, TriggerStore, note_drift_event
from driftguard.recovery.controller import PROMOTE, RETRAIN
from driftguard.recovery.hold import SURGE, explain_shift
from driftguard.recovery.segments import Segmenter
from driftguard.serving import admin
from driftguard.training.export import onnx_scores, onnx_session
from driftguard.training.flow import STATUS_REGISTERED, STATUS_REJECTED_DQ
from driftguard.training.recipe import RecipeDeps, load_model, run_recipe, train_recipe
from driftguard.training.validate import ValidationReport
from driftguard.training.window import recent_labelled

from .fakes import FakeRegistry
from .live import DATASET, stream_records
from .streams import FEATURES, TREES, kyoto_like
from .test_live_strategy import evaluation, live  # noqa: F401

pytestmark = pytest.mark.unit
NAME = model_name(DATASET)
DAY = 14_000 * DAY_MS


# ----- training runs -----


class Prefect:
    """Submits fail `failures` times; a run then goes through these states."""

    def __init__(self, *states, failures=0, result=None):
        self.states, self.failures, self.result = list(states), failures, result
        self.submitted, self.stop = [], threading.Event()
        self.registry, self.redis = FakeRegistry(), fakeredis.FakeRedis(decode_responses=True)

    def submit(self, parameters, key):
        if self.failures:
            self.failures -= 1
            raise ConnectionError("prefect is down")
        self.submitted.append((parameters, key))
        return "run-1"

    def state_of(self, run_id):
        state = self.states.pop(0) if self.states else "RUNNING"
        if state == "COMPLETED" and self.result == STATUS_REGISTERED:
            self.registry.register(DATASET, {}, {"trigger_id": self.submitted[-1][1]})
        return state

    def runs(self, complete=lambda now_ms: True, **options):
        return TrainingRuns(
            DATASET,
            self.registry,
            self.redis,
            self.submit,
            self.state_of,
            lambda trigger_id: None if self.states else self.result,
            complete,
            self.stop,
            poll_s=0.0,
            **options,
        )


def test_a_run_is_found_again_by_its_day():
    prefect = Prefect("SCHEDULED", None, "RUNNING", "COMPLETED", result=STATUS_REGISTERED)
    assert prefect.runs().train(DAY) == "1"
    parameters, key = prefect.submitted[0]
    assert key == parameters["trigger_id"] == "kyoto-2008-05-01"
    assert parameters["window_end_ms"] == DAY
    assert prefect.runs().train(DAY) == "1" and len(prefect.submitted) == 1


@pytest.mark.parametrize("state", ["FAILED", "CRASHED", "CANCELLED", "COMPLETED"])
def test_a_run_without_a_model_gives_none(state):
    result = STATUS_REJECTED_DQ if state == "COMPLETED" else None
    assert Prefect("RUNNING", state, result=result).runs().train(DAY) is None


def test_a_short_outage_of_prefect_does_not_cost_the_retraining():
    prefect = Prefect("COMPLETED", failures=2, result=STATUS_REGISTERED)
    assert prefect.runs().train(DAY) == "1" and len(prefect.submitted) == 1
    assert Prefect(failures=SUBMIT_ATTEMPTS).runs().train(DAY) is None


def test_a_run_that_hangs_times_out_and_a_stopped_service_gives_up_at_once():
    assert Prefect().runs(timeout_s=0.0).train(DAY) is None
    prefect = Prefect()
    prefect.stop.set()
    with pytest.raises(Stopped):
        prefect.runs().train(DAY)
    prefect = Prefect(failures=1)
    prefect.stop.set()
    with pytest.raises(Stopped):
        prefect.runs().train(DAY)


def test_training_waits_for_the_labels_that_the_strategy_has_seen():
    """The label sink is slower than the log, and the newest traffic is the reason to retrain."""
    prefect = Prefect("COMPLETED", result=STATUS_REGISTERED)
    answers = [False, False, True]

    def complete(now_ms):
        assert now_ms == DAY and prefect.submitted == []
        return answers.pop(0)

    assert prefect.runs(complete).train(DAY) == "1" and answers == []
    late = Prefect("COMPLETED", result=STATUS_REGISTERED)
    assert late.runs(lambda now_ms: False, settle_s=0.0).train(DAY) == "1"
    late = Prefect("COMPLETED", result=STATUS_REGISTERED)
    late.stop.set()
    with pytest.raises(Stopped):
        late.runs(lambda now_ms: False).train(DAY)


def test_the_offline_store_has_every_label_of_the_last_day(tmp_path):
    engine, offline = create_engine(f"sqlite:///{tmp_path / 'log.db'}"), OfflineStore(tmp_path)
    migrate(engine)
    log = LiveLog(engine, DATASET, ["tcp/smtp"])
    times = {"old": DAY - DAY_MS, "first": DAY - DAY_MS + 1, "last": DAY, "next": DAY + 1}
    label = [{"event_id": e, "label": 1, "label_time": ms} for e, ms in times.items()]
    columns = {"model_version": "1", "score": 1.0, "threshold": 0.5, "decision": 1}
    columns |= {"segment": "tcp/smtp", "shadow_version": None, "shadow_score": None}
    columns |= {"unusual": None, "rule_hits": [], "rule_decision": None}
    decided = [{"event_id": e, "event_time": 0, "review": False, **columns} for e in times]
    assert labels_stored(offline, log, DAY)  # nothing is known, so nothing is missing
    log.store(decided, label, {})
    assert log.count_labels(DAY - DAY_MS, DAY) == 2 and not labels_stored(offline, log, DAY)

    def sink(*names):
        frame = pd.DataFrame([row for row in label if row["event_id"] in names])
        frame["label_timestamp"] = pd.to_datetime(frame["label_time"], unit="ms", utc=True)
        offline.append(DATASET, "labels", frame)

    sink("old", "first", "next")
    sink("first")  # the sink can write a label twice
    assert not labels_stored(offline, log, DAY)
    sink("last")
    assert labels_stored(offline, log, DAY)


def test_a_pause_stops_retraining_for_every_strategy():
    prefect = Prefect("COMPLETED", result=STATUS_REGISTERED)
    prefect.redis.set(PAUSE_KEY.format(dataset=DATASET), "operator")
    assert prefect.runs().train(DAY) is None and prefect.submitted == []


def test_drift_events_are_only_recorded_when_labels_decide(tmp_path):
    store = TriggerStore(tmp_path / "o.db")
    outcome = note_drift_event({"dataset": DATASET, "window_id": "2014-08"}, store)
    assert outcome.status == SIGNAL_ONLY and outcome.flow_run_id is None
    assert store.all()[0]["status"] == SIGNAL_ONLY and store.active() == []


def test_a_drift_event_waits_until_the_database_takes_it(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'log.db'}")
    migrate(engine)
    service = object.__new__(orchestrator.OrchestratorService)
    service.log, service._running = LiveLog(engine, DATASET, []), True
    store = service.log.add_drift_event
    failures = [OperationalError("insert", {}, Exception("down"))] * 2

    def flaky(event):
        if failures:
            raise failures.pop()
        store(event)

    monkeypatch.setattr(service.log, "add_drift_event", flaky)
    monkeypatch.setattr(orchestrator, "RETRY_S", 0.0)
    event = {"window_id": "w1", "detected_at": 3, "severity": "LOW", "signals": {"psi": 0.3}}
    service._keep({**event, "dataset": "cicids2017"})
    assert len(failures) == 2  # the event of another source is not ours
    for _ in range(2):  # the topic may deliver it twice
        service._keep({**event, "dataset": DATASET})
    assert not failures and service.log.drift_events() == [{"source": DATASET, **event}]


def test_a_refused_commit_does_not_stop_the_drift_events(tmp_path):
    service, commits = object.__new__(orchestrator.OrchestratorService), []

    def commit(message, asynchronous):
        commits.append(message)
        if len(commits) == 1:  # the group dropped the consumer while it waited for the database
            raise KafkaException(KafkaError(KafkaError.UNKNOWN_MEMBER_ID))
        service.stop()

    message = SimpleNamespace(error=lambda: None, value=lambda: b"")
    service.consumer = SimpleNamespace(poll=lambda _: message, commit=commit, close=lambda: None)
    event = {"dataset": DATASET, "window_id": "w1"}
    service.serde = SimpleNamespace(deserialize=lambda _: event)
    service.strategy, service.log, service._running = "error_triggered", None, True
    service.store, service.config = TriggerStore(tmp_path / "o.db"), {"status_poll_s": math.inf}
    service.run()
    assert len(commits) == len(service.store.all()) == 2


# ----- what reviewers are told about the model -----


def test_the_error_rates_are_those_of_the_serving_model():
    service = object.__new__(StrategyService)
    model = SimpleNamespace(version="2", threshold=0.5, recall=0.9)
    service.keeper = SimpleNamespace(model=model)
    service.policy = {"limits": {"false_alarm_rate": 0.03, "recall_drop": 0.05}}
    label = np.array([0, 0, 0, 0, 1, 1, 0], dtype=np.int8)
    decision = np.array([1, 0, 0, 0, 0, 1, 1], dtype=np.int8)
    n = len(label)
    rows = LabelledBy(
        *(np.arange(n), np.arange(n), np.arange(n), label, np.zeros(n), decision, np.zeros(n)),
        # an older model decided the last event
        model=np.array(["2"] * 6 + ["1"], dtype=object),
        threshold=np.full(n, 0.5),
        shadow_model=np.full(n, None),
        shadow_score=np.full(n, np.nan),
    )
    rates = service._error_rates(rows)
    assert (rates["false_alarms"]["value"], rates["false_alarms"]["n"]) == (0.25, 4)
    assert (rates["missed"]["value"], rates["missed"]["n"]) == (0.5, 2)
    assert rates["false_alarms"]["limit"] == 0.03
    assert rates["missed"]["limit"] == pytest.approx(0.15)
    assert set(service._error_rates(rows.take(label == 0))) == {"false_alarms"}


# ----- recipe on served data -----


@pytest.fixture(scope="module")
def policy():
    config = load_config(REPO_ROOT / "configs" / "recovery_policy.yaml").data
    config["training"] |= {"window_days": 20, "max_rows_per_class": 1500}
    return config


@pytest.fixture(scope="module")
def model_config():
    return load_config(REPO_ROOT / "configs" / "model.yaml").data | {"lightgbm": TREES}


def _store(tmp_path, first="2008-01-01", last="2008-03-01"):
    """Served events and their labels; for the last ten days the other label follows later."""
    arrays, offline = kyoto_like(first, last), OfflineStore(tmp_path)
    n = len(arrays.label)
    frame = pd.DataFrame(arrays.x, columns=FEATURES)
    frame.insert(0, "event_id", [f"e{i:06d}" for i in range(n)])
    frame.insert(1, "event_timestamp", pd.to_datetime(arrays.event_time, unit="ms", utc=True))
    offline.append(DATASET, "flow_features", frame)
    offline.append(DATASET, "flow_features", frame.iloc[:500])
    labels = pd.DataFrame({"event_id": frame["event_id"], "label": arrays.label})
    labels = labels.assign(label_family="", label_time=arrays.event_time + 3_600_000)
    labels["label_timestamp"] = pd.to_datetime(labels["label_time"], unit="ms", utc=True)
    offline.append(DATASET, "labels", labels)
    offline.append(DATASET, "labels", labels.iloc[-2400:].assign(label=1 - labels["label"]))
    return arrays, offline


def test_the_window_holds_the_newest_labels_of_each_class_that_were_known(tmp_path):
    arrays, offline = _store(tmp_path)
    until = int(arrays.event_time[-1]) - 5 * DAY_MS + 1234
    tables = {"flow_features": FEATURES}
    frame = recent_labelled(offline, DATASET, until, 20, 700, tables)
    known = (arrays.event_time > until - 20 * DAY_MS) & (arrays.event_time + 3_600_000 <= until)
    keep = [np.flatnonzero(known & (arrays.label == value))[-700:] for value in (0, 1)]
    keep = np.sort(np.concatenate(keep))
    assert frame["event_id"].tolist() == [f"e{i:06d}" for i in keep]
    np.testing.assert_array_equal(frame["label"], arrays.label[keep])
    np.testing.assert_array_equal(frame[FEATURES].to_numpy(np.float32), arrays.x[keep])
    assert recent_labelled(offline, DATASET, int(arrays.event_time[0]), 20, 9, tables).empty


def test_the_stored_limits_give_the_same_decisions_when_the_model_is_served(
    tmp_path, policy, model_config
):
    """
    Many events share a score here. Both limits lie just above one of these groups, so they must
    come from the exported model: the trained one differs in the last digits.
    """
    arrays, offline = _store(tmp_path)
    segmenter = Segmenter.from_config(dataset_config(DATASET).data, FEATURES)
    registry, statuses = FakeRegistry(), {}
    deps = RecipeDeps(
        registry=registry,
        build_window=lambda end: recent_labelled(
            offline, DATASET, end, 20, 1500, {"flow_features": FEATURES}
        ),
        validator=SimpleNamespace(validate=lambda frame: ValidationReport(True, [], 1)),
        report_status=statuses.__setitem__,
        policy=policy | {"review_budget": 0.05},
        model_config=model_config,
        reference_max_rows=300,
        features=FEATURES,
        segmenter=segmenter,
    )
    params = {"dataset": DATASET, "trigger_id": "t", "window_end_ms": int(arrays.event_time[-1])}
    summary = run_recipe(params, deps)
    assert summary["status"] == STATUS_REGISTERED == statuses["t"]
    assert run_recipe(params, deps)["version"] == summary["version"]  # found, not trained again
    assert len(registry.versions) == 1

    model, quality = load_model(registry, DATASET, summary["version"], tmp_path / "m")
    from driftguard.recovery.model import held_out
    from driftguard.training.window import epoch_ms

    frame = deps.build_window(params["window_end_ms"])
    held = held_out(epoch_ms(frame["event_timestamp"]), policy["training"]["holdout"])
    x, label = frame.loc[held, FEATURES].to_numpy(np.float32), frame.loc[held, "label"].to_numpy()
    session = onnx_session(registry.versions["1"]["model.onnx"])
    score, limits = onnx_scores(session, x), registry.get_version("", "1")
    normal = score[label == 0]
    for limit, budget in ((limits.threshold, 0.01), (limits.review_threshold, 0.05)):
        # the most normal events that may reach the limit; with the next group of equal scores
        # below it there would be more, so no lower limit keeps the budget
        most, group = math.floor(budget * len(normal)), normal[normal < limit].max()
        assert (normal >= limit).sum() <= most < (normal >= group).sum()
    alarm = score >= limits.threshold
    assert alarm[label == 1].mean() == pytest.approx(model.recall) == quality["recall"]
    assert model.normal.rate.count == alarm[label == 0].sum()


def test_a_window_that_fails_the_checks_registers_nothing(tmp_path, policy, model_config):
    frame = pd.DataFrame({"event_id": ["a"], "label": [1]})
    registry, statuses = FakeRegistry(), {}
    deps = SimpleNamespace(
        registry=registry,
        build_window=lambda end: frame,
        validator=SimpleNamespace(validate=lambda f: ValidationReport(False, ["nulls"], 1)),
        report_status=statuses.__setitem__,
    )
    params = {"dataset": DATASET, "trigger_id": "t", "window_end_ms": 1}
    assert run_recipe(params, deps)["status"] == STATUS_REJECTED_DQ == statuses["t"]
    assert not registry.versions
    one_class = pd.DataFrame(np.zeros((50, len(FEATURES)), np.float32), columns=FEATURES).assign(
        label=0, event_timestamp=pd.date_range("2008-01-01", periods=50, freq="h", tz="UTC")
    )
    segmenter = Segmenter.from_config(dataset_config(DATASET).data, FEATURES)
    assert train_recipe(one_class, FEATURES, segmenter, policy, model_config, 10) is None


# ----- service -----


@pytest.fixture
def promoted(evaluation, tmp_path):  # noqa: F811
    """A live stack right after the break, on the day that the first new model starts to serve."""
    stream, *_ = evaluation.start(1)
    stack = live(evaluation, stream, tmp_path, "error_triggered")
    label_of = {f"e{i:08d}": int(value) for i, value in enumerate(stream.label)}
    days = iter(stream_records(stream).items())
    for number, (day, (flows, labels)) in enumerate(days):
        if number:
            stack.step(day * DAY_MS)
        stack.score(flows)
        stack.send_labels(labels)
        stack.write()
        stack.answer_reviews(label_of)
        if PROMOTE in {a["kind"] for a in stack.service.log.taken()}:
            return stack, days, label_of
    raise AssertionError("no model was promoted")


def _aliases(stack):
    return {
        alias: ref.version if (ref := stack.registry.get_alias(NAME, alias)) else None
        for alias in (CHAMPION, CHALLENGER, PREVIOUS)
    }


def test_the_replaced_model_answers_in_shadow_after_a_promotion(promoted):
    stack, *_ = promoted
    assert _aliases(stack) == {CHAMPION: "2", CHALLENGER: "1", PREVIOUS: "1"}
    assert stack.router.state().mode == "shadow"
    kinds = [a["kind"] for a in stack.service.log.taken() if a["kind"] in (RETRAIN, PROMOTE)]
    assert kinds == [RETRAIN, PROMOTE]


def test_actions_that_have_not_happened_are_counted_as_zero(promoted):
    """An alert on refused candidates would miss the first one of a series that starts at one."""

    def count(kind):
        labels = {"dataset": DATASET, "kind": kind}
        return REGISTRY.get_sample_value("driftguard_strategy_actions_total", labels)

    assert promoted and all(count(kind) is not None for kind in KINDS)
    assert {a["kind"] for a in promoted[0].service.log.taken()} <= set(KINDS)


def test_the_strategy_accepts_a_rollback_by_an_operator(promoted):
    """Regression risk: the service must not move the alias back to the model it prefers."""
    stack, days, label_of = promoted
    admin.rollback(stack.registry, stack.redis, DATASET, stack.folder / "promotions.jsonl")
    assert _aliases(stack)[CHAMPION] == "1"
    for day, (flows, labels) in list(days)[:2]:
        stack.step(day * DAY_MS)
        assert _aliases(stack)[CHAMPION] == "1"
        stack.score(flows)
        stack.send_labels(labels)
        stack.write()
    assert stack.service.keeper.model.version == "1" and stack.service.keeper.probation is None
    replaced = [a for a in stack.service.log.taken() if a["kind"] == REPLACED]
    assert len(replaced) == 1 and "outside the strategy" in replaced[0]["reason"]


def test_decisions_of_the_replaced_model_say_nothing_about_the_new_one(promoted):
    """Serving swaps a few seconds after the change, and the old model decides until then."""
    stack, *_ = promoted
    host, since_ms = stack.service.host, stack.service.keeper.since_ms
    version, threshold, _ = host.serving
    rows = host.log.labelled(0, 1 << 62)
    late = (rows.event_time >= since_ms).nonzero()[0]
    assert len(late) and set(rows.model[late]) == {version}
    host.serving = version, threshold + 0.1, since_ms  # as if none of them came from this model
    host.rows_per_class = 10**6
    assert host.read(0, 1 << 62).event_time.max() < since_ms


def test_a_day_that_the_replaced_model_decided_starts_no_hold(promoted):
    """
    One of the two models passes the new traffic and the other one alarms on it. A day of the first
    therefore looks like a surge in the eyes of the second.
    """
    stack, days, _ = promoted
    replaced = stack.service.keeper.model
    admin.rollback(stack.registry, stack.redis, DATASET, stack.folder / "promotions.jsonl")
    stack.service.reconcile()  # it looks for another champion every few seconds
    service, (day, _) = stack.service, next(days)
    span = service.now_ms, day * DAY_MS, service.edges
    counts = service.log.part_counts(*span, replaced.version, replaced.threshold)
    surge = service.hold_config["surge"]
    assert explain_shift(counts, service.hold.seen, **surge).kind == SURGE
    stack.step(day * DAY_MS)
    assert service.keeper.model.version != replaced.version and not service.hold.holds


def test_another_strategy_starts_from_the_present_champion(promoted):
    stack, *_ = promoted
    before = stack.service.now_ms
    stack.strategy = "recovery"
    stack.start_strategy()
    assert stack.service.load()
    assert stack.service.now_ms >= before and stack.service.keeper.model.version == "2"
    assert json.loads(json.dumps(stack.service.log.load_state()))["strategy"] == "recovery"


def test_an_unreachable_registry_stops_nothing_for_good(promoted):
    """The loop reads its state again after a failure and continues once the registry answers."""
    stack, *_ = promoted
    calls, working = [], stack.registry.get_alias

    def flaky(name, alias):
        calls.append(alias)
        if len(calls) <= 3:
            raise ConnectionError("registry is down")
        if len(calls) > 6:
            stack.service.stop.set()
        return working(name, alias)

    stack.registry.get_alias = flaky
    stack.start_strategy()
    stack.service.run()
    assert len(calls) > 6 and stack.service.keeper is not None


def test_a_champion_of_another_strategy_is_refused_with_a_hint(tmp_path):
    from .fakes import model_artifacts

    registry = FakeRegistry()
    version = registry.register(DATASET, model_artifacts(["a"], 1), {"threshold": 0.5})
    with pytest.raises(ValueError, match="o-force-champion"):
        load_model(registry, DATASET, version, tmp_path)
