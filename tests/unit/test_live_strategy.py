"""The live services against the offline replay, and against processes that die at any moment."""

import copy
from collections import Counter

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from driftguard.benchmark import recovery_eval as e6
from driftguard.benchmark.live_break import (
    ATTACKS,
    BURST,
    FIRST_DAY_MS,
    ROUNDS,
    STRENGTHS,
    LiveBreak,
    o_first_model,
    passed_narrowly,
)
from driftguard.common.clock import DAY_MS
from driftguard.common.config import load_config
from driftguard.common.mlflow_client import CHAMPION, ModelRef, model_name
from driftguard.common.promotions import read_promotions
from driftguard.common.settings import REPO_ROOT, Settings
from driftguard.consumer.validation import FlowValidator
from driftguard.data.registry import dataset_config, feature_names
from driftguard.data.synthetic import (
    LONG_PAUSE,
    PAUSES,
    UNKNOWN_FAMILY,
    WEAKEST,
    synthetic_break,
    synthetic_burst,
    synthetic_flows,
    synthetic_strengths,
    synthetic_unknown,
)
from driftguard.decisions.api import create_app
from driftguard.decisions.tables import decisions, reviews
from driftguard.producer.labels import FLOW, PlanConfig
from driftguard.producer.replay import flow_record, iter_messages
from driftguard.recovery.controller import PROMOTE, RETRAIN
from driftguard.recovery.questions import Questions
from driftguard.recovery.strategies import source_policy
from driftguard.streamfeatures.offline import replay_features
from driftguard.training.train import train_model
from tests.unit.live import DATASET, Killed, LiveStack, history, stream_records
from tests.unit.streams import FEATURES, TREES, day_ms, kyoto_like, shrink

pytestmark = pytest.mark.unit
SEED = 1
NAME = model_name(DATASET)
HOLD_KINDS = {"hold", "confirm", "release"}


@pytest.fixture(scope="module")
def evaluation():
    config = copy.deepcopy(load_config(REPO_ROOT / "configs" / "eval" / "e6.yaml").data)
    config["label_delay"] = {"min": 50, "max": 300}
    arrays = kyoto_like("2007-11-15", "2008-04-10", break_date="2008-03-10")
    for name in ("count", "dst_host_count"):  # the consumer rejects negative counts
        arrays.x[:, FEATURES.index(name)] += 20
    evaluation = shrink(e6.Evaluation(config, [2008], arrays))
    evaluation.start_ms = day_ms("2008-02-20")
    return evaluation


def live(evaluation, stream, folder, strategy):
    model = load_config(REPO_ROOT / "configs" / "model.yaml").data | {"lightgbm": TREES}
    stack = LiveStack(folder, strategy, evaluation.policy, evaluation.hold, model, SEED)
    frame = history(stream)
    stack.bootstrap(frame, (frame["label_time"] <= stream.start_ms).to_numpy())
    return stack


def play(stack, stream):
    """The whole stream through the live services, one day after the other."""
    label_of = {f"e{i:08d}": int(value) for i, value in enumerate(stream.label)}
    for number, (day, (flows, labels)) in enumerate(stream_records(stream).items()):
        if number:  # the strategy starts with the first event, and nothing is known before it
            stack.step(day * DAY_MS)
        stack.score(flows)
        stack.send_labels(labels)
        stack.write()
        stack.answer_reviews(label_of)


def replayed(evaluation, strategy):
    """The offline replay of the same stream with the segment hold beside the strategy."""
    stream, first, seed = evaluation.start(SEED)
    arm = {"error_triggered": "error_triggered_hold", "recovery": "policy_hold"}[strategy]
    trainer = evaluation.trainer(stream, evaluation.policy, seed)
    host, actions = evaluation.run(arm, evaluation.policy, trainer, first)
    assert {RETRAIN, PROMOTE} <= {a["kind"] for a in actions} and host.review.any()
    return stream, host, actions


def assert_same(stack, stream, host, actions):
    """Decisions, actions, holds, and reviews of the live services equal those of the replay."""
    with stack.engine.connect() as connection:
        rows = connection.execute(select(decisions).order_by(decisions.c.event_id)).all()
        reviewed = set(connection.execute(select(reviews.c.event_id)).scalars())
    served = slice(stream.start, None)
    assert [row.event_id for row in rows] == [
        f"e{i:08d}" for i in range(stream.start, len(stream.label))
    ]
    np.testing.assert_allclose([row.score for row in rows], host.log.score[served], atol=1e-6)
    np.testing.assert_array_equal([row.decision for row in rows], host.log.decision[served])
    log = [(a["at_ms"], a["kind"]) for a in stack.service.log.taken()]
    held = [(event.at_ms, event.kind) for event in host.holds.events]
    assert [a for a in log if a[1] in HOLD_KINDS] == held
    assert [a for a in log if a[1] not in HOLD_KINDS] == [(a["at_ms"], a["kind"]) for a in actions]
    assert reviewed == {f"e{i:08d}" for i in np.flatnonzero(host.review)}


# ----- the same decisions as offline -----


@pytest.mark.parametrize("strategy", ["error_triggered", "recovery"])
def test_the_live_services_decide_as_the_replay_does(evaluation, tmp_path, strategy):
    stream, host, actions = replayed(evaluation, strategy)
    stack = live(evaluation, stream, tmp_path, strategy)
    play(stack, stream)
    assert_same(stack, stream, host, actions)


# ----- processes that die -----


def test_a_strategy_and_a_writer_that_die_around_every_effect_change_nothing(evaluation, tmp_path):
    """
    Both services die before and after every write to the log, the registry, and Prefect, and before
    and after every commit of offsets. The outcome is the one of a replay that nothing disturbed.
    """
    stream, host, actions = replayed(evaluation, "error_triggered")
    stack = live(evaluation, stream, tmp_path, "error_triggered")
    chaos = stack.threaten()
    play(stack, stream)
    assert chaos.deaths > 200
    assert_same(stack, stream, host, actions)
    asked_for = [a for a in actions if a["kind"] == RETRAIN]
    assert len(stack.trained) == len(set(stack.trained)) == len(asked_for)
    # an entry of the promotion log can appear twice, but only for a change that happened
    entries = read_promotions(tmp_path / "promotions.jsonl")
    changes = {(e["action"], e["champion"], e["previous_champion"]) for e in entries}
    assert len(changes) == len(host.deployments) - 1 <= len(entries)


def test_a_consumer_that_dies_after_publishing_leaves_one_decision_per_event(evaluation, tmp_path):
    """
    The batch is scored again after the restart, and by then another threshold serves. The topic
    holds both decisions, the log the first one, and no event enters the review queue twice.
    """
    stream, _, _ = replayed(evaluation, "error_triggered")
    stack = live(evaluation, stream, tmp_path, "error_triggered")
    days = list(stream_records(stream).items())[:3]
    champion, killed = stack.registry.get_alias(NAME, CHAMPION), 0
    for number, (day, (flows, _)) in enumerate(days):
        if number:
            stack.step(day * DAY_MS)
        for first in range(0, len(flows), 100):
            batch = stack.messages(flows[first : first + 100])

            def die(ids):
                raise Killed

            stack.processor.idempotency.mark_done = die
            with pytest.raises(Killed):
                stack.processor.process(batch)
            killed += len(batch)
            for key in stack.redis.keys("dg:seen:*"):  # the leases of the dead consumer run out
                if stack.redis.get(key).startswith("pending:"):
                    stack.redis.delete(key)
            stack.registry.set_threshold(NAME, champion.version, 0.0)  # now everything alarms
            stack.models.refresh()
            stack.start_consumer(owner=f"restarted-{day}-{first}")
            stack.processor.process(batch)
            stack.registry.set_threshold(NAME, champion.version, champion.threshold)
            stack.models.refresh()
        stack.write()
    published = stack.topics["predictions"].records
    assert len(published) == 2 * killed and {p["decision"] for p in published[-20:]} == {1}
    with stack.engine.connect() as connection:
        rows = connection.execute(select(decisions)).all()
    assert len(rows) == killed == len({row.event_id for row in rows})
    assert {row.threshold for row in rows} == {champion.threshold}
    assert stack.writer.log.repeats == killed


# ----- the scenario of the demo and of the Docker test -----


def test_the_consumer_accepts_every_event_of_the_scenario():
    """
    A refused event is missing in the log, and one value outside its physical limits makes the
    monitor pause retraining.
    """
    dataset, start_ms = "cicids2017", FIRST_DAY_MS
    validator, names = FlowValidator(dataset), feature_names(dataset)
    for frame in (
        synthetic_break(dataset, 12, 4, 1500, start_ms),
        synthetic_flows(dataset, 5000, attack_rate=0.9, seed=1),
    ):
        for row in frame.to_dict("records"):
            validator.validate(flow_record(row, dataset, names))


def live_configs(dataset, o_detector=False):
    """
    Settings of a source as its live services read them, with small models.

    `o_detector` gives it an unknown-attack detector also if the repository's config does not.
    """
    policy, hold, model, novelty = (
        load_config(REPO_ROOT / "configs" / f"{name}.yaml").data
        for name in ("recovery_policy", "segment_hold", "model", "novelty")
    )
    model["lightgbm"] = TREES
    novelty["combination"] |= {"rows": 5000, "n_estimators": 20}
    # trees this small miss attacks when only one normal event in a thousand may alarm; what lies
    # between both budgets stays as wide as it is
    policy = source_policy(policy, dataset)
    if policy["review_budget"] is not None:
        policy["review_budget"] += 0.01 - policy["false_alarm_budget"]
    policy["false_alarm_budget"] = 0.01
    o_detector = o_detector or dataset in novelty["sources"]
    return policy, hold, model, novelty if o_detector else None


def test_the_synthetic_break_is_held_reviewed_and_repaired(tmp_path):
    """
    The same days that the demo sends through the real stack, with the configs of the repository.

    New traffic over another protocol appears on the fifth day. It is suspected without labels,
    reviewed, and held; labels then start a retraining, and the new model serves after its trial.
    """
    dataset, start_ms = "cicids2017", day_ms("2017-08-01")
    policy, hold, model, novelty = live_configs(dataset)
    policy["gate"]["resamples"] = 300
    stack = LiveStack(tmp_path, "error_triggered", policy, hold, model, 1, dataset, novelty=novelty)
    span = {"start_time_ms": start_ms - 30 * DAY_MS, "step_ms": 30 * DAY_MS // 12_000}
    past = synthetic_flows(dataset, 12_000, attack_rate=0.1, seed=7, **span)
    past = replay_features(past, stack.behaviour(), 500)
    stack.bootstrap(past, np.ones(len(past), bool))

    frame = synthetic_break(dataset, 11, 4, 1500, start_ms, id_tag="-test")
    label_of = dict(zip(frame["event_id"], frame["label"].astype(int), strict=True))
    plan = PlanConfig(label_delay_min=100, label_delay_max=400, seed=3)
    days = {}
    for kind, _, record, clock_ms in iter_messages(frame, dataset, plan):
        flows, labels = days.setdefault((clock_ms - 1) // DAY_MS, ([], []))
        (flows if kind == FLOW else labels).append(record)
    for number, (day, (flows, labels)) in enumerate(sorted(days.items())):
        if number:
            stack.step(day * DAY_MS)
        stack.score(flows)
        stack.send_labels(labels)
        stack.write()
        stack.answer_reviews(label_of)

    broke = start_ms + 4 * DAY_MS
    taken = stack.service.log.taken()
    first = {}
    for action in taken:
        first.setdefault(action["kind"], (action["at_ms"] - broke) // DAY_MS)
    assert first["hold"] == 1 and first["confirm"] == 2  # suspected after a day, then confirmed
    assert 1 <= first[RETRAIN] <= 2 < first[PROMOTE] <= 5
    surge = next(a for a in taken if a["kind"] == "hold")
    assert surge["reason"] == "surge" and surge["evidence"]["part"].startswith("udp/")
    assert "udp/<1024" in next(a for a in taken if a["kind"] == RETRAIN)["reason"]
    with stack.engine.connect() as connection:
        rows = connection.execute(select(decisions)).all()
        held = connection.execute(select(reviews)).all()
    asked = {}
    for row in held:
        question = row.group_id, row.question
        asked[question] = min(asked.get(question, row.event_time), row.event_time)
    per_day = Counter(at_ms // DAY_MS for at_ms in asked.values())
    rule = Questions(dataset_config(dataset)["reviews"]["groups"])
    assert held and max(per_day.values()) <= rule.most(1500)
    alarms = {}
    for row in rows:
        if label_of[row.event_id] == 0:
            alarms.setdefault((row.event_time - broke) // DAY_MS, []).append(row.decision)
    share = {day: float(np.mean(values)) for day, values in alarms.items()}
    assert share[-1] < 0.05 < 0.4 < share[0] and share[6] < 0.05
    # what reviewers are told comes from the training and the newest labels of the serving model
    state = stack.service.log.load_state()
    serving, about = stack.registry.get_alias(stack.name, CHAMPION), state["about"]
    assert about["review_threshold"] == serving.review_threshold < serving.threshold
    assert set(about["usual"]) == set(stack.features)
    assert all(low <= high for low, high in about["usual"].values())
    errors = state["errors"]
    assert errors["false_alarms"]["n"] > 100 and errors["false_alarms"]["value"] < 0.05
    assert errors["missed"]["n"] > 10


def scenario_stack(tmp_path):
    """An in-process stack for the driver of the demo, and the history of its first model."""
    dataset = "cicids2017"
    policy, hold, model, novelty = live_configs(dataset)
    policy["gate"] |= {"resamples": 300, "min_rows_per_class": 100}
    policy["window"]["min_rows_per_class"] = 100
    options = {"o_threads": True, "novelty": novelty}
    stack = LiveStack(tmp_path, "error_triggered", policy, hold, model, 1, dataset, **options)
    span = {"start_time_ms": FIRST_DAY_MS - 31 * DAY_MS, "step_ms": 30 * DAY_MS // 6000}
    past = synthetic_flows(dataset, 6000, attack_rate=0.1, seed=7, **span)
    return stack, replay_features(past, stack.behaviour(), 500)


def driver_of(stack, api, settings, say, **options):
    """The driver of the demo; the services find out by themselves when a day is over."""

    def send(messages):
        stack.score([record for kind, _, record in messages if kind == FLOW])
        stack.send_labels([record for kind, _, record in messages if kind != FLOW])
        stack.write()
        if stack.service.keeper is None and not stack.service.load():
            return
        stack.service.reconcile()
        stack.service.catch_up()

    def loaded(alias, version):
        # serving looks for new models only now and then: here, while the driver waits for it
        stack.models.refresh()
        model = stack.models.get(alias)
        return model is not None and model.version == version

    services = {"settings": settings, "api": api, "send": send, "loaded": loaded}
    return LiveBreak(stack.dataset, per_day=600, say=say, timeout_s=20.0, **services, **options)


def test_the_scenario_driver_sees_a_break_and_the_recovery(tmp_path):
    """The strategy is killed on every morning after the break."""
    stack, past = scenario_stack(tmp_path)
    stack.bootstrap(past, np.ones(len(past), bool))
    settings = Settings(_env_file=None, ADMIN_TOKEN="a-long-review-token", DATASET=stack.dataset)
    told = []
    with TestClient(create_app(settings, stack.engine, stack.redis)) as api:
        driver = driver_of(stack, api, settings, told.append, days=9, break_day=3, tag="test")
        report = driver.run(lambda number: stack.start_strategy() if number > 0 else None)
        burst = driver.burst(300)
        queue = api.get("/groups").json()["groups"]
    kinds = [action["kind"] for action in report["actions"]]
    assert {"hold", RETRAIN} <= set(kinds[: kinds.index(PROMOTE)])
    serving = stack.registry.get_alias(stack.name, CHAMPION).version
    assert report["status"]["model"]["version"] == serving != "1"
    alarms, reviewed = report["false_alarms"], report["reviews"]
    # a stream this small needs a second round, which ends after the scenario
    assert alarms[-1] < 0.1 and alarms[0] > 0.3 and alarms[5] < alarms[0] / 2
    rule = Questions(dataset_config(stack.dataset)["reviews"]["groups"])
    assert sum(reviewed.values()) > 0 and max(report["answers"].values()) <= rule.most(600)
    assert any("udp/<1024" in line for line in told)
    # the burst is one group, the first in the queue; it has asked at 1, 10, and 100 events
    assert burst["id"] == queue[0]["id"] and burst["segment"] == "tcp/<1024"
    assert burst["waiting"] > 250 and burst["question"] == 3
    assert burst["review_threshold"] <= burst["low_score"] < burst["threshold"]
    assert all(group["waiting"] < 10 for group in queue[1:])


def test_a_new_first_model_can_play_the_scenario_again(tmp_path):
    """
    Regression: a hold began before the second break. A model that knows the new traffic had decided
    the last day of the first run, and to the new first model that day looked like a surge.
    """
    stack, past = scenario_stack(tmp_path)
    settings = Settings(_env_file=None, ADMIN_TOKEN="a-long-review-token", DATASET=stack.dataset)
    for number, days in enumerate((7, 3)):
        stack.bootstrap(past, np.ones(len(past), bool))
        first_model = stack.registry.get_alias(stack.name, CHAMPION).version
        with TestClient(create_app(settings, stack.engine, stack.redis)) as api:
            options = {"days": days, "break_day": 1, "tag": f"run-{number}"}
            driver = driver_of(stack, api, settings, lambda line: None, **options)
            report = driver.run()
        holds = [action for action in report["actions"] if action["kind"] == "hold"]
        assert holds and all(action["at_ms"] > driver.break_ms for action in holds)
        assert holds[0]["evidence"]["part"].startswith("udp/")
        if number == 0:
            assert report["status"]["model"]["version"] != first_model


@pytest.mark.parametrize(
    ("tags", "o_first"),
    [
        ({"trigger_id": "bootstrap", "source": "synthetic"}, True),
        ({"trigger_id": "bootstrap", "source": "dataset"}, False),
        ({"trigger_id": "cicids2017-2017-07-21"}, False),  # it can have learned the new traffic
    ],
)
def test_the_scenario_needs_a_model_that_does_not_know_its_break(tags, o_first):
    assert o_first_model(ModelRef(NAME, "1", tags, "")) == o_first
    assert not o_first_model(None)


def test_an_attack_loses_everything_but_its_protocol_and_port_with_its_strength():
    dataset, strengths = "cicids2017", np.array([WEAKEST, 0.5, 1.0])
    event = synthetic_flows(dataset, 1, attack_rate=1.0, seed=3).iloc[0]
    tried = synthetic_strengths(event, strengths, FIRST_DAY_MS, 1000, "-test")
    kept, sizes = ["protocol", "dst_port"], dataset_config(dataset)["reviews"]["groups"]["columns"]
    values = tried[[name for name in feature_names(dataset) if name not in [*kept, *sizes]]]
    base = event[values.columns].to_numpy(float)
    np.testing.assert_allclose(values, strengths[:, None] * base, rtol=1e-6)
    assert (tried[kept] == event[kept]).all(axis=None)
    assert (tried[sizes] % 1 == 0).all(axis=None)
    assert tried["event_id"].is_unique and tried["src_ip"].is_unique and tried["label"].eq(1).all()
    names, validator = feature_names(dataset), FlowValidator(dataset)
    for row in tried.to_dict("records"):
        validator.validate(flow_record(row, dataset, names))


def test_the_pauses_of_an_unknown_attack_go_from_usual_ones_to_very_long_ones():
    dataset, strengths = "cicids2017", np.linspace(WEAKEST, 1.0, 5)
    event = synthetic_flows(dataset, 1, attack_rate=1.0, seed=3).iloc[0]
    known, unknown = (
        synthetic_strengths(event, strengths, FIRST_DAY_MS, 1000, "-test", o_unknown=o_unknown)
        for o_unknown in (False, True)
    )
    np.testing.assert_allclose(unknown[PAUSES].iloc[0], known[PAUSES].iloc[0], rtol=1e-6)
    np.testing.assert_allclose(unknown[PAUSES].iloc[-1], LONG_PAUSE, rtol=1e-6)
    assert unknown[PAUSES].apply(lambda pause: pause.is_monotonic_increasing).all()
    assert unknown["label_family"].eq(UNKNOWN_FAMILY).all()
    changed = [*PAUSES, "label_family"]
    pd.testing.assert_frame_equal(unknown.drop(columns=changed), known.drop(columns=changed))


def test_the_copies_of_a_burst_are_near_identical_and_come_from_many_hosts():
    dataset = "cicids2017"
    event = synthetic_flows(dataset, 1, attack_rate=1.0, seed=3).iloc[0]
    burst = synthetic_burst(event, 500, FIRST_DAY_MS, 1000, "-test")
    rule = Questions(dataset_config(dataset)["reviews"]["groups"])
    sizes = np.vstack([event[rule.columns], burst[rule.columns]]).astype(float)
    assert len(np.unique(rule.ranges(sizes), axis=0)) == 1
    assert any(burst[name].nunique() > 1 for name in rule.columns)
    assert burst["src_ip"].nunique() == burst["event_id"].nunique() == 500
    assert burst["dst_ip"].nunique() == 1 and burst["label"].eq(1).all()
    assert burst["event_time"].diff().iloc[1:].eq(1000).all()
    names, validator = feature_names(dataset), FlowValidator(dataset)
    for row in burst.to_dict("records"):
        validator.validate(flow_record(row, dataset, names))


def steep(strengths):
    """Scores of a model that is sure of an attack from about a third of its strength on."""
    return 1 / (1 + np.exp(-300 * (strengths - 0.36)))


def test_the_search_looks_between_two_strengths_when_the_scores_jump_over_the_limits():
    rounds = []

    def tried(attack, strengths):
        rounds.append(strengths)
        return pd.DataFrame({"strength": strengths, "score": steep(strengths)})

    event = passed_narrowly(pd.DataFrame({"attack": [1, 2]}), tried, 0.2, 0.4)
    assert abs(steep(event["strength"]) - 0.3) < 0.05 and "score" not in event
    assert 1 < len(rounds) <= ROUNDS and (rounds[0][0], rounds[0][-1]) == (WEAKEST, 1.0)
    for before, after in zip(rounds, rounds[1:], strict=False):
        # a round lies between the two neighbours of the one before whose scores jumped
        first = int(np.flatnonzero(before == after[0])[0])
        assert before[first + 1] == after[-1] and len(after) == STRENGTHS
        assert steep(after[0]) < 0.2 and steep(after[-1]) > 0.4


def test_the_search_takes_the_next_attack_when_one_has_no_version_between_the_limits():
    n = STRENGTHS
    curves = {
        "caught": lambda strengths: np.full(n, 0.9),
        "missed": lambda strengths: np.full(n, 0.1),
        "at the edge": lambda strengths: np.full(n, 0.39),
        "jumps": lambda strengths: np.where(strengths > 0.5, 0.9, 0.1),
        "rises": lambda strengths: strengths / 2,
    }
    seen = []

    def tried(attack, strengths):
        seen.append(attack["curve"])
        return pd.DataFrame({"score": curves[attack["curve"]](strengths)}).assign(**attack)

    attacks = pd.DataFrame({"curve": list(curves)})
    assert passed_narrowly(attacks, tried, 0.2, 0.4)["curve"] == "rises"
    assert seen == ["caught", "missed", "at the edge", *["jumps"] * ROUNDS, "rises"]
    # the message tells an attack that the model catches from one that it misses
    for curve, what in (("caught", f"{n} raise an alarm, and 0 "), ("missed", f"0 .*, and {n} ")):
        with pytest.raises(RuntimeError, match=f"of {n} versions {what}"):
            passed_narrowly(attacks[attacks["curve"] == curve], tried, 0.2, 0.4)


def test_the_search_finds_a_version_for_a_model_that_has_learned_the_attack():
    """
    Regression: a model that was trained after the integration test had learned its unknown attack
    from the labels. It raised an alarm on every event of it, and the test took that for a miss.
    """
    dataset = "cicids2017"
    names = feature_names(dataset)
    frame = synthetic_unknown(synthetic_flows(dataset, 8000, attack_rate=0.1, seed=7), share=0.1)
    x, label = frame[names].to_numpy(np.float32), frame["label"].to_numpy()
    model, _ = train_model(x, label, TREES, 1)

    def score(events):
        return model.predict_proba(events[names].to_numpy(np.float32))[:, 1]

    limits = np.quantile(score(frame[label == 0]), [0.99, 0.999])
    unknown = synthetic_unknown(synthetic_flows(dataset, 400, attack_rate=0.0, seed=8), share=1.0)
    assert (score(unknown.iloc[200:]) > limits[1]).all()

    def tried(attack, strengths):
        part = synthetic_strengths(attack, strengths, FIRST_DAY_MS, 1000, "-x", o_unknown=True)
        return part.assign(score=score(part))

    for seed in range(5):
        attacks = synthetic_flows(dataset, ATTACKS, attack_rate=1.0, seed=seed)
        event = passed_narrowly(attacks, tried, *limits)
        copies = score(synthetic_burst(event, 60, FIRST_DAY_MS, 1000, "-y"))
        assert ((copies >= limits[0]) & (copies < limits[1])).all()


def test_the_driver_sends_the_versions_of_an_attack_through_the_stack_before_the_burst():
    sent, scores, answers = [], {}, []
    attacks = synthetic_flows("cicids2017", ATTACKS, 1.0, seed=3)

    def answer(request):
        path, event_id = request.url.path, request.url.path.rsplit("/", 1)[1]
        if path == "/status":
            model = {"threshold": 0.4, "review_threshold": 0.2}
            return httpx.Response(200, json={"newest_event_ms": None, "model": model})
        if path == "/groups":
            answers.append(len(sent))
            return httpx.Response(200, json={"groups": []})
        return httpx.Response(200, json={"score": scores[event_id]})

    def driver(curve):
        for seen in (sent, scores, answers):
            seen.clear()

        def send(messages):
            records = [record for _, _, record in messages]
            # the driver starts with the first attack and stays with it while its scores jump
            attack = attacks.iloc[len(sent) // ROUNDS]
            strengths = np.array([record["active_min"] for record in records])
            strengths /= attack["active_min"]
            scores.update(zip([r["event_id"] for r in records], curve(strengths), strict=True))
            sent.append(records)

        settings = Settings(_env_file=None)
        return LiveBreak("cicids2017", settings=settings, api=api, send=send, tag="test")

    with httpx.Client(transport=httpx.MockTransport(answer), base_url="http://reviews") as api:
        chosen = driver(steep)._passed_narrowly(attacks, "-test")
        assert abs(scores[chosen["event_id"]] - 0.3) < 0.05
        # a round of questions is answered before the next one is asked
        assert answers == list(range(1, len(sent) + 1))
        assert {(r["protocol"], r["dst_port"]) for part in sent for r in part} == {(6.0, 80.0)}
        # the longest search ends before the burst begins
        longest = driver(lambda strengths: np.where(strengths > 0.5, 0.9, 0.1))
        with pytest.raises(RuntimeError, match="narrowly"):
            longest._passed_narrowly(attacks, "-test")
    times = [record["event_time"] for part in sent for record in part]
    assert len(sent) == ATTACKS * ROUNDS and times == sorted(set(times))
    assert longest.end_ms < times[0] and times[-1] < longest._morning(BURST)


def test_the_scenario_ends_at_the_first_day_that_nobody_judges():
    """Regression: with a dead strategy it went on for ten minutes a day, and the test for hours."""
    sent = []

    def answer(request):
        body = {
            "/status": {"newest_event_ms": None, "judged_ms": None},
            "/groups": {"groups": []},
            "/actions": {"actions": []},
        }
        return httpx.Response(200, json=body.get(request.url.path, {"model_decision": "normal"}))

    with httpx.Client(transport=httpx.MockTransport(answer), base_url="http://reviews") as api:
        driver = LiveBreak(
            "cicids2017",
            days=5,
            break_day=3,
            per_day=50,
            say=lambda line: None,
            timeout_s=0.0,
            settings=Settings(_env_file=None),
            api=api,
            send=sent.append,
            tag="test",
        )
        with pytest.raises(TimeoutError, match="orchestrator"):
            driver.run()
    # all of the first day and the morning of the second one, which should have ended it
    assert len(sent) == 3
