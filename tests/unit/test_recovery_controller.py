"""Tests for the recovery policy, and for the E6 arms that follow the same rules."""

from dataclasses import replace

import numpy as np
import pytest

from driftguard.benchmark.arms import ErrorTriggeredArm, ScheduledArm
from driftguard.common.config import load_config
from driftguard.common.settings import REPO_ROOT
from driftguard.decisions.log import Labelled
from driftguard.recovery import controller as rc
from driftguard.recovery.model import DAY_MS, Model, fit_model, newest_per_class
from driftguard.recovery.quality import ErrorTable
from driftguard.recovery.trial import Trial

pytestmark = pytest.mark.unit
SEGMENTS = ["tcp/smtp", "udp/dns"]


class FakeHost:
    """
    One day of labelled events per step, drawn from distributions a test sets.

    Normal scores are uniform below `normal_top`, attacks uniform above `attack_low`; the serving
    model and a candidate see different attack scores, so a test controls which one ranks better.
    """

    segments = SEGMENTS

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.normal_top, self.attack_low, self.per_class = 0.5, 0.6, 300
        self.candidate_better, self.trainable = True, True
        self.dns_share = 0.0
        self.deployed, self.trained, self.rows_read = [], 0, 0

    def read(self, after_ms, until_ms):
        n = self.per_class if until_ms > after_ms else 0
        self.rows_read += 2 * n
        label = np.r_[np.zeros(n, np.int8), np.ones(n, np.int8)]
        score = np.r_[
            self.rng.random(n) * self.normal_top,
            self.attack_low + self.rng.random(n) * (1 - self.attack_low),
        ]
        time = np.linspace(after_ms, until_ms - 1, 2 * n).astype(np.int64)
        segment = (self.rng.random(2 * n) < self.dns_share).astype(np.int16)
        decision = (score >= self.deployed[-1].threshold).astype(np.int8)
        return Labelled(np.arange(2 * n), time, time, label, score, decision, segment)

    def train(self, now_ms):
        self.trained += 1
        return replace(_model(), version=f"new-{self.trained}") if self.trainable else None

    def score(self, model, rows):
        noise = self.rng.random(len(rows))
        return rows.label + noise / 2 if self.candidate_better else noise

    def deploy(self, model, now_ms):
        self.deployed.append(model)


def _model(threshold=0.55, recall=1.0):
    clean = ErrorTable(np.array([100, 0]), np.array([1, 0]))
    return Model("old", lambda x: x, threshold, recall, clean, clean)


def _config(**changes):
    """The policy config with settings that do not follow the tuning."""
    config = load_config(REPO_ROOT / "configs" / "recovery_policy.yaml").data
    fixed = {
        "limits": {"false_alarm_rate": 0.03, "recall_drop": 0.10},
        "wait": {"confirm_days": 3, "max_days": 14},
        "gate": {**config["gate"], "resamples": 300},
    }
    return {**config, **fixed, **changes}


def _controller(host, **changes):
    return rc.RecoveryController(_config(**changes), host, _model(), 0)


def _run(controller, days, first=1):
    kinds = []
    for day in range(first, first + days):
        kinds += [action.kind for action in controller.step(day * DAY_MS)]
    return kinds


def test_a_healthy_model_is_left_alone():
    host = FakeHost()
    controller = _controller(host)
    assert _run(controller, 30) == [] and len(host.deployed) == 1


def test_a_short_excursion_is_a_burst_and_nothing_changes():
    host = FakeHost()
    controller = _controller(host)
    host.normal_top = 0.9  # normal traffic now scores above the threshold
    assert _run(controller, 2) == [rc.WAIT]
    host.normal_top = 0.5
    assert _run(controller, 5, first=3) == [rc.BURST]
    assert len(host.deployed) == 1 and host.trained == 0


def test_the_threshold_is_reset_only_when_recall_holds_at_the_new_one():
    host = FakeHost()
    controller = _controller(host)
    host.normal_top, host.attack_low = 0.7, 0.72  # scores moved up, still perfectly ranked
    assert _run(controller, 5) == [rc.WAIT, rc.RECALIBRATE]
    assert host.trained == 0 and host.deployed[-1].version == "old"
    assert 0.68 < host.deployed[-1].threshold < 0.72
    assert _run(controller, 20, first=6) == []


def test_a_rate_near_the_limit_neither_flickers_nor_waits_forever():
    """At 4% against a limit of 3%, single windows are unsure; together they confirm it."""
    host = FakeHost(seed=3)
    controller = _controller(host)
    host.normal_top, host.attack_low = 0.55 / 0.96, 0.6
    kinds = _run(controller, 60)
    assert rc.RECALIBRATE in kinds
    assert kinds.count(rc.WAIT) <= 6


def test_an_unconfirmed_excursion_ends_with_a_person_at_the_maximum_wait():
    host = FakeHost()
    controller = _controller(host)
    host.normal_top = 0.9
    _run(controller, 1)
    host.normal_top = 0.55 / 0.9695  # just above the limit from here on
    host.per_class = 200
    controller._past_limits = lambda normal, attack, o_sure: [] if o_sure else [rc.MISSES]
    assert _run(controller, 20, first=2) == [rc.ESCALATE]
    assert "without enough evidence" in controller.actions[-1].reason


def test_a_good_ranking_alone_does_not_justify_a_threshold_reset():
    """ROC-AUC stays near 0.9 here, but at the budget most attacks would be missed."""
    host = FakeHost()
    controller = _controller(host)
    host.normal_top, host.attack_low = 0.9, 0.7
    assert _run(controller, 4) == [rc.WAIT, rc.RETRAIN]
    evidence = controller.actions[-1].evidence
    assert evidence["recall_after_reset"]["high"] < 0.9
    assert host.deployed[-1].threshold == 0.55


def test_a_retrained_model_serves_after_a_won_trial_and_the_cause_is_recorded():
    host = FakeHost()
    controller = _controller(host)
    host.normal_top, host.attack_low, host.dns_share = 0.9, 0.7, 0.8
    assert _run(controller, 5) == [rc.WAIT, rc.RETRAIN, rc.PROMOTE]
    retrain = controller.actions[1]
    assert retrain.reason.startswith("false alarms went from 1.0%")
    assert "udp/dns" in retrain.reason and "misses" not in retrain.reason
    assert retrain.evidence["explanation"][rc.FALSE_ALARMS]["segments"][0]["segment"] == "udp/dns"
    assert host.deployed[-1].version == "new-1"


def test_two_refusals_in_one_excursion_ask_a_person_and_pause_retraining():
    host = FakeHost()
    host.candidate_better = False
    controller = _controller(host)
    host.normal_top, host.attack_low = 0.9, 0.7
    kinds = _run(controller, 8)
    assert kinds == [rc.WAIT, rc.RETRAIN, rc.REFUSE, rc.RETRAIN, rc.REFUSE, rc.ESCALATE]
    assert _run(controller, 10, first=9) == []  # paused for wait.max_days
    assert rc.RETRAIN in _run(controller, 10, first=19)
    assert len(host.deployed) == 1  # the old model kept serving


def test_the_replaced_model_comes_back_when_it_is_better_after_all():
    host = FakeHost()
    controller = _controller(host)
    host.normal_top, host.attack_low = 0.9, 0.7
    _run(controller, 5)
    assert host.deployed[-1].version == "new-1"
    host.candidate_better = True  # from here the candidate is the replaced model
    assert rc.ROLL_BACK in _run(controller, 2, first=6)
    assert host.deployed[-1].version == "old"


def test_too_few_labels_wait_and_then_ask_a_person_once():
    host = FakeHost()
    controller = _controller(host)
    host.per_class = 5
    assert _run(controller, 13) == []
    assert _run(controller, 15, first=14) == [rc.ESCALATE]
    assert "too few" in controller.actions[-1].reason


def test_a_trial_without_enough_events_ends_at_the_maximum_wait():
    host = FakeHost()
    controller = _controller(host, refusals_before_escalation=5)
    host.normal_top, host.attack_low = 0.9, 0.7
    _run(controller, 4)
    host.per_class = 1
    kinds = _run(controller, 16, first=5)
    assert rc.REFUSE in kinds and controller.trial is None
    refused = next(a for a in controller.actions if a.kind == rc.REFUSE)
    assert refused.reason == "too few labelled events to compare"


def test_no_training_data_asks_a_person():
    host = FakeHost()
    host.trainable = False
    controller = _controller(host)
    host.normal_top, host.attack_low = 0.9, 0.7
    assert _run(controller, 4) == [rc.WAIT, rc.ESCALATE]


def test_refusals_of_separate_excursions_do_not_add_up():
    host = FakeHost()
    host.candidate_better = False
    controller = _controller(host)
    for start in (1, 11, 21):
        host.normal_top, host.attack_low = 0.9, 0.7
        kinds = _run(controller, 4, first=start)
        host.normal_top, host.attack_low = 0.5, 0.6
        kinds += _run(controller, 6, first=start + 4)
        assert sorted(kinds) == sorted([rc.WAIT, rc.RETRAIN, rc.REFUSE, rc.BURST])


# ----- arms with the same rules -----


def test_error_triggered_retrains_at_once_and_explains_nothing():
    host = FakeHost()
    arm = ErrorTriggeredArm(_config(), host, _model(), 0)
    host.normal_top, host.attack_low = 0.9, 0.7
    assert _run(arm, 2) == [rc.RETRAIN, rc.PROMOTE]
    assert arm.actions[0].reason == "false alarms" and "explanation" not in arm.actions[0].evidence


def test_error_triggered_cannot_repair_a_threshold_that_the_policy_resets():
    """The ranking is perfect and only the threshold is off, so no candidate can win a trial."""
    host, other = FakeHost(), FakeHost()
    arm, policy = ErrorTriggeredArm(_config(), host, _model(), 0), _controller(other)
    for h in (host, other):
        h.normal_top, h.attack_low = 0.7, 0.72
    assert _run(arm, 5) == [rc.RETRAIN, rc.REFUSE, rc.RETRAIN] and len(host.deployed) == 1
    assert _run(policy, 5) == [rc.WAIT, rc.RECALIBRATE] and other.trained == 0


def test_error_triggered_reacts_to_a_burst_that_the_policy_sits_out():
    host, other = FakeHost(), FakeHost()
    host.candidate_better = other.candidate_better = False
    arm, policy = ErrorTriggeredArm(_config(), host, _model(), 0), _controller(other)
    for h in (host, other):
        h.normal_top = 0.9
    kinds = [_run(keeper, 1) for keeper in (arm, policy)]
    for h in (host, other):
        h.normal_top = 0.5
    kinds = [first + _run(k, 6, first=2) for first, k in zip(kinds, (arm, policy), strict=True)]
    assert kinds == [[rc.RETRAIN, rc.REFUSE], [rc.WAIT, rc.BURST]]


def test_error_triggered_goes_on_after_refusals_and_never_asks_a_person():
    host = FakeHost()
    host.candidate_better = False
    arm = ErrorTriggeredArm(_config(), host, _model(), 0)
    host.normal_top, host.attack_low = 0.9, 0.7
    assert _run(arm, 9) == [rc.RETRAIN, *[rc.REFUSE, rc.RETRAIN] * 8]
    host.per_class = 5
    assert rc.ESCALATE not in _run(arm, 40, first=10)
    assert len(host.deployed) == 1


@pytest.mark.parametrize(("months", "trainings"), [(1, 11), (3, 3)])
def test_a_schedule_retrains_on_the_first_day_of_each_period_and_needs_a_won_trial(
    months, trainings
):
    host = FakeHost()
    host.candidate_better = False
    arm = ScheduledArm(_config(), host, _model(), 0, months)
    days = [action.at_ms // DAY_MS for day in range(1, 365) for action in arm.step(day * DAY_MS)]
    starts = [str(np.datetime64(day, "D")) for day in days[::2]]
    assert host.trained == trainings == len(starts)
    assert (
        all(start.endswith("-01") for start in starts) and starts[0] == f"1970-{months + 1:02d}-01"
    )
    assert len(host.deployed) == 1  # no candidate won
    assert host.rows_read == trainings * 2 * host.per_class  # one day of labels per trial


def test_a_scheduled_model_can_be_rolled_back_like_any_other():
    host = FakeHost()
    host.normal_top, host.attack_low = 0.9, 0.7
    arm = ScheduledArm(_config(), host, _model(), 0, 1)
    kinds = _run(arm, 40)
    # the candidate always looks better here, also when it is the replaced model
    assert kinds == [rc.RETRAIN, rc.PROMOTE, rc.ROLL_BACK]
    assert [model.version for model in host.deployed] == ["old", "new-1", "old"]


# ----- trial -----


def _labelled(day, score, label):
    n = len(label)
    time = np.full(n, day * DAY_MS)
    return Labelled(np.arange(n), time, time, label, score, label, np.zeros(n, np.int16))


def _trial(per_class, days, candidate_shift, max_days=14, seed=0):
    """Outcome and length of a trial whose candidate separates the classes by `candidate_shift`."""
    rng = np.random.default_rng(seed)
    gate = {
        "min_rows_per_class": 200,
        "max_rows_per_class": 1000,
        "resamples": 500,
        "confidence": 0.975,
    }
    trial = Trial(_model(), DAY_MS, max_days, gate, 0.01)
    label = np.r_[np.zeros(per_class, np.int8), np.ones(per_class, np.int8)]
    for day in range(1, days + 1):
        score = rng.normal(size=2 * per_class) + 1.5 * label
        outcome = trial.step(
            _labelled(day, score, label),
            (day + 1) * DAY_MS,
            lambda _, rows: rng.normal(size=len(rows)) + candidate_shift * rows.label,
        )
        if outcome is not None:
            return outcome, day
    return None, days


def test_a_trial_ends_early_on_a_clear_difference_and_looks_twice_at_most():
    better, days = _trial(200, 10, candidate_shift=3.0)
    assert better.o_won and days == 1 and better.gate.n_normal == 200
    worse, days = _trial(200, 10, candidate_shift=0.2)
    assert not worse.o_won and days == 1 and worse.reason.startswith("worse on")
    equal, days = _trial(200, 10, candidate_shift=1.5, seed=4)
    assert not equal.o_won and days == 5 and equal.gate.n_normal == 1000


def test_a_trial_ends_at_its_deadline():
    unclear, days = _trial(210, 10, candidate_shift=1.5, max_days=3, seed=4)
    assert not unclear.o_won and days == 3 and unclear.gate.n_normal == 630
    starved, days = _trial(10, 10, candidate_shift=3.0, max_days=4)
    assert not starved.o_won and days == 4 and starved.gate is None


# ----- recipe -----


def _rows(n_days=20, per_day=60, seed=0):
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    time = np.sort(rng.integers(0, n_days * DAY_MS, n))
    label = (rng.random(n) < 0.3).astype(np.int8)
    x = rng.normal(size=(n, 3)).astype(np.float32)
    x[:, 0] += 3 * label
    return x, label, time, (rng.random(n) < 0.5).astype(np.int16)


PARAMS = {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 5, "verbose": -1, "n_jobs": 1}


def test_fit_model_sets_the_threshold_on_held_out_days():
    x, label, time, segment = _rows()
    model = fit_model(x, label, time, segment, 2, "1", 0.05, 5, PARAMS, seed=1)
    held = np.isin(time // DAY_MS, [2, 7, 12, 17])
    assert model.normal.rows.sum() + model.attack.rows.sum() == held.sum()
    alarms = model.predict(x[held & (label == 0)]) >= model.threshold
    assert alarms.mean() <= 0.05 and model.normal.rate.count == alarms.sum()
    assert model.recall == pytest.approx(1 - model.attack.rate.value)
    assert fit_model(x, np.zeros_like(label), time, segment, 2, "1", 0.05, 5, PARAMS, 1) is None


def test_newest_per_class_limits_each_class_on_its_own():
    _, label, time, _ = _rows()
    kept = newest_per_class(label, time, 50)
    assert (label[kept] == 0).sum() == 50 and (label[kept] == 1).sum() == 50
    assert set(kept[label[kept] == 0]) == set(np.flatnonzero(label == 0)[-50:])
    assert (np.diff(time[kept]) >= 0).all()
