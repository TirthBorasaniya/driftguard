"""Tests for the injected breaks, the measures around a break, and the whole E7 run."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from driftguard.benchmark import break_eval as e7
from driftguard.benchmark import break_metrics as around
from driftguard.benchmark import holds
from driftguard.benchmark.injected_breaks import Break, ScenarioMaker, segment_values
from driftguard.benchmark.recovery_eval import with_setting
from driftguard.benchmark.replay import Deployment, ReplayHost, Stream
from driftguard.common.clock import DAY_MS
from driftguard.common.config import load_config
from driftguard.common.render import render_headline, render_readme
from driftguard.common.results import write_results
from driftguard.common.settings import REPO_ROOT
from driftguard.data.registry import dataset_config
from driftguard.recovery.hold import CONFIRM, HOLD, RELEASE, Hold, HoldEvent, Shift
from driftguard.recovery.model import Scorer
from driftguard.recovery.segments import Segmenter
from tests.unit.streams import FEATURES, day_ms, kyoto_like, shrink

pytestmark = pytest.mark.unit
SCENARIOS = {
    "history_days": 30,
    "served_days": 45,
    "break_day": [15, 18],
    "large_share": 0.10,
    "class_share": 0.02,
    "rare_share": 0.01,
    "new_segments": ["tcp/unknown", "udp/dns"],
    "added_share": [0.3, 0.5],
    "shifted_share": [0.5, 1.0],
}


@pytest.fixture(scope="module")
def arrays():
    return kyoto_like("2008-01-01", "2008-06-01")


@pytest.fixture(scope="module")
def maker(arrays):
    segmenter = Segmenter.from_config(dataset_config("kyoto").data, FEATURES)
    return ScenarioMaker(arrays, segmenter, day_ms("2008-01-01"), day_ms("2009-01-01"), SCENARIOS)


# ----- scenarios -----


def test_every_segment_can_be_written_into_the_features(maker):
    values = segment_values(maker.segmenter)
    x = np.zeros((len(values), len(FEATURES)), dtype=np.float32)
    for i, column in enumerate(maker.segmenter.columns):
        x[:, column.index] = values[:, i]
    np.testing.assert_array_equal(maker.segmenter.codes(x), np.arange(len(values)))


@pytest.mark.parametrize("kind", ["none", "remove", "add", "shift"])
def test_a_scenario_is_reproducible_and_changes_nothing_before_the_break(maker, kind):
    made, again = maker.make(kind, 4), maker.make(kind, 4)
    assert made.injected == again.injected and made.injected.kind == kind
    np.testing.assert_array_equal(made.arrays.x, again.arrays.x)
    base, at_ms = maker.make("none", 4).arrays, made.injected.at_ms
    before, other = made.arrays.event_time < at_ms, base.event_time < at_ms
    for name in ("x", "label", "event_time"):
        ours, theirs = getattr(made.arrays, name)[before], getattr(base, name)[other]
        np.testing.assert_array_equal(ours, theirs)
    assert (np.diff(made.arrays.event_time) >= 0).all()
    assert made.start_ms + 15 * DAY_MS <= at_ms < made.start_ms + 19 * DAY_MS


def test_no_day_is_used_twice(maker, arrays):
    made = maker.make("none", 1).arrays
    assert len(made.label) == 75 * 240
    # the noise feature identifies an event
    noise = made.x[:, FEATURES.index("dst_host_count")]
    assert len(np.unique(noise)) >= 0.999 * len(noise)


def _after(maker, made):
    arrays = made.arrays
    after = arrays.event_time >= made.injected.at_ms
    segment = maker.segmenter.codes(arrays.x)[after]
    return arrays.x[after], arrays.label[after], segment


def test_a_removed_segment_falls_silent_and_the_others_stay(maker):
    for seed in range(5):
        made = maker.make("remove", seed)
        target = maker.segmenter.names.index(made.injected.segment)
        _, label, segment = _after(maker, made)
        _, base_label, base = _after(maker, maker.make("none", seed))
        assert (base == target).mean() > 0.05 and not (segment == target).any()
        np.testing.assert_array_equal(label, base_label[base != target])


def test_an_added_segment_is_normal_traffic_of_a_rare_kind(maker):
    looks = set()
    for seed in range(8):
        made = maker.make("add", seed)
        target = maker.segmenter.names.index(made.injected.segment)
        x, label, segment = _after(maker, made)
        _, base_label, base = _after(maker, maker.make("none", seed))
        added = len(label) - len(base_label)
        assert added == int(made.injected.size * len(base_label))
        assert (label == 0).sum() - (base_label == 0).sum() == added
        assert (segment == target).sum() - (base == target).sum() == added
        level = x[segment == target, FEATURES.index("count")].mean()
        assert (level > 1.5) == (made.injected.looks_like == "attack")
        looks.add(made.injected.looks_like)
    assert looks == {"normal", "attack"}


def test_a_shifted_segment_keeps_its_events_and_labels(maker):
    for seed in range(5):
        made = maker.make("shift", seed)
        injected = made.injected
        target = maker.segmenter.names.index(injected.segment)
        x, label, segment = _after(maker, made)
        base_x, base_label, base = _after(maker, maker.make("none", seed))
        np.testing.assert_array_equal(label, base_label)
        np.testing.assert_array_equal(segment, base)
        changed = (x != base_x).any(axis=1)
        value = 0 if injected.looks_like == "attack" else 1
        own = (segment == target) & (label == value)
        assert changed[own].mean() == pytest.approx(injected.size, abs=0.1)
        assert not changed[~own].any()


# ----- measures around a break -----


def _host(label, score, days=20, threshold=0.5):
    """A finished run with evenly spread events and one deployment at the start."""
    n = len(label)
    time = (np.arange(n) * days * DAY_MS) // n
    stream = Stream(score[:, None], label, time, np.zeros(n, np.int16), time, ["all"], 0)
    host = ReplayHost(stream, None)
    model = Scorer("first", lambda x: x[:, 0], threshold)
    host.log.score[:], host.log.decision[:] = score, score >= threshold
    host.deployments = [Deployment(0, "first", threshold, model)]
    return host


def test_errors_after_a_break_leave_out_what_a_person_decided():
    label = np.tile([0, 0, 0, 1], 500)
    score = np.tile([0.9, 0.1, 0.1, 0.2], 500)  # one false alarm and one miss in four events
    host = _host(label, score)
    alone = around.errors_after(host, 5 * DAY_MS, 10)
    assert (alone["false_alarms"], alone["missed"], alone["reviews"]) == (250, 250, 0)
    assert alone["false_alarms_rate"] == pytest.approx(1 / 3) and alone["missed_rate"] == 1.0
    assert (alone["events"], alone["days"]) == (1000, 10.0)
    host.review[:1000] = True  # the first ten days
    held = around.errors_after(host, 5 * DAY_MS, 10)
    assert (held["false_alarms"], held["missed"], held["reviews"]) == (125, 125, 500)
    assert held["reviews_rate"] == pytest.approx(0.5)


def test_days_that_no_model_served_do_not_count_as_errors():
    host = _host(np.tile([0, 1], 1000), np.tile([0.1, 0.9], 1000).astype(float))
    served = Stream(**{**vars(host.stream), "start": 1000})  # the first ten days are history
    host.stream = served
    host.log.decision[:1000] = 0
    before = around.errors_after(host, 5 * DAY_MS, 10)
    assert before["missed"] == 0 and before["days"] == pytest.approx(5) and before["events"] == 500
    after = around.errors_after(host, 18 * DAY_MS, 10)
    assert after["days"] == pytest.approx(2, abs=0.01)


def test_a_deployment_is_useful_only_if_it_avoids_errors_of_the_replaced_model():
    label = np.tile([0, 1], 1000)
    host = _host(label, np.tile([0.6, 0.9], 1000).astype(float))  # every normal event alarms
    models = {
        "same": Scorer("same", lambda x: x[:, 0], 0.55),
        "better": Scorer("better", lambda x: x[:, 0], 0.7),
        "worse": Scorer("worse", lambda x: x[:, 0], 0.95),
    }
    for number, (name, model) in enumerate(models.items(), 1):
        at_ms = 5 * number * DAY_MS
        host.deployments.append(Deployment(at_ms, name, model.threshold, model))
        served = host.stream.event_time >= at_ms
        host.log.decision[served] = host.log.score[served] >= model.threshold
    assert around.useful_deployments(host, 7, 0.1) == [10 * DAY_MS]
    assert around.useful_deployments(host, 7, 0.1, since_ms=11 * DAY_MS) == []


def test_a_hold_is_useful_when_its_reviews_find_enough_errors():
    def event(day, kind, part, **evidence):
        return HoldEvent(day * DAY_MS, kind, part, "", evidence)

    events = [
        event(1, HOLD, 3),
        event(2, HOLD, 7),
        event(3, CONFIRM, 7),
        event(4, RELEASE, 3, reviews=50, wrong=2),
        event(9, RELEASE, 7, reviews=200, wrong=150),
        event(12, HOLD, 3),
        event(13, RELEASE, 3, reviews=0, wrong=0),
        event(14, HOLD, 5),
    ]
    still_open = {5: Hold(5, 14 * DAY_MS, True, [1, 1, 0])}
    held = holds._results(SimpleNamespace(events=events, holds=still_open))
    assert [(h.since_ms // DAY_MS, h.part, h.reviews, h.wrong) for h in held] == [
        (1, 3, 50, 2),
        (2, 7, 200, 150),
        (12, 3, 0, 0),
        (14, 5, 3, 2),
    ]
    run = SimpleNamespace(held=held)
    assert around.useful_holds(run, 0.2) == [2 * DAY_MS, 14 * DAY_MS]


def test_the_wait_for_an_action_ends_at_the_horizon():
    times = [DAY_MS, 4 * DAY_MS, 9 * DAY_MS]
    assert around.days_until(times, 2 * DAY_MS, 30 * DAY_MS) == 2.0
    assert around.days_until(times, 5 * DAY_MS, 9 * DAY_MS) is None


def test_the_first_cause_after_the_break_counts():
    injected = Break("add", 10 * DAY_MS, "dns")
    named = [(9 * DAY_MS, "dns"), (12 * DAY_MS, "web"), (13 * DAY_MS, "dns")]
    assert e7.first_cause(named, injected, 30) == ("web", 2.0)
    assert e7.first_cause(named[:1], injected, 30) == (None, None)
    rows = [
        {"segment": "dns", "harmful": harmful, "causes": dict.fromkeys(e7.SOURCES, cause)}
        for harmful, cause in (
            (True, ("dns", 1.0)),
            (True, ("web", 2.0)),
            (False, (None, None)),
            (True, ("dns", 3.0)),
        )
    ]
    cause = e7.summarize_causes(rows)["first"]
    assert cause["right"]["value"] == 0.5 and (cause["wrong"], cause["nothing_named"]) == (1, 1)
    assert cause["harm_not_named"] == 0
    assert cause["delay_days"]["median"] == 2.0


def test_causes_need_clear_evidence():
    shifts = [(1, Shift(0, "surge", 0.9, 0, 0.9)), (2, Shift(1, "surge", 0.6, 4, 0.6))]
    run = SimpleNamespace(shifts=shifts)
    assert around.named_without_labels(run, ["mail", "web"], 0.7) == [(1, "mail")]


def test_only_labelled_holds_and_acting_policies_name_a_cause_with_labels():
    events = [HoldEvent(1, HOLD, 4, "surge", {}), HoldEvent(2, HOLD, 5, "labels", {})]
    run = SimpleNamespace(events=events)
    assert around.named_by_holds(run, ["mail", "web"]) == [(2, "web")]
    explained = {
        "false alarms": {"change": 0.1, "segments": [{"segment": "mail"}]},
        "misses": {"change": 0.3, "segments": [{"segment": "web"}]},
    }
    evidence = {"past_limits": ["false alarms", "misses"], "explanation": explained}
    actions = [
        {"at_ms": 3, "kind": "wait", "evidence": {}},
        {"at_ms": 4, "kind": "retrain", "evidence": evidence},
    ]
    assert around.named_by_policy(actions) == [(4, "web")]  # the limit that was passed by more


def _reaction(first, useful, quiet=0, harmful=True, hidden=False):
    return {
        "first_action": first,
        "first_useful_action": useful,
        "quiet_actions": quiet,
        "quiet_days": 50.0,
        "harmful": harmful,
        "hidden_attacks": hidden,
    }


def test_a_break_without_a_useful_action_counts_with_the_whole_period():
    rows = [
        _reaction(4.0, 10.0),
        _reaction(5.0, None, hidden=True),
        _reaction(None, None, hidden=True, harmful=False),
        _reaction(None, None, quiet=2, harmful=False),
    ]
    summary = e7.summarize_reactions(rows, 30)
    assert summary["harmful_breaks"] == 2
    assert summary["mean_days_to_useful_action"] == pytest.approx((10 + 30) / 2)
    assert summary["no_useful_action"]["value"] == 0.5
    assert summary["hidden_attacks"]["all"]["no_action"]["value"] == 0.5
    assert summary["hidden_attacks"]["harmful"]["no_useful_action"]["value"] == 1.0
    assert summary["quiet_actions_per_100_days"] == pytest.approx(100 * 2 / 200)


# ----- benefit -----


def test_net_benefit_charges_the_reviews():
    units = np.array([[1000.0, 30.0, 50.0, 90.0], [1000.0, 0.0, 50.0, 10.0]])
    draws = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    result = holds.benefit(units, 5, draws)
    assert result["net_per_1000_events"] == pytest.approx(1000 * (30 - 100 / 5) / 2000)
    assert result["review_yield"] == pytest.approx(0.3) and result["review_share"] == 0.05
    assert result["errors"] == 100 and result["errors_avoided"] == 30
    assert result["low"] == pytest.approx(-10, abs=1) and result["high"] == pytest.approx(20, abs=1)


def test_whether_the_hold_helps_depends_on_price_and_reviewers():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.5, size=40)
    good = np.column_stack([np.full(40, 1000.0), 15 + noise, np.full(40, 50.0), np.full(40, 99.0)])
    worse = good - np.array([0.0, 8.0, 0.0, 0.0])
    draws = np.array([np.bincount(rng.integers(0, 40, 40), minlength=40) for _ in range(300)])
    breaks = {
        "reviews_per_error": 5,
        "sensitivity": {
            "reviewers": {"good": {}, "bad": {}},
            "reviews_per_error": [2, 5, 10],
        },
    }
    units = {"0.05": good, "good": good, "bad": worse}
    result = holds.benefits({"a": (units, draws), "b": (units, draws)}, breaks)
    helps = {n: [x["helps"] for x in row.values()] for n, row in result["still_helps"].items()}
    # 15 errors avoided by 50 reviews are worth it from 3.3 reviews per error, 7 from 7.1
    assert helps == {"good": [False, True, True], "bad": [False, False, True]}
    assert list(result["variants"]) == ["0.05"]
    losing = {**units, "good": good - np.array([0.0, 14.0, 0.0, 0.0])}
    mixed = holds.benefits({"a": (units, draws), "b": (losing, draws)}, breaks)
    assert not mixed["still_helps"]["good"]["10"]["helps"]  # it has to help on both sources


@pytest.fixture(scope="module")
def surge_days():
    """Twenty days in which one part surges from the sixth on and is always decided wrongly."""
    n, parts = 400, 6
    days = []
    for number in range(20):
        part = np.tile([0, 0, 0, 1], n // 4)
        if number >= 5:
            part[::4] = 5
        labelled = tuple(np.zeros(0, dtype) for dtype in (np.int64, np.int64, np.int64, float))
        days.append(
            holds.Day(
                now_ms=number * DAY_MS,
                first=n * number,
                last=n * (number + 1),
                part=part,
                wrong=part == 5,
                counts=np.bincount(part, minlength=parts),
                labelled=labelled,
                reference=np.bincount(part, minlength=parts)[None] if number == 0 else None,
            )
        )
    return days


def _replay(served, **reviewers):
    config = copy.deepcopy(load_config(REPO_ROOT / "configs" / "segment_hold.yaml").data)
    config |= {"cap": 0.2, "surge": {"factor": 3, "min_share": 0.02}}
    return holds.replay_hold(served, config, 2, 400 * len(served), holds.Reviewers(**reviewers))


def test_slow_answers_delay_the_hold_but_do_not_enlarge_the_probe(surge_days):
    fast, slow = (_replay(surge_days, days=days) for days in (1, 3))
    per_day = [run.review.reshape(20, 400).sum(axis=1).tolist() for run in (fast, slow)]
    # surge on day 5, probe on day 6, then 20% of the 397 events up to the last one of the part
    assert per_day[0][:9] == [0] * 6 + [50, 79, 79]
    assert per_day[1][:11] == [0] * 6 + [50, 0, 0, 79, 79]
    confirmed = [
        [e.at_ms // DAY_MS for e in run.events if e.kind == CONFIRM] for run in (fast, slow)
    ]
    assert confirmed == [[7], [9]]


def test_wrong_reviewers_add_errors_of_their_own(surge_days):
    right, wrong = _replay(surge_days), _replay(surge_days, error_rate=0.1)
    assert not right.mistaken.any()
    assert wrong.mistaken.sum() == pytest.approx(0.1 * wrong.review.sum(), rel=0.35)
    rows = holds.review_days(surge_days, wrong)
    # every reviewed event was decided wrongly by the model, so a wrong answer only avoids nothing
    assert rows[:, 1].sum() == wrong.review.sum() - wrong.mistaken.sum()
    fine = [SimpleNamespace(**{**vars(d), "wrong": np.zeros(400, bool)}) for d in surge_days]
    assert holds.review_days(fine, wrong)[:, 1].sum() == -wrong.mistaken.sum()


def test_the_baseline_reviews_the_least_certain_events_every_day():
    label = np.tile([0, 1, 0, 1], 500)
    score = np.tile([0.1, 0.45, 0.2, 0.9], 500)  # the event nearest to the threshold is a miss
    host = _host(label, score)
    wrong = host.log.decision != label
    days = [
        SimpleNamespace(now_ms=d * DAY_MS, first=100 * d, last=100 * d + 100, wrong=wrong[:100])
        for d in range(20)
    ]
    spent = holds.nearest_threshold_days(host, days, 0.055)
    assert spent[:, 2].sum() == 110 and set(spent[:, 2]) == {5.0, 6.0}
    np.testing.assert_array_equal(spent[:, 1], spent[:, 2])


# ----- the whole run -----


def small_configs():
    """Both evaluation configs, for a stream of a few hundred events per day."""
    config, breaks = (
        copy.deepcopy(load_config(REPO_ROOT / "configs" / "eval" / f"{name}.yaml").data)
        for name in ("e6", "e7")
    )
    config |= {"label_delay": {"min": 50, "max": 300}, "tuning": {"years": [2008]}}
    config["seeds"] = {"tuning": [1, 2]}
    config["metrics"]["bootstrap"]["resamples"] = 200
    config["metrics"]["min_rows_per_class"] = 20
    breaks |= {"years": [2008], "scenarios": SCENARIOS, "break_days": 20}
    breaks["bootstrap"]["resamples"] = 200
    breaks["tuning"] = {"first_seed": 1, "kinds": {"none": 1, "add": 2, "shift": 1}}
    breaks["test"] = {"first_seed": 50, "kinds": {"none": 2, "remove": 2, "add": 3, "shift": 3}}
    breaks["grid"] = {"surge": {"factor": [3, 5]}, "evidence": {"blame": [0.7]}}
    return config, breaks


@pytest.fixture(scope="module")
def small_runs():
    """Shrink every evaluation, and serve the stream from February 2008 on."""
    original = e7.BreakEvaluation.__init__

    def small(self, *args):
        original(self, *args)
        shrink(self.recovery)
        self.recovery.start_ms = day_ms("2008-02-01")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(e7.BreakEvaluation, "__init__", small)
        yield


@pytest.fixture(scope="module")
def results(arrays, small_runs):
    config, breaks = small_configs()
    evaluation = e7.BreakEvaluation(config, breaks, arrays, None)
    hold = {"surge": {"factor": 3}, "evidence": {"blame": 0.7}}
    tuning = {
        "chosen": {"wait": {"confirm_days": 3}},
        "chosen_hold": hold,
        "policy_config": evaluation.recovery.policy,
        "hold_config": with_setting(evaluation.hold_config, hold),
    }
    return e7.run_e7(config, breaks, tuning, 2, arrays)


def test_the_run_reports_the_policy_with_and_without_a_hold_and_the_previous_choice(results):
    assert results["causes"]["all"]["first"]["right"]["n"] == 8
    assert set(results["after_break"]) == {"all", "remove", "add", "shift"}
    assert set(results["reactions"]) == {"previous", "policy", "policy_hold"}
    waits = {n: r["mean_days_to_useful_action"] for n, r in results["reactions"].items()}
    assert waits["policy_hold"] <= waits["policy"] <= 20
    assert len({r["harmful_breaks"] for r in results["reactions"].values()}) == 1
    caps = ["0.02", "0.05", "0.1"]
    assert list(results["variants"]) == [*caps, "nearest_threshold"]
    for source in ("injected", "real_years"):
        shares = [results["variants"][cap][source]["review_share"] for cap in caps]
        assert shares == sorted(shares) and shares[-1] <= 0.1
        same = results["variants"]["nearest_threshold"][source]["review_share"]
        assert same == pytest.approx(shares[1], rel=0.05)
    helps = results["still_helps"]
    assert results["hold_helps"] == helps["right, next day"]["5"]["helps"]
    good, bad = (helps[n]["5"]["injected"]["review_yield"] for n in list(helps)[:2])
    assert bad < good


def test_an_added_segment_is_named_without_labels_within_days(results):
    cause = results["causes"]["add"]["without_labels"]
    assert cause["right"]["value"] == 1.0 and cause["delay_days"]["median"] <= 2.0


def test_the_readme_block_and_headline_come_from_the_results_file(results, tmp_path):
    write_results("e7_injected_breaks", results, None, results_dir=tmp_path)
    marker = "<!-- results:e7_injected_breaks:start -->\n<!-- results:e7_injected_breaks:end -->\n"
    text = render_readme(marker, tmp_path)
    assert "10 test scenarios" in text and "| Segment added | 3 | 100% [44%, 100%], " in text
    assert "| Earlier choice: window_days 180" in text and "| Policy with segment hold |" in text
    assert "Same reviews nearest the threshold, 2008 to 2010" in text
    assert "| Reviewers 10% wrong, after 3 days |" in text
    headline = render_headline(tmp_path)
    assert "of 8 breaks named rightly" in headline
    # the mean counts breaks without a useful action, which a median of the actions leaves out
    waits = results["reactions"]["policy_hold"]["mean_days_to_useful_action"]
    assert f"(20 if none): {waits:.1f} with the segment hold" in headline
