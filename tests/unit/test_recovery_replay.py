"""Tests for the E6 replay: no use of the future, the arms, the metrics, and the frozen protocol."""

import copy
from dataclasses import replace

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from driftguard.benchmark import recovery_eval as e6
from driftguard.benchmark import recovery_metrics as metrics
from driftguard.benchmark.replay import NEVER, ReplayHost, Stream, replay
from driftguard.common.config import load_config
from driftguard.common.render import E6_ARMS, render_headline, render_readme
from driftguard.common.results import write_results
from driftguard.common.settings import REPO_ROOT
from driftguard.data.kyoto import EventArrays
from driftguard.data.registry import dataset_config, feature_names
from driftguard.recovery.controller import ESCALATE, PROMOTE, RETRAIN
from driftguard.recovery.model import DAY_MS
from driftguard.recovery.quality import recall_at_budget

pytestmark = pytest.mark.unit
CONFIGS = REPO_ROOT / "configs"
FEATURES = feature_names("kyoto")
ARMS = tuple(E6_ARMS)
TREES = {
    "n_estimators": 15,
    "num_leaves": 7,
    "min_child_samples": 5,
    "learning_rate": 0.2,
    "verbose": -1,
    "n_jobs": 1,
    "deterministic": True,
    "force_col_wise": True,
}


def _day(date):
    return int(np.datetime64(date, "ms").astype(np.int64))


def _events(first, last, per_day=240, break_date=None, seed=0):
    """
    A small Kyoto-like stream; from `break_date` on, mail stops and DNS looks like old attacks.
    """
    rng = np.random.default_rng(seed)
    days = np.arange(_day(first), _day(last), DAY_MS)
    n = len(days) * per_day
    time = np.sort(np.repeat(days, per_day) + rng.integers(0, DAY_MS, n))
    label = (rng.random(n) < 0.35).astype(np.int8)
    x = np.zeros((n, len(FEATURES)), dtype=np.float32)
    vocabulary = dataset_config("kyoto")["vocabularies"]
    x[:, FEATURES.index("protocol")] = vocabulary["protocol"].index("tcp")
    service = np.where(label == 1, "ssh", "smtp").astype(object)
    level = rng.normal(size=n) + 3 * label
    if break_date is not None:
        new = (time >= _day(break_date)) & (label == 0)
        service[new] = "dns"
        x[new, FEATURES.index("protocol")] = vocabulary["protocol"].index("udp")
        level[new] += 4
        x[time >= _day(break_date), FEATURES.index("same_srv_rate")] = 0.5
    codes = {name: i for i, name in enumerate(vocabulary["service"])}
    # the service is noisy, so that it does not give the label away
    noise = rng.random(n) < 0.2
    service[noise] = "other"
    x[:, FEATURES.index("service")] = [codes[name] for name in service]
    x[:, FEATURES.index("count")] = level
    x[:, FEATURES.index("dst_host_count")] = rng.normal(size=n)
    x[:, FEATURES.index("src_bytes_bin")] = np.where(service == "dns", 1 + label, 0)
    return EventArrays(FEATURES, x, label, time)


@pytest.fixture(scope="module")
def config():
    data = copy.deepcopy(load_config(CONFIGS / "eval" / "e6.yaml").data)
    data["label_delay"] = {"min": 50, "max": 300}
    data["metrics"]["bootstrap"]["resamples"] = 200
    data["metrics"]["min_rows_per_class"] = 20
    return data


@pytest.fixture(scope="module")
def evaluation(config):
    return _evaluation(config, _events("2007-10-01", "2008-06-01", break_date="2008-03-10"))


def _evaluation(config, arrays, years=(2008,)):
    return _shrink(e6.Evaluation(config, list(years), arrays))


def _shrink(evaluation):
    """Fit the configs to a stream of a few hundred events per day."""
    evaluation.live = copy.deepcopy(evaluation.live)
    evaluation.live["model"]["lightgbm"] = TREES
    evaluation.live["drift_policy"] |= {"month_close_after_events": 50, "min_labeled": 100}
    evaluation.live["drift_policy"] |= {"debounce_windows": 1, "cooldown_windows": 0}
    evaluation.live["rollout"] |= {"shadow_min_labeled": 300, "bootstrap_resamples": 100}
    evaluation.policy = e6.with_setting(
        evaluation.policy,
        {
            "window": {"min_rows_per_class": 60},
            "gate": {"min_rows_per_class": 60, "resamples": 300},
        },
    )
    return evaluation


def _run(evaluation, arm, seed=1):
    stream, first, seed = evaluation.start(seed)
    trainer = evaluation.trainer(stream, evaluation.policy, seed)
    return evaluation.run(arm, evaluation.policy, trainer, first)


# ----- replay -----


@pytest.mark.parametrize("arm", ARMS)
def test_no_arm_uses_anything_from_the_future(config, evaluation, arm):
    """Replace every event after a cut-off; decisions, models, and actions before it stay equal."""
    cut_ms = _day("2008-04-15")
    arrays = evaluation.arrays
    after = arrays.event_time >= cut_ms
    rng = np.random.default_rng(9)
    x, label, time = arrays.x.copy(), arrays.label.copy(), arrays.event_time.copy()
    x[after] = rng.permutation(x[after])
    label[after] = 1 - label[after]
    time[after] = np.sort(rng.integers(cut_ms, time[-1], after.sum()))
    changed = _evaluation(config, EventArrays(FEATURES, x, label, time))

    (host, actions), (other, other_actions) = _run(evaluation, arm), _run(changed, arm)
    before = slice(host.stream.start, int(np.argmax(after)))
    for name in ("score", "decision", "segment", "model"):
        np.testing.assert_array_equal(
            getattr(host.log, name)[before], getattr(other.log, name)[before]
        )
    deployed = [[d for d in h.deployments if d.at_ms <= cut_ms] for h in (host, other)]
    assert deployed[0] == deployed[1]
    taken = [[a for a in log if a["at_ms"] <= cut_ms] for log in (actions, other_actions)]
    assert repr(taken[0]) == repr(taken[1])
    if arm != "static":
        assert host.trained_at[0] < cut_ms  # the arm did act on what it saw before the cut-off


def test_the_policy_recovers_from_a_break_and_names_its_cause(evaluation):
    host, actions = _run(evaluation, "policy")
    after = [a for a in actions if a["at_ms"] >= _day("2008-03-10")]
    retrain = next(a for a in after if a["kind"] == RETRAIN)
    assert "udp/dns" in retrain["reason"]
    assert retrain["at_ms"] <= _day("2008-03-20")
    assert PROMOTE in [a["kind"] for a in after]
    static, _ = _run(evaluation, "static")
    first, last = np.searchsorted(host.stream.event_time, [_day("2008-05-01"), _day("2008-06-01")])
    late = [metrics.quality(h, first, last, 0.01, 20)["roc_auc"] for h in (host, static)]
    assert late[0] > 0.95 and late[0] > late[1] + 0.1


def test_a_stream_without_a_break_changes_nothing(config):
    evaluation = _evaluation(config, _events("2007-10-01", "2008-06-01", seed=3))
    host, actions = _run(evaluation, "policy")
    assert len(host.deployments) == 1
    assert not {RETRAIN, ESCALATE} & {a["kind"] for a in actions}


@pytest.mark.parametrize("arm", ARMS)
def test_months_with_hardly_any_normal_traffic_do_not_stop_a_run(config, arm):
    """From March on only one event in 200 is normal, April has none, and five days are missing."""
    arrays = _events("2007-10-01", "2008-06-01", seed=4)
    time, label = arrays.event_time, arrays.label
    rare = np.random.default_rng(0).random(len(label)) < 0.005
    late = time >= _day("2008-03-01")
    label[late] = np.where(rare[late], 0, 1)
    label[(time >= _day("2008-04-01")) & (time < _day("2008-05-01"))] = 1
    keep = (time < _day("2008-05-10")) | (time >= _day("2008-05-15"))
    arrays = EventArrays(FEATURES, arrays.x[keep], label[keep], time[keep])
    evaluation = _evaluation(config, arrays)
    host, actions = _run(evaluation, arm)
    run = evaluation.measure(host, arm, 1, [2008])
    april = next(month for month in run.months if month["month"] == "2008-04")
    assert april["roc_auc"] is None and april["left_out"] == 1.0
    assert np.isnan(run.draws["roc_auc"][:, 3]).all() and np.isfinite(run.mean("roc_auc"))
    if arm == "policy":
        assert ESCALATE in [action["kind"] for action in actions]


def test_labels_are_read_only_after_they_arrive(evaluation):
    stream = evaluation.stream(1)
    now = _day("2008-02-01")
    known = stream.known(now - 30 * DAY_MS, now)
    assert (stream.label_time[known] <= now).all() and (stream.event_time[known] < now).all()
    assert (stream.label_time > stream.event_time).mean() > 0.99
    assert (stream.label_time[-50:] == NEVER).all()


def test_a_sampled_read_limits_each_class_and_counts_what_it_used(evaluation):
    stream, first, seed = evaluation.start(1)
    trainer = evaluation.trainer(stream, evaluation.policy, seed)
    host = ReplayHost(stream, trainer, rows_per_class=20, seed=seed)
    host.deploy(first, stream.start_ms)
    replay(host, lambda now_ms: None)
    rows = host.read(_day("2008-02-01"), _day("2008-02-02"))
    assert np.bincount(rows.label).tolist() == [20, 20]
    assert host.used.sum() == 40
    again = host.read(_day("2008-02-01"), _day("2008-02-02"))
    np.testing.assert_array_equal(rows.keys, again.keys)


# ----- metrics -----


def _served(label, score, model, days=30):
    """A finished host whose events were scored by the given models."""
    n = len(label)
    time = _day("2008-01-01") + (np.arange(n) * days * DAY_MS) // n
    segment = np.zeros(n, np.int16)
    stream = Stream(np.zeros((n, 1)), label, time, segment, time, ["all"], 0)
    host = ReplayHost(stream, None)
    host.log.score[:], host.log.model[:] = score, model
    host.log.decision[:] = score > 1
    host.log.models = ["a", "b"]
    host.deployments = []
    return host


def test_models_with_different_score_scales_are_compared_within_themselves():
    rng = np.random.default_rng(0)
    label = (rng.random(4000) < 0.4).astype(np.int8)
    model = (np.arange(4000) >= 1500).astype(np.int16)
    score = rng.normal(size=4000) + 2 * label
    host = _served(label, np.where(model == 1, score + 100, score), model)
    result = metrics.quality(host, 0, 4000, 0.01, min_rows=20)
    parts = [roc_auc_score(label[model == m], score[model == m]) for m in (0, 1)]
    assert min(parts) <= result["roc_auc"] <= max(parts) and result["models"] == 2
    assert result["left_out"] == 0.0
    small = metrics.quality(host, 0, 4000, 0.01, min_rows=2000)
    assert small["roc_auc"] is None and small["left_out"] == 1.0


@pytest.mark.parametrize("share", [0.05, 0.5, 0.97])
def test_resampled_quality_matches_the_exact_values_without_resampling(share):
    rng = np.random.default_rng(1)
    label = (rng.random(20_000) < share).astype(np.int8)
    score = np.round(rng.normal(size=20_000) + 1.8 * label, 2)  # ties on purpose
    day = rng.integers(0, 30, 20_000)
    draws = np.ones((1, 30), dtype=np.float32)
    wins, pairs, caught, attacks = metrics.resampled_quality(label, score, day, draws, 0.01)
    assert wins[0] / pairs[0] == pytest.approx(roc_auc_score(label, score), abs=2e-3)
    exact = recall_at_budget(label, score, 0.01)
    assert caught[0] / attacks[0] == pytest.approx(exact, abs=1e-2)


def test_day_draws_keep_the_number_of_days_and_draw_blocks():
    draws = metrics.day_draws(30, 7, 500, np.random.default_rng(0))
    assert draws.shape == (500, 30) and (draws.sum(axis=1) == 30).all()
    assert draws.mean() == pytest.approx(1.0)
    neighbours = np.corrcoef(draws[:, 10], draws[:, 11])[0, 1]
    assert neighbours > 0.5 > abs(np.corrcoef(draws[:, 3], draws[:, 18])[0, 1])


def _arm_run(roc_auc, spread=0.001, seed=0):
    rng = np.random.default_rng(seed)
    names = ("roc_auc", "recall")
    months = [{"month": f"2008-{m:02d}", **dict.fromkeys(names, roc_auc)} for m in range(1, 13)]
    draws = roc_auc + rng.normal(0, spread, size=(400, 12))
    return metrics.ArmRun("arm", seed, months, dict.fromkeys(names, draws))


@pytest.mark.parametrize(
    ("ours", "spread", "verdict"),
    [
        (0.97, 0.001, "better"),
        (0.95, 0.001, "tie"),
        (0.945, 0.001, "worse, within margin"),
        (0.90, 0.001, "worse"),
        (0.95, 0.2, "unclear"),
    ],
)
def test_the_verdict_follows_the_interval(ours, spread, verdict):
    runs = [
        [_arm_run(auc, spread, seed) for seed in (i, i + 1)] for i, auc in ((0, ours), (9, 0.95))
    ]
    result = metrics.compare(runs[0], runs[1], "roc_auc", seed=0, margin=0.01)
    assert result["verdict"] == verdict
    # a rate of the served decisions has no margin: it is only higher or lower
    served = metrics.compare(runs[0], runs[1], "recall", seed=0)["verdict"]
    names = {"better": "higher", "tie": "no clear difference", "unclear": "no clear difference"}
    assert served == names.get(verdict, "lower")
    assert result["difference"] == pytest.approx(ours - 0.95)
    assert result["low"] < result["high"]


def test_the_break_is_the_first_day_of_the_new_mix(evaluation):
    stream = evaluation.stream(1)
    found = metrics.break_day(stream, "2008-03", before_days=28, after_days=3)
    assert abs(found - _day("2008-03-10")) <= 2 * DAY_MS
    quiet = (stream.event_time >= _day("2008-03-02")) & (stream.event_time < _day("2008-03-07"))
    without = replace(stream, label=np.where(quiet, 1, stream.label))
    # days without normal traffic say nothing about its mix
    assert metrics.break_day(without, "2008-03", before_days=28, after_days=3) == found


def test_recovery_time_counts_days_until_the_target_is_reached(evaluation):
    settings = {"min_rows_per_class": 20, "recovery": {"window_days": 7, "horizon_days": 40}}
    policy, _ = _run(evaluation, "policy")
    static, _ = _run(evaluation, "static")
    at_ms = _day("2008-03-10")
    days = metrics.recovery_days(policy, at_ms, 0.95, 0.01, settings)
    assert days is not None and 0 < days < 25
    assert metrics.recovery_days(static, at_ms, 0.95, 0.01, settings) is None
    assert metrics.recovery_days(static, _day("2008-02-01"), 0.9, 0.01, settings) == 0


# ----- protocol -----


def test_the_grid_keeps_its_blocks():
    settings = e6.grid({"limits": {"a": [1, 2]}, "wait": {"b": [3, 4]}})
    assert settings[0] == {"limits": {"a": 1}, "wait": {"b": 3}} and len(settings) == 4
    policy = {"limits": {"a": 0, "c": 5}, "wait": {"b": 0}, "other": 1}
    merged = e6.with_setting(policy, settings[-1])
    assert merged == {"limits": {"a": 2, "c": 5}, "wait": {"b": 4}, "other": 1}
    assert policy["limits"]["a"] == 0


def test_the_policy_setting_with_the_fewest_changes_wins_among_equals():
    rows = [
        {"name": "busy", "roc_auc": 0.990, "model_changes": 20},
        {"name": "calm", "roc_auc": 0.987, "model_changes": 6},
        {"name": "calm but worse", "roc_auc": 0.986, "model_changes": 6},
        {"name": "too bad", "roc_auc": 0.950, "model_changes": 1},
    ]
    assert e6.choose_policy(rows, 0.990, 0.005)["name"] == "calm"
    assert e6.choose_policy(rows, 0.999, 0.005)["name"] == "busy"
    assert e6.choose_recipe(rows)["name"] == "busy"


def test_the_final_stage_refuses_anything_that_is_not_committed():
    policy = {"limits": {"a": 1}, "wait": {"b": 2}}
    metrics = {"chosen": {"limits": {"a": 1}}, "policy_config": copy.deepcopy(policy)}
    doc = {"config_sha256": "x", "metrics": metrics}
    e6.check_frozen("x", policy, doc, dirty=False, tracked=True)
    for changed in (
        {"tuning_doc": None},
        {"tracked": False},
        {"config_sha256": "y"},
        {"dirty": True},
        {"policy": {"limits": {"a": 3}, "wait": {"b": 2}}},
        {"policy": {"limits": {"a": 1}, "wait": {"b": 5}}},
    ):
        arguments = {
            "config_sha256": "x",
            "policy": policy,
            "tuning_doc": doc,
            "dirty": False,
            "tracked": True,
        }
        with pytest.raises(ValueError):
            e6.check_frozen(**{**arguments, **changed})


def test_the_tuning_years_end_before_the_report_years(config):
    assert max(config["tuning"]["years"]) < min(config["report"]["years"])
    assert max(config["history_years"]) < min(config["tuning"]["years"])
    policy = load_config(CONFIGS / "recovery_policy.yaml").data
    for name in ("recipe", "policy"):
        for setting in e6.grid(config["grid"][name]):
            for block, values in setting.items():
                assert set(values) <= set(policy[block])


@pytest.fixture(scope="module")
def results(config):
    """Both stages on a small stream: tuned on 2008, reported on early 2009."""
    config = copy.deepcopy(config)
    config["tuning"] = {"years": [2008], "breaks": ["2008-05"]}
    config["report"] = {"years": [2009], "breaks": ["2009-02"]}
    config["seeds"] = {"tuning": [1, 2], "final": [1, 2], "sensitivity": [1]}
    config["grid"] = {
        "recipe": {"training": {"window_days": [30, 60]}},
        "policy": {"limits": {"false_alarm_rate": [0.03]}, "wait": {"confirm_days": [2, 3]}},
    }
    early = _events("2007-11-01", "2009-01-01", per_day=120, break_date="2008-05-10")
    late = _events("2009-01-01", "2009-04-01", per_day=120, break_date="2009-01-01", seed=5)
    late.label[late.event_time >= _day("2009-02-10")] ^= 1
    joined = [np.concatenate(pair) for pair in ((early.x, late.x), (early.label, late.label))]
    time = np.concatenate([early.event_time, late.event_time])
    everything = EventArrays(FEATURES, *joined, time)
    original = e6.Evaluation.__init__

    def small(self, *args):
        original(self, *args)
        _shrink(self)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(e6.Evaluation, "__init__", small)
        tuning = e6.tune(config, 2, early)
        return tuning, e6.final(config, tuning, 2, everything)


def test_tuning_reports_every_setting_and_picks_one_of_them(results):
    tuning, _ = results
    assert [len(tuning[name]) for name in ("recipes", "policies")] == [2, 2]
    assert tuning["chosen"] in [row["setting"] for row in tuning["policies"]]
    best = max(tuning["recipes"], key=lambda row: row["roc_auc"])
    assert tuning["chosen"]["training"] == best["setting"]["training"]
    assert tuning["policy_config"] == e6.with_setting(tuning["policy_config"], tuning["chosen"])
    assert 0 < tuning["targets"]["roc_auc"] < 1


def test_the_final_stage_reports_both_periods_and_every_setting(results):
    _, final = results
    assert set(final["periods"]) == {"tuning", "report"}
    report = final["periods"]["report"]
    assert set(report["arms"]) == set(ARMS) == set(report["per_month"])
    assert report["arms"]["static"]["model_changes"] == 0
    assert report["arms"]["monthly"]["model_changes"] == 3
    assert [row["period"] for row in report["per_month"]["policy"]] == [
        "2009-01",
        "2009-02",
        "2009-03",
    ]
    assert set(report["against"]["monthly"]) == set(ARMS) - {"monthly"}
    assert set(report["against"]["error_triggered"]) == {"policy"}
    assert set(report["against"]["error_triggered"]["policy"]) == set(metrics.COMPARED)
    assert {arm: len(rows) for arm, rows in final["sensitivity"].items()} == {
        "monthly": 2,
        "policy": 2,
        "error_triggered": 1,
    }
    counts = [row["false_alarms"] for row in report["arms"].values()]
    assert min(counts) >= 0 and max(counts) > 0
    assert final["actions"] and {"at_ms", "kind", "reason", "evidence"} == set(final["actions"][0])
    assert all(len(days) == 1 for days in report["recovery_days"]["policy"])


def test_the_readme_table_shows_what_the_results_file_holds(results, tmp_path):
    _, final = results
    write_results("e6_recovery", final, CONFIGS / "eval" / "e6.yaml", results_dir=tmp_path)
    readme = "<!-- results:e6_recovery:start -->\n<!-- results:e6_recovery:end -->\n"
    text = render_readme(readme, tmp_path)
    arms = final["periods"]["report"]["arms"]
    for arm, name in E6_ARMS.items():
        assert f"| {name} | {arms[arm]['roc_auc']:.3f} |" in text
    for reference in ("monthly", "error_triggered"):
        assert f"Difference from *{E6_ARMS[reference]}*" in text
        compared = final["periods"]["report"]["against"][reference]["policy"]
        for value in ("roc_auc", "false_alarm_rate"):
            assert f"], {compared[value]['verdict']} |" in text
    assert "| 2009 |" in text and "window_days 30" in text
    assert text.count("confirm_days") == 3  # the chosen settings and both rows of the grid
    assert "Recovery policy versus monthly retraining" in render_headline(tmp_path)

    # the columns of the recovery table follow the arms, whatever their order in the file
    report = copy.deepcopy(final)
    days = report["periods"]["report"]["recovery_days"]
    for number, arm in enumerate(reversed(E6_ARMS)):
        days[arm] = [{"2009-02-09": number}] * 2
    report["periods"]["report"]["recovery_days"] = dict(sorted(days.items()))
    write_results("e6_recovery", report, None, results_dir=tmp_path)
    assert "| 2009-02-09 | 6 | 5 | 4 | 3 | 2 | 1 | 0 |" in render_readme(readme, tmp_path)


def test_threads_do_not_change_a_run(evaluation):
    alone = [_run(evaluation, "policy", seed)[0] for seed in (1, 2)]
    together = e6.in_threads(lambda seed: _run(evaluation, "policy", seed)[0], (1, 2), 2)
    for one, other in zip(alone, together, strict=True):
        np.testing.assert_array_equal(one.log.score, other.log.score)
        assert one.deployments == other.deployments
