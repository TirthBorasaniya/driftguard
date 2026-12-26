"""Tests for E9: reviews under the cap, both comparisons, intervals, and the closed test days."""

import copy

import numpy as np
import pytest

from driftguard.benchmark import unknown_attacks as e9
from driftguard.common.clock import DAY_MS, MINUTE_MS
from driftguard.common.config import load_config
from driftguard.common.render import render_headline, render_readme
from driftguard.common.results import write_results
from driftguard.common.settings import REPO_ROOT
from driftguard.data.registry import dataset_config

pytestmark = pytest.mark.unit
CONFIGS = REPO_ROOT / "configs"
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]
MONDAY_MS = 1_499_040_000_000


def _config():
    return copy.deepcopy(load_config(CONFIGS / "eval" / "e9.yaml").data)


# ----- protocol -----


def test_the_run_uses_the_settings_of_the_live_stack():
    settings = e9.Settings.load(_config())
    assert settings.novelty == load_config(CONFIGS / "novelty.yaml").data
    assert settings.cap == load_config(CONFIGS / "segment_hold.yaml").data["cap"] == 0.05
    assert settings.policy["false_alarm_budget"] == settings.novelty["budget"] == 0.001
    assert settings.policy["training"]["holdout"] == {"every": 5, "block_minutes": 10}
    assert _config()["dataset"] in settings.novelty["sources"]


def test_no_test_day_takes_part_in_the_choice_and_every_training_day_does():
    plan = _config()
    used = {day for fold in plan["tuning"]["folds"] for day in (*fold["train"], fold["test"])}
    assert used == set(plan["test"]["train"]) and not used & set(plan["test"]["days"])
    assert [*plan["test"]["train"], *plan["test"]["days"]] == dataset_config("cicids2017")[
        "day_order"
    ]
    assert set(plan["detectors"]) == set(e9.DETECTORS) and plan["detectors"][0] == "both_parts"


# ----- reviews -----


def _traffic(event_time, label=None, family=None, attempted=None, x=None):
    n = len(event_time)
    label = np.zeros(n, dtype=np.int8) if label is None else np.asarray(label, dtype=np.int8)
    return e9.Traffic(
        x=np.zeros((n, 1), dtype=np.float32) if x is None else x,
        label=label,
        family=np.where(label == 1, "attack", "BENIGN") if family is None else np.array(family),
        attempted=np.zeros(n, dtype=bool) if attempted is None else attempted,
        event_time=np.asarray(event_time, dtype=np.int64),
    )


def test_every_day_has_its_own_cap():
    time = np.concatenate([np.arange(1000), DAY_MS + np.arange(1000)])
    review = e9.in_order(time, np.ones(2000, dtype=bool), 0.05)
    assert review[:1000].sum() == review[1000:].sum() == 50
    assert np.flatnonzero(review[1000:])[0] == 19  # the quota of the first day is gone


def test_the_nearest_events_are_the_passed_ones_with_the_highest_scores():
    score = np.array([0.1, 0.9, 0.3, 0.3, 0.2, 0.05])
    passed = np.array([True, False, True, True, True, True])
    block = np.array([0, 0, 0, 0, 1, 1])
    review = e9.nearest(score, passed, block, np.array([1, 5]))
    # equal scores: the earlier event; a block with fewer events gives all it has
    np.testing.assert_array_equal(np.flatnonzero(review), [2, 4, 5])


def test_both_comparisons_get_as_many_reviews_as_the_detector():
    rng = np.random.default_rng(0)
    time = np.sort(rng.integers(0, 2 * DAY_MS, 20_000))
    traffic, score = _traffic(time), rng.random(20_000)
    scored = e9.Scored({}, {e9.ALONE: score})
    passed = score < 0.99
    sent = passed & (time > DAY_MS // 2) & (time < DAY_MS * 0.6) & (rng.random(20_000) < 0.5)
    sent |= passed & (time > DAY_MS) & (rng.random(20_000) < 0.02)
    reviews = e9.compared_reviews(traffic, scored, passed, sent, 10)
    block, day = traffic.blocks(10), time // DAY_MS
    same, evenly = reviews[e9.SAME_TIME], reviews[e9.EVENLY]
    np.testing.assert_array_equal(np.bincount(block[same]), np.bincount(block[sent]))
    for number in (0, 1):
        assert evenly[day == number].sum() == pytest.approx(sent[day == number].sum(), abs=1)
    # the surge of the first day is spread over all of its hours
    first = np.bincount((time[evenly & (day == 0)] // (DAY_MS // 8)).astype(int), minlength=8)
    assert first.min() > 0.6 * first.mean()
    assert not (same & ~passed).any() and not (evenly & ~passed).any()
    assert score[same].mean() > score[sent].mean()


# ----- intervals and criteria -----


def test_differences_are_paired_and_tell_when_one_attack_makes_them():
    rng = np.random.default_rng(1)
    time = np.sort(rng.integers(0, 60 * MINUTE_MS, 6000))
    family = np.array([f"attack {i % 3}" for i in range(6000)])
    traffic = _traffic(time, np.ones(6000), family)
    shares = e9.FamilyShares(traffic, 2, {**_config()["bootstrap"], "resamples": 500})
    base = [rng.random(6000) < 0.3 for _ in range(2)]
    better = [one | ((family == "attack 1") & (rng.random(6000) < 0.6)) for one in base]
    result = e9.difference(shares(better), shares(base), shares.families)
    assert result["low"] < result["difference"] < result["high"]
    # 0.7 * 0.6 on one of three families
    assert result["low"] > 0.10 and result["high"] < 0.18
    assert result["without_one_family"] == {"difference": 0.0, "family": "attack 1"}
    same = e9.difference(shares(base), shares(base), shares.families)
    assert same["low"] == same["high"] == 0


@pytest.mark.parametrize(
    ("change", "failed"),
    [
        ({}, None),
        ({"against": {e9.EVENLY: {"low": -0.01}}}, "finds_more"),
        (
            {"against": {e9.SAME_TIME: {"without_one_family": {"difference": 0.0}}}},
            "not_one_attack",
        ),
        ({"benefit": {e9.DETECTOR: {"low": -1.0}}}, "worth_the_reviews"),
    ],
)
def test_the_detector_helps_only_if_every_criterion_holds(change, failed):
    good = {"low": 0.1, "without_one_family": {"difference": 0.05}}
    against = {arm: {**good, **change.get("against", {}).get(arm, {})} for arm in e9.NEAREST}
    benefit = {e9.DETECTOR: {"low": 1.0, **change.get("benefit", {}).get(e9.DETECTOR, {})}}
    result = e9.criteria({"against": against, "benefit": benefit})
    assert result["helps"] == (failed is None)
    assert [name for name in result if not result[name] and name != "helps"] == (
        [failed] if failed else []
    )


# ----- whole run on small days -----


def small_day(day):
    """Two pairs of columns that move together, and per day one attack unlike all the others."""
    number = DAYS.index(day)
    rng = np.random.default_rng(number)
    n = 9000
    x = rng.lognormal(0, 1, (n, 8)).astype(np.float32)
    for first in (0, 4):
        x[:, first + 1] = x[:, first] * rng.uniform(0.9, 1.1, n)
    time = MONDAY_MS + number * DAY_MS + np.sort(rng.integers(0, 8 * 60 * MINUTE_MS, n))
    label = np.zeros(n, dtype=np.int8)
    if number:
        minute = (time % DAY_MS) // MINUTE_MS
        own = (minute >= 200) & (minute < 260) & (rng.random(n) < 0.5)
        label[own] = 1
        if number in (1, 4):  # a value that no normal event reaches, in a column of its own
            x[own, 2 if number == 1 else 6] = 1e4
        else:  # ordinary values that do not belong together, in a pair of its own
            first = 0 if number == 2 else 4
            x[own, first], x[own, first + 1] = 4, 0.3
    attempted = (label == 0) & (rng.random(n) < 0.001)
    family = np.where(label == 1, f"attack of {day}", "BENIGN")
    return _traffic(time, label, family, attempted, x)


@pytest.fixture(scope="module")
def settings():
    config = _config()
    config["tuning"]["seeds"], config["test"]["seeds"] = [1], [1, 2]
    config["isolation_forest"] |= {"n_estimators": 20, "max_samples": 256}
    config["latency"] = {"events": 64, "calls": 5}
    config["bootstrap"]["resamples"] = 200
    loaded = e9.Settings.load(config)
    loaded.lightgbm["n_estimators"] = 20
    loaded.novelty["budget"] = 0.01
    loaded.novelty["combination"] |= {"rows": 10_000, "n_estimators": 40}
    loaded.novelty["extreme"]["largest"] = 2
    return loaded


@pytest.fixture(scope="module")
def result(settings):
    opened, told = [], []

    def load(day):
        opened.append(day)
        return small_day(day)

    metrics = e9.run_e9(settings, load, workers=2, say=told.append)
    return metrics, opened, told


def test_the_test_days_are_opened_after_the_choice(result):
    metrics, opened, told = result
    first = min(opened.index(day) for day in ("thursday", "friday"))
    assert set(opened[:first]) == {"monday", "tuesday", "wednesday"}
    assert metrics["choice"]["chosen"] == "both_parts"
    assert set(metrics["choice"]["detectors"]) == set(e9.DETECTORS)
    assert len(told) == 2 + 2 + 1  # folds, seeds of the test, summary


def test_a_different_choice_keeps_the_test_days_closed(settings, monkeypatch):
    opened = []

    def load(day):
        opened.append(day)
        return small_day(day)

    chosen = {"detectors": {}, "chosen": "isolation_forest"}
    monkeypatch.setattr(e9, "summarize_choice", lambda runs, budget: chosen)
    monkeypatch.setattr(e9, "score_seed", lambda *args: None)
    monkeypatch.setattr(e9, "flagged_shares", lambda *args: {})
    with pytest.raises(ValueError, match="stay closed"):
        e9.run_e9(settings, load)
    assert opened and not {"thursday", "friday"} & set(opened)


def test_the_result_compares_every_arm_on_the_same_reviews(result):
    test = result[0]["test"]
    arms = test["arms"]
    assert set(arms) == {e9.ALONE, e9.DETECTOR, *e9.NEAREST}
    assert set(arms[e9.DETECTOR]["families"]) == {"attack of thursday", "attack of friday"}
    assert arms[e9.ALONE]["reviews"] == 0 < arms[e9.DETECTOR]["reviews"]
    for arm in e9.NEAREST:
        assert arms[arm]["reviews"] == pytest.approx(arms[e9.DETECTOR]["reviews"], abs=2)
    for arm in arms.values():
        assert sum(arm["reviewed"].values()) == pytest.approx(arm["reviews"])
        assert arm["mean_share_found"] >= arms[e9.ALONE]["mean_share_found"]
    # the unknown attacks are unusual, and nothing about them resembles the known ones
    assert arms[e9.DETECTOR]["mean_share_found"] > arms[e9.ALONE]["mean_share_found"] + 0.05
    found = arms[e9.DETECTOR]["families"]["attack of friday"]
    assert found["first_find_minutes"] < 10 and found["seeds_without_a_find"] == 0
    assert set(test["against"]) == {e9.ALONE, *e9.NEAREST}
    assert test["benefit"][e9.DETECTOR]["errors_avoided"] == pytest.approx(
        arms[e9.DETECTOR]["reviewed"]["attacks"]
    )


def test_the_sensitivity_changes_one_setting_at_a_time(result):
    rows = result[0]["sensitivity"]
    names = ("detector", "classifier_budget", "detector_budget", "cap")
    main = rows[0]
    changed = [[name for name in names if row[name] != main[name]] for row in rows[1:]]
    assert all(len(names) == 1 for names in changed)
    assert {names[0] for names in changed} == set(names)
    assert main["mean_share_found"][e9.DETECTOR] == pytest.approx(
        result[0]["test"]["arms"][e9.DETECTOR]["mean_share_found"]
    )


def test_the_readme_says_that_the_days_were_seen_and_gives_every_verdict(result, tmp_path):
    metrics = copy.deepcopy(result[0])
    metrics["criteria"] |= {"not_one_attack": False, "helps": False}
    write_results("e9_unknown_attacks", metrics, None, results_dir=tmp_path)
    block = "<!-- results:e9_unknown_attacks:start -->\n<!-- results:e9_unknown_attacks:end -->\n"
    text = render_readme(block, tmp_path)
    assert text.splitlines()[1].startswith("**Thursday and Friday had been seen before")
    assert "| attack of friday (" in text and "| **Mean over the attacks** |" in text
    assert "still does without the attack that helps it most: **no**" in text
    assert "its reviews are worth their cost: yes" in text
    headline = render_headline(tmp_path)
    assert "days that had been seen before" in headline and "not every criterion met" in headline
