"""Tests for the unknown-attack detector: its parts, its budget, and its files."""

import copy

import numpy as np
import pandas as pd
import pytest

from driftguard.common.config import load_config
from driftguard.common.mlflow_client import NOVELTY_FILE, NOVELTY_MODEL_FILE
from driftguard.common.results import load_results
from driftguard.common.settings import REPO_ROOT, Settings
from driftguard.novelty.detector import (
    COMBINATION,
    EXTREME,
    Detector,
    ExtremeValues,
    describe,
    fit_detector,
    mix_rows,
)
from driftguard.novelty.package import detector_files, load_detector, novelty_config
from driftguard.recovery.segments import Segmenter
from driftguard.training import recipe

from .fakes import configs_with_detector

pytestmark = pytest.mark.unit
CONFIG = load_config(REPO_ROOT / "configs" / "novelty.yaml").data
MODEL = load_config(REPO_ROOT / "configs" / "model.yaml").data
LIGHTGBM = {**MODEL["lightgbm"], "n_jobs": 2}


def normal_traffic(n, seed=0):
    """Six columns: the second follows the first, the last one is zero for everybody."""
    rng = np.random.default_rng(seed)
    x = rng.lognormal(0, 1, (n, 6)).astype(np.float32)
    x[:, 1] = x[:, 0] * rng.uniform(0.95, 1.05, n)
    x[:, 5] = 0
    return x


def small(**changes):
    config = copy.deepcopy(CONFIG)
    config["combination"] |= {"rows": 20_000, "n_estimators": 80}
    return config | changes


@pytest.fixture(scope="module")
def detector():
    config = small(budget=0.01)
    return fit_detector(normal_traffic(20_000), normal_traffic(20_000, 1), config, LIGHTGBM, 0)


# ----- mixed events -----


def test_a_mixed_event_has_only_ordinary_values_and_keeps_its_share_of_columns():
    rng = np.random.default_rng(0)
    rows = rng.permutation(4000 * 50).reshape(4000, 50).astype(np.float32)  # all values differ
    mixed, origin = mix_rows(rows, 3000, (0.5, 0.9), np.random.default_rng(1))
    assert mixed.shape == (3000, 50)
    for column in range(50):
        assert np.isin(mixed[:, column], rows[:, column]).all()
    kept = (mixed == rows[origin]).mean(axis=1)
    # the share is drawn between both limits, and the number of columns varies around it
    assert 0.65 < kept.mean() < 0.75 and kept.min() > 0.25 and (kept < 1).mean() > 0.99
    again, _ = mix_rows(rows, 3000, (0.5, 0.9), np.random.default_rng(1))
    np.testing.assert_array_equal(mixed, again)


# ----- extreme values -----


def test_the_score_counts_the_powers_of_ten_of_normal_events_below_a_value():
    normal = np.arange(1, 1_000_001, dtype=np.float64)[:, None]
    values = ExtremeValues.fit(normal, {"steps_per_decade": 1, "decades": 4, "largest": 1})
    # above 90%, 99%, 99.9%, and 99.99% of the normal events
    score = values.score(np.array([[500_000], [900_002], [990_002], [999_002], [2e9]]))
    np.testing.assert_array_equal(score, [0, 1, 2, 3, 4])


def test_a_value_that_everybody_has_is_not_extreme_and_a_new_one_is():
    normal = normal_traffic(50_000)
    values = ExtremeValues.fit(normal, {"steps_per_decade": 8, "decades": 5, "largest": 3})
    ordinary = np.median(normal, axis=0, keepdims=True)
    assert values.score(ordinary)[0] < 1.5
    new = ordinary.copy()
    new[0, 5] = 1  # a column that has always been zero
    assert values.score(new)[0] == pytest.approx(values.score(ordinary)[0] + 5, abs=1.5)


def test_only_the_most_extreme_columns_count():
    normal = normal_traffic(20_000)
    one, all_of_them = (
        ExtremeValues.fit(normal, {"steps_per_decade": 8, "decades": 4, "largest": n})
        for n in (1, 6)
    )
    event = np.full((1, 6), 1e9)
    assert one.score(event)[0] == 4 and all_of_them.score(event)[0] == 24


# ----- detector -----


def test_each_part_finds_what_the_other_cannot_see(detector):
    ordinary = np.array([1, 1, 1, 1, 1, 0], dtype=np.float32)
    # both values are common, but the second column always follows the first
    combination = ordinary.copy()
    combination[:2] = 5, 0.2
    extreme = ordinary.copy()
    extreme[:2] = 500, 500
    flags = detector.flags(np.stack([ordinary, combination, extreme]))
    assert [describe(flag) for flag in flags][:2] == [None, COMBINATION]
    assert EXTREME in describe(flags[2])


def test_both_parts_together_stay_within_the_budget(detector):
    held, fresh = normal_traffic(20_000, 1), normal_traffic(50_000, 2)
    for name, score in detector.scores(held).items():
        assert (score >= detector.thresholds[name]).mean() <= 0.005, name
    assert (detector.flags(held) > 0).mean() <= 0.01
    assert 0.002 < (detector.flags(fresh) > 0).mean() < 0.02


def test_a_stored_detector_gives_the_same_answers(detector):
    events = np.concatenate([normal_traffic(500, 3), normal_traffic(500, 4) * 30])
    saved = detector.as_dict()
    assert set(saved["thresholds"]) == {COMBINATION, EXTREME}
    loaded = Detector.from_dict(saved, detector.combination)
    np.testing.assert_array_equal(loaded.flags(events), detector.flags(events))
    assert (loaded.flags(events) > 0).any()


def test_the_reason_names_every_part_that_flags():
    assert describe(0) is None
    assert describe(1) == COMBINATION and describe(2) == EXTREME
    assert describe(3) == f"{COMBINATION}, {EXTREME}"
    assert len(describe(3)) <= 64  # the column of the decision log


# ----- files of a registered model -----


def test_only_the_sources_in_the_config_have_a_detector(tmp_path):
    settings = Settings(_env_file=None, CONFIG_DIR=configs_with_detector(tmp_path, "cicids2017"))
    assert novelty_config(settings, "cicids2017") == {**CONFIG, "sources": ["cicids2017"]}
    assert novelty_config(settings, "kyoto") is None


def test_the_detector_is_on_only_if_it_passed_its_test():
    """The protocol of E9 switches it off when one of its criteria fails."""
    passed = load_results("e9_unknown_attacks")["metrics"]["criteria"]["helps"]
    assert ("cicids2017" in CONFIG["sources"]) == passed


def test_the_thresholds_belong_to_the_scores_of_the_stored_model(tmp_path):
    config, held = small(budget=0.01), normal_traffic(20_000, 1)
    files = detector_files(normal_traffic(20_000), held, config, {**MODEL, "lightgbm": LIGHTGBM})
    assert set(files) == {NOVELTY_MODEL_FILE, NOVELTY_FILE}
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)
    loaded = load_detector(tmp_path)
    for name, score in loaded.scores(held).items():
        # one event more would break the budget, so the threshold sits right on these scores
        assert 0.003 < (score >= loaded.thresholds[name]).mean() <= 0.005, name


def test_a_model_without_a_detector_has_no_files_of_one(tmp_path):
    assert load_detector(tmp_path) is None


def test_the_detector_learns_from_the_normal_events_of_the_same_hours(monkeypatch):
    seen = {}

    def record(normal, held, config, model_config):
        seen.update(normal=normal, held=held)
        return {NOVELTY_FILE: b"{}"}

    monkeypatch.setattr(recipe, "detector_files", record)
    n, names = 6000, [f"c{i}" for i in range(6)]
    frame = pd.DataFrame(normal_traffic(n), columns=names)
    frame["label"] = (np.arange(n) % 10 == 0).astype(int)
    frame.loc[frame["label"] == 1, "c3"] = -1.0  # marks every attack
    frame["event_timestamp"] = pd.date_range("2017-07-03", periods=n, freq="30s", tz="UTC")
    segments = {"features": [{"name": n} for n in names]}
    segmenter = Segmenter.from_config(
        {**segments, "segments": [{"feature": "c0", "edges": [1]}]}, names
    )
    policy = load_config(REPO_ROOT / "configs" / "recovery_policy.yaml").data
    config = {**MODEL, "lightgbm": {**LIGHTGBM, "n_estimators": 5}}
    trained = recipe.train_recipe(frame, names, segmenter, policy, config, 100, CONFIG)
    assert (seen["normal"][:, 3] >= 0).all() and (seen["held"][:, 3] >= 0).all()
    assert len(seen["normal"]) + len(seen["held"]) == (frame["label"] == 0).sum()
    # one hour in five sets the thresholds, as for the classifier
    assert len(seen["held"]) == pytest.approx(0.2 * n * 0.9, rel=0.05)
    assert trained.artifacts()[NOVELTY_FILE] == b"{}"
    without = recipe.train_recipe(frame, names, segmenter, policy, config, 100)
    assert NOVELTY_FILE not in without.artifacts()
