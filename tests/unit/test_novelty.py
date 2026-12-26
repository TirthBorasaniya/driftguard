"""Tests for the unknown-attack detector: its parts and its budget."""

import copy

import numpy as np
import pytest

from driftguard.common.config import load_config
from driftguard.common.settings import REPO_ROOT
from driftguard.novelty.detector import (
    COMBINATION,
    EXTREME,
    Detector,
    ExtremeValues,
    describe,
    fit_detector,
    mix_rows,
)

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
