"""Tests for the choice of the recipe, the policy, and the segment hold."""

import copy

import numpy as np
import pytest

from driftguard.benchmark import tuning
from driftguard.benchmark.recovery_eval import with_setting
from driftguard.common.config import load_config
from driftguard.common.settings import REPO_ROOT
from driftguard.recovery.model import fit_model
from tests.unit.streams import TREES, kyoto_like
from tests.unit.test_injected_breaks import small_configs, small_runs  # noqa: F401

pytestmark = pytest.mark.unit


# ----- choices -----


def _row(name, days, quiet, eligible=True, roc_auc=0.99, changes=5):
    on_breaks = {"mean_days_to_useful_action": days, "quiet_actions_per_100_days": quiet}
    row = {"name": name, "eligible": eligible, "roc_auc": roc_auc, "model_changes": changes}
    return row | ({"on_breaks": on_breaks} if eligible else {})


def test_the_fastest_setting_that_is_no_less_quiet_wins():
    rows = [
        _row("inactive", days=25.0, quiet=0.1, changes=1),
        _row("chosen", days=12.0, quiet=0.36, changes=9),
        _row("as fast with more changes", days=12.0, quiet=0.2, changes=11),
        _row("faster but nervous", days=8.0, quiet=1.2),
        _row("fails a criterion", days=None, quiet=None, eligible=False, roc_auc=0.999),
    ]
    row, reason = tuning.choose_policy(rows, most_quiet_actions=0.36)
    assert row["name"] == "chosen" and "fastest" in reason


def test_the_choice_says_when_a_condition_cannot_be_met():
    nervous = [_row("a", days=5.0, quiet=0.9), _row("b", days=9.0, quiet=0.5)]
    row, reason = tuning.choose_policy(nervous, most_quiet_actions=0.3)
    assert row["name"] == "b" and "quiet days" in reason
    bad = [_row("a", 1, 1, eligible=False, roc_auc=0.9), _row("b", 1, 1, False, roc_auc=0.95)]
    row, reason = tuning.choose_policy(bad, most_quiet_actions=0.3)
    assert row["name"] == "b" and "criteria" in reason


def test_among_equally_good_holds_the_quietest_wins():
    rows = [
        {"name": "best", "benefit": 7.0, "quiet_alarms_per_100_days": 4.0},
        {"name": "quiet", "benefit": 6.8, "quiet_alarms_per_100_days": 0.5},
        {"name": "quiet and worse", "benefit": 6.7, "quiet_alarms_per_100_days": 0.5},
        {"name": "silent but bad", "benefit": 3.0, "quiet_alarms_per_100_days": 0.0},
    ]
    assert tuning.choose_hold(rows, 0.05)["name"] == "quiet"
    assert tuning.choose_hold(rows, 0.0)["name"] == "best"
    losing = [{**row, "benefit": row["benefit"] - 8} for row in rows]
    assert tuning.choose_hold(losing, 0.05)["name"] == "best"


# ----- configs -----


def test_the_grid_leaves_out_what_was_ruled_out_and_tuning_never_meets_the_test():
    config, breaks = (
        load_config(REPO_ROOT / "configs" / "eval" / f"{name}.yaml").data for name in ("e6", "e7")
    )
    assert max(config["grid"]["policy"]["limits"]["recall_drop"]) <= 0.10
    ends = [plan["first_seed"] + sum(plan["kinds"].values()) for plan in _plans(breaks)]
    assert ends[0] < breaks["test"]["first_seed"] < ends[1]
    assert set(breaks["sensitivity"]["reviews_per_error"]) == {2, 5, 10, 20}
    policy = load_config(REPO_ROOT / "configs" / "recovery_policy.yaml").data
    changed = with_setting(policy, breaks["previous_policy"])
    assert changed.keys() == policy.keys() and changed["limits"]["recall_drop"] == 0.20


def _plans(breaks):
    return breaks["tuning"], breaks["test"]


# ----- the whole stage -----


@pytest.fixture(scope="module")
def tuned(small_runs):  # noqa: F811
    config, breaks = small_configs()
    config["grid"] = {
        "recipe": {"training": {"window_days": [30, 60]}},
        "policy": {"wait": {"confirm_days": [2, 5]}},
    }
    # a stream this small cannot meet criteria that were made for hundreds of thousands of events
    config |= {"margins": {"roc_auc": 0.5, "recall_at_budget": 1.0}, "max_model_changes": 5.0}
    breaks["previous_policy"] = {"wait": {"confirm_days": 7}}
    arrays = kyoto_like("2008-01-01", "2008-06-01")
    return copy.deepcopy(config), tuning.tune(config, breaks, 2, arrays)


def test_the_stage_chooses_a_recipe_a_policy_and_a_hold(tuned):
    config, result = tuned
    assert [len(result[n]) for n in ("recipes", "policies", "holds")] == [2, 2, 2]
    best = max(result["recipes"], key=lambda row: row["roc_auc"])
    assert result["chosen"]["training"] == best["setting"]["training"]
    assert result["chosen"] in [row["setting"] for row in result["policies"]]
    assert result["policy_config"] == with_setting(result["policy_config"], result["chosen"])
    assert result["hold_config"] == with_setting(result["hold_config"], result["chosen_hold"])
    for row in result["policies"]:
        assert row["eligible"] and set(row["against_monthly"]) == {"roc_auc", "recall_at_budget"}
        assert (
            row["on_breaks"]["harmful_breaks"] == result["previous"]["on_breaks"]["harmful_breaks"]
        )
    chosen = next(row for row in result["policies"] if row["setting"] == result["chosen"])
    allowed = result["previous"]["on_breaks"]["quiet_actions_per_100_days"]
    if "fastest" in result["rule"]:
        assert chosen["on_breaks"]["quiet_actions_per_100_days"] <= allowed
    assert 0 < result["targets"]["roc_auc"] < 1


def test_the_number_of_threads_does_not_change_a_model():
    arrays = kyoto_like("2008-01-01", "2008-02-01")
    segment = np.zeros(len(arrays.label), np.int16)
    scores = []
    for threads in (1, 3):
        params, holdout = {**TREES, "n_jobs": threads}, {"every": 5, "block_minutes": 60}
        rows = arrays.x, arrays.label, arrays.event_time, segment
        model = fit_model(*rows, 1, "m", 0.01, holdout, params, seed=1)
        scores.append(model.predict(arrays.x))
    np.testing.assert_array_equal(*scores)
