"""Tests for E8: the default strategy on unused breaks, and the diagnostic replay."""

import copy

import numpy as np
import pytest

from driftguard.benchmark import strategy_eval as e8
from driftguard.common.config import load_config
from driftguard.common.render import HEADLINE_ROWS, render_headline, render_readme
from driftguard.common.results import write_results
from driftguard.common.settings import REPO_ROOT
from driftguard.recovery.strategies import DRIFT_SIGNALS, LABEL_DRIVEN, strategy_name
from tests.unit.streams import kyoto_like
from tests.unit.test_injected_breaks import small_configs, small_runs  # noqa: F401

pytestmark = pytest.mark.unit
CONFIGS = REPO_ROOT / "configs"


def _e8():
    return copy.deepcopy(load_config(CONFIGS / "eval" / "e8.yaml").data)


# ----- plan -----


def test_the_scenarios_have_seeds_that_no_earlier_run_used():
    breaks = load_config(CONFIGS / "eval" / "e7.yaml").data
    ranges = []
    for plan in (breaks["tuning"], breaks["test"], _e8()["test"]):
        first = int(plan["first_seed"])
        ranges.append(range(first, first + sum(plan["kinds"].values())))
    assert ranges[2].start > max(ranges[0].stop, ranges[1].stop)
    assert _e8()["test"]["kinds"] == breaks["test"]["kinds"]


def test_the_default_arm_is_the_strategy_in_use_and_only_one_arm_undoes_the_fix():
    policy = load_config(CONFIGS / "recovery_policy.yaml").data
    in_use = strategy_name(load_config(CONFIGS / "retrain.yaml").data)
    arms = e8.arm_configs(_e8(), policy)
    assert _e8()["arms"]["default"] == {"strategy": in_use}
    assert arms["default"] == ("error_triggered", policy) and arms["recovery"] == ("policy", policy)
    arm, before = arms["before_fix"]
    assert arm == "error_triggered" and before["training"]["holdout"]["block_minutes"] == 1440
    assert not before["gate"]["check_decisions"] and policy["gate"]["check_decisions"]
    changed = {k for k in policy if policy[k] != before[k]}
    assert changed == {"training", "gate"}


def test_the_strategy_can_be_overridden_and_must_be_known():
    config = {"strategy": "error_triggered"}
    assert strategy_name(config) == "error_triggered" and strategy_name(config, "recovery") in (
        LABEL_DRIVEN
    )
    assert strategy_name(config, DRIFT_SIGNALS) == DRIFT_SIGNALS
    with pytest.raises(ValueError, match="unknown"):
        strategy_name(config, "monthly")


# ----- summaries -----


def test_the_verdict_compares_the_same_scenarios():
    rng = np.random.default_rng(0)
    draws = np.array([np.bincount(rng.integers(0, 50, 50), minlength=50) for _ in range(500)])
    hard = rng.uniform(5, 200, 50)  # scenarios differ far more than arms do
    units = np.column_stack([np.full(50, 1000.0), hard, hard, np.zeros(50)])
    fewer = units - np.array([0.0, 3.0, 0.0, 0.0]) + rng.normal(0, 1, (50, 4)) * [0, 1, 0, 0]
    result = e8.difference(fewer, units, draws)
    assert result["verdict"] == "fewer" and result["difference"] == pytest.approx(-3, abs=0.6)
    assert e8.difference(units, units, draws)["verdict"] == "no clear difference"
    assert e8.difference(units, fewer, draws)["verdict"] == "more"


def test_routes_add_up():
    routes = [
        {"without_labels": {"reviews": 10, "avoided": 5}, "labels": {"reviews": 90, "avoided": 45}},
        {"without_labels": {"reviews": 0, "avoided": 0}, "labels": {"reviews": 100, "avoided": 50}},
    ]
    total = e8.add_routes(routes)
    assert total["without_labels"]["share_of_reviews"] == pytest.approx(0.05)
    assert sum(item["avoided"] for item in total.values()) == 100


# ----- both stages on a small stream -----


@pytest.fixture(scope="module")
def tested(small_runs):  # noqa: F811
    config, breaks = small_configs()
    plan = _e8()
    plan["test"] = {"first_seed": 90, "kinds": {"none": 1, "add": 3, "shift": 2}}
    return e8.run_test(config, breaks, plan, 2, kyoto_like("2008-01-01", "2008-06-01"))


def test_the_test_compares_every_arm_with_and_without_the_hold(tested):
    assert set(tested["after_break"]) == {"all", "add", "shift"}
    for group in tested["after_break"].values():
        assert set(group["arms"]) == {"default", "recovery", "before_fix"}
        assert set(group["against"]) == {"recovery", "before_fix"}
        for item in group["arms"].values():
            # reviews never add a wrong decision when reviewers are right
            alone, held = item["alone"], item["with_hold"]
            assert held["wrong_per_1000_events"] <= alone["wrong_per_1000_events"]
            assert alone["reviews"] == 0 and alone["events"] == held["events"]
        assert group["hold_alone"]["difference"] <= 0
    assert set(tested["reactions"]) == set(tested["costs"]) == {"default", "recovery", "before_fix"}
    routes = tested["routes"]
    assert sum(item["share_of_reviews"] for item in routes.values()) == pytest.approx(1.0)
    main = tested["variants"]["0.05"]["injected"]
    assert sum(item["reviews"] for item in routes.values()) == main["reviews"]
    assert sum(item["avoided"] for item in routes.values()) == main["errors_avoided"]
    assert set(tested["causes"]) == {"without_labels", "with_labels", "first"}


def _block(name, metrics, folder):
    write_results(name, metrics, None, results_dir=folder)
    return render_readme(f"<!-- results:{name}:start -->\n<!-- results:{name}:end -->\n", folder)


def test_the_readme_shows_the_test(tested, tmp_path):
    text = _block("e8_default_strategy", tested, tmp_path)
    assert "6 scenarios with unused seeds" in text and "All breaks (5)" in text
    for title in ("| Default, with segment hold |", "| Recovery policy, without hold |"):
        assert title in text
    every = tested["after_break"]["all"]
    assert f", {every['against']['recovery']['with_hold']['verdict']} |" in text
    assert "started without labels sent" in text
    headline = render_headline(tmp_path)
    ours = every["arms"]["default"]["with_hold"]["wrong_per_1000_events"]
    assert "5 injected breaks with unused seeds" in headline and f"{ours:.1f} [" in headline


def test_the_headline_gives_the_verdict_with_every_comparison(tested, tmp_path):
    """Regression: `instead of` presented a difference that was not clear as an improvement."""
    write_results("e8_default_strategy", tested, None, results_dir=tmp_path)
    headline = render_headline(tmp_path)
    every = tested["after_break"]["all"]
    for item in (every["hold_alone"], every["against"]["recovery"]["with_hold"]):
        interval = f"{item['difference']:+.1f} [{item['low']:+.1f}, {item['high']:+.1f}]"
        assert f"{interval}, {item['verdict']}" in headline
    assert "instead of" not in headline


@pytest.fixture(scope="module")
def diagnosed(small_runs):  # noqa: F811
    from driftguard.benchmark.recovery_eval import Evaluation
    from tests.unit.streams import shrink

    config, breaks = small_configs()
    plan = _e8()
    plan["diagnostic"] |= {"years": [2009], "seeds": [1, 2], "breaks": ["2009-02-10"]}
    original = Evaluation.__init__

    def small(self, *args):
        original(self, *args)
        shrink(self)

    arrays = kyoto_like("2008-10-01", "2009-04-01", per_day=120, break_date="2009-02-10")
    config["tuning"] = {"years": [2009]}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Evaluation, "__init__", small)
        targets = {"roc_auc": 0.95, "recall_at_budget": 0.85}
        return e8.run_diagnostic(config, breaks, plan, targets, 2, arrays)


def test_the_diagnostic_reports_the_seen_years_only(diagnosed):
    result = diagnosed
    assert result["years"] == [2009]
    assert set(result["arms"]) == set(_e8()["diagnostic"]["arms"])
    alone, held = (result["arms"][a] for a in ("error_triggered", "error_triggered_hold"))
    assert alone["roc_auc"] == held["roc_auc"] and alone["reviews"] == 0 < held["reviews"]
    assert set(result["against"]) == {"monthly", "policy"}
    assert [list(run) for run in result["breaks"]["policy"]] == [["2009-02-10"]] * 2
    main = result["hold"]["variants"]["0.05"]["real_years"]
    assert main["reviews"] == pytest.approx(held["reviews"])


def test_the_diagnostic_is_marked_and_never_a_headline(diagnosed, tmp_path):
    text = _block("e8_diagnostic", diagnosed, tmp_path)
    assert text.splitlines()[1].startswith("**Diagnostic, not a test.**")
    assert "| Error-triggered with segment hold |" in text and "Break of 2009-02-10" in text
    assert render_headline(tmp_path) == ""
    assert "e8_diagnostic" not in {name for _, name, *_ in HEADLINE_ROWS}
