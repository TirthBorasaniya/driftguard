"""Tests for the strategy settings of a source: every live service reads the same ones."""

import threading

import pytest

from driftguard.common.config import load_config
from driftguard.common.settings import REPO_ROOT, Settings
from driftguard.data.registry import DATASETS
from driftguard.recovery.strategies import source_policy

from .fakes import configs_with_detector

pytestmark = pytest.mark.unit


@pytest.fixture
def policy():
    return load_config(REPO_ROOT / "configs" / "recovery_policy.yaml").data


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        DATASET="cicids2017",
        DECISION_LOG_URL=f"sqlite:///{tmp_path / 'log.db'}",
        MLFLOW_TRACKING_URI="http://localhost:5001",
        OFFLINE_STORE_DIR=str(tmp_path / "offline"),
    )


def test_a_source_changes_only_what_its_config_names(policy):
    assert source_policy(policy, "kyoto") == policy
    own = source_policy(policy, "cicids2017")
    assert own["false_alarm_budget"] == 0.001 and policy["false_alarm_budget"] == 0.01
    assert own["review_budget"] == 0.01 and policy["review_budget"] is None
    # an attack lasts about an hour here, so its hours cannot be held out as a whole
    assert own["training"]["holdout"]["block_minutes"] == 10
    changed = {name for name in policy if own[name] != policy[name]}
    assert changed == {"false_alarm_budget", "review_budget", "training"}
    rest = {name: value for name, value in own["training"].items() if name != "holdout"}
    assert rest == {k: v for k, v in policy["training"].items() if k != "holdout"}


@pytest.mark.parametrize("dataset", DATASETS)
def test_the_events_for_review_lie_below_the_alarm_threshold(policy, dataset):
    own = source_policy(policy, dataset)
    assert own["review_budget"] is None or own["review_budget"] > own["false_alarm_budget"]


@pytest.mark.parametrize("wrong", [{"false_alarm_buget": 0.1}, {"training": {"hold_out": {}}}])
def test_a_misspelled_setting_is_refused(policy, wrong, monkeypatch):
    monkeypatch.setattr(
        "driftguard.recovery.strategies.dataset_config", lambda dataset: {"policy": wrong}
    )
    with pytest.raises(ValueError, match="unknown setting"):
        source_policy(policy, "cicids2017")


def test_training_and_the_strategy_use_the_settings_of_their_source(settings):
    from driftguard.orchestrator.main import build_strategy
    from driftguard.training.deps import build_recipe_deps

    training = build_recipe_deps("cicids2017", settings).policy
    strategy = build_strategy("error_triggered", settings, threading.Event())
    assert training == strategy.policy
    assert training["false_alarm_budget"] == 0.001


def test_a_training_run_knows_whether_its_source_has_a_detector(settings, tmp_path):
    from driftguard.training.deps import build_recipe_deps

    on = settings.model_copy(update={"config_dir": configs_with_detector(tmp_path, "cicids2017")})
    assert build_recipe_deps("cicids2017", on).novelty["budget"] == 0.001
    assert build_recipe_deps("kyoto", on).novelty is None
    off = settings.model_copy(update={"config_dir": configs_with_detector(tmp_path / "off")})
    assert build_recipe_deps("cicids2017", off).novelty is None
