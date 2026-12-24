"""Tests for the bootstrap gate and the rollout controller state machine."""

import contextlib

import fakeredis
import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from driftguard.common.config import load_config
from driftguard.common.mlflow_client import CHALLENGER, CHAMPION, PREVIOUS, model_name
from driftguard.common.promotions import read_promotions
from driftguard.orchestrator.rollout import (
    RolloutController,
    evaluate_guardrails,
    guardrail_queries,
)
from driftguard.orchestrator.triggers import TriggerStore, handle_drift_event
from driftguard.serving import admin
from driftguard.training.gate import average_precision_rows, paired_bootstrap_delta, shadow_gate

from .fakes import FakeRegistry

pytestmark = pytest.mark.unit
NAME = model_name("cicids2017")


def test_vectorized_ap_matches_sklearn_including_ties():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = (rng.random(300) < 0.2).astype(int)
        scores = np.round(rng.random(300), 1)  # many ties
        expected = average_precision_score(y, scores)
        assert average_precision_rows(y[None], scores[None])[0] == pytest.approx(expected)
    assert np.isnan(average_precision_rows(np.zeros((1, 5)), np.ones((1, 5)))[0])


def _scores(n=3000, seed=1, quality=2.0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    return y, rng.normal(size=n) + quality * y


def test_gate_decisions():
    y, champion = _scores(quality=1.0)
    rng = np.random.default_rng(9)
    better = rng.normal(size=len(y)) + 3.0 * y
    assert shadow_gate(y, champion, better).decision == "promote"
    assert shadow_gate(y, champion, champion.copy()).decision == "decline"
    worse = rng.normal(size=len(y))
    decision = shadow_gate(y, champion, worse)
    assert decision.decision == "decline" and decision.delta_pr_auc < 0
    deltas = paired_bootstrap_delta(y, champion, champion, 100, seed=1)
    assert np.allclose(deltas, 0.0)


def test_guardrail_evaluation_and_queries():
    rails = {"p99_latency_ms": 50, "error_rate": 0.005, "positive_rate_ratio": [0.5, 1.5]}
    ok = {"p99_latency_s": 0.01, "error_rate": 0.0, "positive_rate_ratio": 1.0}
    assert evaluate_guardrails(ok, rails) == ([], [])
    bad = {"p99_latency_s": 0.06, "error_rate": 0.01, "positive_rate_ratio": 2.0}
    assert evaluate_guardrails(bad, rails) == (
        ["p99_latency", "error_rate", "positive_rate_ratio"],
        [],
    )
    queries = guardrail_queries("cicids2017", "2m")
    assert 'alias="challenger"' in queries["positive_rate_ratio"]
    assert "histogram_quantile(0.99" in queries["p99_latency_s"]
    assert "or vector(0)" in queries["error_rate"]


def test_missing_guardrail_data_is_missing_not_a_pass():
    """Regression (M1): None and NaN used to count as 'not breached'."""
    rails = {"p99_latency_ms": 50, "error_rate": 0.005, "positive_rate_ratio": [0.5, 1.5]}
    values = {"p99_latency_s": None, "error_rate": float("nan"), "positive_rate_ratio": 1.0}
    assert evaluate_guardrails(values, rails) == ([], ["p99_latency", "error_rate"])
    assert evaluate_guardrails({}, rails) == (
        [],
        ["p99_latency", "error_rate", "positive_rate_ratio"],
    )


def _controller(tmp_path, values=None, min_labeled=500, canary_min=100):
    registry = FakeRegistry()
    registry.register("cicids2017", {}, {"threshold": 0.0})
    registry.register("cicids2017", {}, {"threshold": 0.0})
    registry.set_alias(NAME, CHAMPION, "1")
    registry.set_alias(NAME, CHALLENGER, "2")
    redis = fakeredis.FakeRedis(decode_responses=True)
    redis.set("dg:rollout:cicids2017", "shadow")
    config = {
        **load_config("configs/rollout.yaml").data,
        "shadow_min_labeled": min_labeled,
        "canary_min_events": canary_min,
        "bootstrap_resamples": 200,
    }
    values = values or {}
    clock = iter(range(0, 10_000, 31)).__next__
    controller = RolloutController(
        "cicids2017",
        config,
        registry,
        redis,
        tmp_path / "promotions.jsonl",
        query=lambda q: next((v for k, v in values.items() if k in q), None),
        clock=lambda: float(clock()),
    )
    return controller, registry, redis


def _feed(controller, y, champion, challenger, version="2"):
    preds = [
        {
            "event_id": f"e{i}",
            "model_alias": "champion",
            "score": float(champion[i]),
            "decision": int(champion[i] > 0),
            "shadow_score": float(challenger[i]),
            "shadow_version": version,
        }
        for i in range(len(y))
    ]
    controller.on_predictions(preds[: len(y) // 2])
    controller.on_labels([{"event_id": f"e{i}", "label": int(y[i])} for i in range(len(y))])
    controller.on_predictions(preds[len(y) // 2 :])


def test_shadow_gate_promotes_to_canary_then_canary_promotes(tmp_path):
    controller, registry, redis = _controller(
        tmp_path,
        values={"histogram_quantile": 0.01, "scoring_errors": 0.0, "positive_decisions": 1.0},
    )
    y, champion = _scores(n=500, quality=1.0)
    challenger = np.random.default_rng(3).normal(size=500) + 4.0 * y
    _feed(controller, y, champion, challenger)
    record = controller.step()
    assert record["action"] == "promote_to_canary"
    assert redis.get("dg:rollout:cicids2017") == "canary"
    controller.on_predictions(
        [
            {
                "event_id": f"c{i}",
                "model_alias": "challenger",
                "score": 0.1,
                "decision": 0,
                "shadow_score": None,
                "shadow_version": None,
            }
            for i in range(150)
        ]
    )
    final = controller.step()
    assert final["action"] == "promote"
    assert registry.get_alias(NAME, CHAMPION).version == "2"
    assert registry.get_alias(NAME, PREVIOUS).version == "1"
    assert registry.get_alias(NAME, CHALLENGER) is None
    actions = [e["action"] for e in read_promotions(tmp_path / "promotions.jsonl")]
    assert actions == ["promote_to_canary", "promote"]


def test_shadow_gate_declines_equal_challenger(tmp_path):
    controller, registry, redis = _controller(tmp_path)
    y, champion = _scores(n=500)
    _feed(controller, y, champion, champion.copy())
    record = controller.step()
    assert record["action"] == "decline" and record["decision"] == "decline"
    assert registry.get_alias(NAME, CHALLENGER) is None
    assert redis.get("dg:rollout:cicids2017") == "champion_only"


def test_canary_guardrail_breach_rolls_back(tmp_path):
    controller, registry, redis = _controller(tmp_path, values={"histogram_quantile": 0.2})
    redis.set("dg:rollout:cicids2017", "canary")
    record = controller.step()
    assert record["action"] == "canary_rolled_back" and "p99_latency" in record["breaches"]
    assert registry.get_alias(NAME, CHAMPION).version == "1"
    assert registry.get_alias(NAME, CHALLENGER) is None
    assert redis.get("dg:rollout:cicids2017") == "champion_only"


def test_shadow_pairs_ignore_stale_challenger_versions(tmp_path):
    controller, *_ = _controller(tmp_path)
    y, champion = _scores(n=600)
    _feed(controller, y, champion, champion, version="old")
    assert controller.labeled == [] and controller.step() is None


def _canary_controller(tmp_path, values):
    controller, registry, redis = _controller(tmp_path, values=values, canary_min=100)
    redis.set("dg:rollout:cicids2017", "canary")
    controller.canary_events = 150
    return controller, registry, redis


def test_canary_never_promotes_without_guardrail_evidence(tmp_path):
    """Regression (M1): Prometheus down used to promote after canary_min_events."""
    controller, registry, redis = _canary_controller(tmp_path, values={})
    assert controller.step() is None  # first check: data missing, no promotion
    assert registry.get_alias(NAME, CHAMPION).version == "1"
    assert registry.get_alias(NAME, CHALLENGER) is not None
    assert redis.get("dg:rollout:cicids2017") == "canary"


def test_canary_rolls_back_after_repeated_missing_guardrail_data(tmp_path):
    controller, registry, redis = _canary_controller(tmp_path, values={})
    controller.config = {**controller.config, "guardrail_max_missing_checks": 2}
    controller.canary_events = 0
    records = [controller.step() for _ in range(4)]
    rolled = next(r for r in records if r)
    assert rolled["action"] == "canary_rolled_back"
    assert rolled["breaches"] == ["guardrail_data_unavailable"]
    assert registry.get_alias(NAME, CHALLENGER) is None
    assert redis.get("dg:rollout:cicids2017") == "champion_only"


# ----- alias moves interrupted by a crash -----

HEALTHY = {"histogram_quantile": 0.01, "scoring_errors": 0.0, "positive_decisions": 1.0}
MODE = "dg:rollout:cicids2017"


class Killed(BaseException):
    """The process dies instead of performing its next write."""


def _kill_after(patch, registry, redis, writes):
    """Let `writes` writes through, then die. Alias moves, Redis writes, and the log all count."""
    remaining = iter(range(writes))

    def guard(write):
        def guarded(*args, **kwargs):
            if next(remaining, None) is None:
                raise Killed
            return write(*args, **kwargs)

        return guarded

    make_pipeline = redis.pipeline

    def pipeline(*args, **kwargs):
        pipe = make_pipeline(*args, **kwargs)
        pipe.execute = guard(pipe.execute)
        return pipe

    for target, name in (
        (registry, "set_alias"),
        (registry, "delete_alias"),
        (redis, "set"),
        (redis, "delete"),
        (admin, "append_promotion"),
    ):
        patch.setattr(target, name, guard(getattr(target, name)))
    patch.setattr(redis, "pipeline", pipeline)


def _in_canary(tmp_path, values):
    """Version 2 serves, 1 is the rollback target, and 3 has collected enough canary traffic."""
    controller, registry, redis = _controller(tmp_path, values=values)
    registry.register("cicids2017", {}, {"threshold": 0.0})
    for alias, version in ((PREVIOUS, "1"), (CHAMPION, "2"), (CHALLENGER, "3")):
        registry.set_alias(NAME, alias, version)
    redis.set(MODE, "canary")
    _canary_traffic(controller)
    return controller, registry, redis


def _canary_traffic(controller, n=150):
    controller.on_predictions(
        [{"event_id": f"c{i}", "model_alias": "challenger", "shadow_score": None} for i in range(n)]
    )


def _restarted(controller):
    """A new controller process over the same registry, Redis, and log."""
    return RolloutController(
        controller.dataset,
        controller.config,
        controller.registry,
        controller.redis,
        controller.log_path,
        controller.query,
        controller.clock,
    )


def _aliases(registry):
    return {a: registry.aliases.get((NAME, a)) for a in (PREVIOUS, CHAMPION, CHALLENGER)}


@pytest.mark.parametrize("writes", range(7))
def test_promotion_killed_at_any_write_is_finished_on_restart(tmp_path, monkeypatch, writes):
    """Regression: a restart after a half-done promotion replaced the rollback target."""
    controller, registry, redis = _in_canary(tmp_path, HEALTHY)
    with monkeypatch.context() as patch, contextlib.suppress(Killed):
        _kill_after(patch, registry, redis, writes)
        controller.step()
    restarted = _restarted(controller)
    _canary_traffic(restarted)
    restarted.step()
    assert _aliases(registry) == {PREVIOUS: "2", CHAMPION: "3", CHALLENGER: None}
    assert redis.get(MODE) == "champion_only"
    log = tmp_path / "promotions.jsonl"
    promoted = [e for e in read_promotions(log) if e["action"] == "promote"]
    assert promoted and promoted[-1]["previous_champion"] == "2"
    assert promoted[-1]["canary_events"] == 150  # the evidence survives the crash too
    assert admin.rollback(registry, redis, "cicids2017", log)["champion"] == "2"


@pytest.mark.parametrize("writes", range(6))
def test_decline_killed_at_any_write_does_not_block_retraining(tmp_path, monkeypatch, writes):
    """Regression: the mode stayed `canary` with no challenger, so every drift event was skipped."""
    controller, registry, redis = _in_canary(tmp_path, {**HEALTHY, "histogram_quantile": 0.2})
    with monkeypatch.context() as patch, contextlib.suppress(Killed):
        _kill_after(patch, registry, redis, writes)
        controller.step()
    _restarted(controller).step()
    assert _aliases(registry) == {PREVIOUS: "1", CHAMPION: "2", CHALLENGER: None}
    actions = [e["action"] for e in read_promotions(tmp_path / "promotions.jsonl")]
    assert "canary_rolled_back" in actions
    event = {"dataset": "cicids2017", "window_id": "w", "detected_at": 1, "signals": {}}
    store = TriggerStore(tmp_path / "o.db")
    assert handle_drift_event(event, store, redis, lambda p: "run-1").status == "submitted"


@pytest.mark.parametrize("writes", range(7))
def test_restart_never_undoes_a_rollback_of_a_half_done_promotion(tmp_path, monkeypatch, writes):
    controller, registry, redis = _in_canary(tmp_path, HEALTHY)
    with monkeypatch.context() as patch, contextlib.suppress(Killed):
        _kill_after(patch, registry, redis, writes)
        controller.step()
    admin.rollback(registry, redis, "cicids2017", tmp_path / "promotions.jsonl")
    after_rollback = _aliases(registry)
    assert after_rollback[CHAMPION] in ("1", "2") and after_rollback[CHALLENGER] is None
    restarted = _restarted(controller)
    _canary_traffic(restarted)
    restarted.step()
    assert _aliases(registry) == after_rollback
    assert redis.get(MODE) == "champion_only"


def test_promotion_keeps_the_rollback_target_when_the_stored_move_is_lost(tmp_path):
    """Redis may lose its last second of writes in a power cut, after MLflow moved the aliases."""
    controller, registry, _ = _in_canary(tmp_path, HEALTHY)
    registry.set_alias(NAME, PREVIOUS, "2")
    registry.set_alias(NAME, CHAMPION, "3")
    controller.step()
    assert _aliases(registry) == {PREVIOUS: "2", CHAMPION: "3", CHALLENGER: None}


@pytest.mark.parametrize("writes", range(6))
def test_rollback_killed_at_any_write_can_be_repeated(tmp_path, monkeypatch, writes):
    controller, registry, redis = _in_canary(tmp_path, HEALTHY)
    log = tmp_path / "promotions.jsonl"
    with monkeypatch.context() as patch, contextlib.suppress(Killed):
        _kill_after(patch, registry, redis, writes)
        admin.rollback(registry, redis, "cicids2017", log)
    if registry.get_alias(NAME, PREVIOUS) is not None:
        admin.rollback(registry, redis, "cicids2017", log)
    restarted = _restarted(controller)
    _canary_traffic(restarted)
    restarted.step()
    assert _aliases(registry) == {PREVIOUS: None, CHAMPION: "1", CHALLENGER: None}
    assert redis.get(MODE) == "champion_only"
