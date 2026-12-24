"""Tests for E4 aggregation helpers, its replay passes, and the static figures."""

import time

import fakeredis
import numpy as np
import pandas as pd
import pytest

from driftguard.benchmark import adaptation
from driftguard.benchmark.adaptation import (
    per_period_pr_auc,
    rolling_pr_auc,
    summarize_lifecycle,
    wall_to_event_time,
)
from driftguard.benchmark.figures import cicids_timeline, kyoto_per_year, replica_timeline
from driftguard.common.config import load_config
from driftguard.common.mlflow_client import CHAMPION, model_name
from driftguard.common.settings import Settings
from driftguard.data.registry import feature_names
from driftguard.data.schemas import topic_name
from driftguard.monitor.main import MonitorCore
from driftguard.monitor.reference import build_reference

from .fakes import FakeRegistry

pytestmark = pytest.mark.unit


def _frame(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < 0.2).astype(int)
    return pd.DataFrame(
        {
            "event_id": [f"e{i}" for i in range(n)],
            "event_time": np.arange(n) * 1000,
            "label": labels,
            "score": rng.random(n) + labels,
        }
    )


def test_period_and_rolling_pr_auc():
    frame = _frame()
    periods = per_period_pr_auc(frame, pd.Series(np.where(frame.index < 500, 2008, 2009)))
    assert set(periods) == {"2008", "2009"} and periods["2008"]["n"] == 500
    assert 0.5 < periods["2009"]["pr_auc"] <= 1.0
    rolling = rolling_pr_auc(frame, 300)
    assert [r["n"] for r in rolling] == [300, 300, 300, 100]
    empty = per_period_pr_auc(frame.assign(label=0), pd.Series([1] * len(frame)))
    assert empty["1"]["pr_auc"] is None


def test_lifecycle_counts_and_time_mapping():
    promotions = [
        {"action": a}
        for a in ("promote_to_canary", "promote", "decline", "canary_rolled_back", "rollback")
    ]
    drift = [{"severity": "HIGH"}, {"severity": "LOW"}]
    assert summarize_lifecycle(promotions, drift) == {
        "drift_events": 2,
        "drift_events_high": 1,
        "promotions": 1,
        "promoted_to_canary": 1,
        "declines": 1,
        "rollbacks": 2,
    }
    progress = [(1_700_000_000_000, 10), (1_700_000_060_000, 20)]
    assert wall_to_event_time("2023-11-14T22:13:30.000000Z", progress) == 10
    assert wall_to_event_time("2023-11-14T22:14:30.000000Z", progress) == 20
    assert wall_to_event_time("2020-01-01T00:00:00.000000Z", progress) is None


def test_figures_render(tmp_path):
    years = {
        "static": {"2008": {"pr_auc": 0.6}, "2009": {"pr_auc": 0.5}},
        "adaptive": {"2008": {"pr_auc": 0.6}, "2009": {"pr_auc": 0.7}},
    }
    assert kyoto_per_year(years, tmp_path / "k.png").stat().st_size > 1000
    rolling = rolling_pr_auc(_frame(), 200)
    assert cicids_timeline(
        rolling, [300_000.0], [(500_000.0, "decline")], tmp_path / "c.png"
    ).exists()
    assert replica_timeline(
        [{"t_s": 0, "replicas": 1}, {"t_s": 60, "replicas": 4}], tmp_path / "r.png"
    ).exists()


# ----- replay passes -----

MONTHS, PER_MONTH = ("2008-01", "2008-02", "2008-03", "2008-04"), 60


def _kyoto_stream():
    names, n = feature_names("kyoto"), len(MONTHS) * PER_MONTH
    start = np.repeat(pd.to_datetime(MONTHS, utc=True).as_unit("ms").asi8, PER_MONTH)
    values = np.random.default_rng(0).random((n, len(names)))
    return pd.DataFrame(values, columns=names).assign(
        event_id=[f"e{i}" for i in range(n)],
        event_time=start + np.tile(np.arange(PER_MONTH), len(MONTHS)),
        label=(np.arange(n) % 5 == 0).astype(int),
    )


class FakeStack:
    """The Compose stack without Docker: the real monitor core lives until its container does."""

    def __init__(self, tmp_path):
        self.redis = fakeredis.FakeRedis(decode_responses=True)
        self.registry = FakeRegistry()
        self.registry.register("kyoto", {}, {"threshold": 0.5})
        self.registry.set_alias(model_name("kyoto"), CHAMPION, "1")
        self.settings = Settings(_env_file=None, PROMOTIONS_LOG_PATH=tmp_path / "promotions.jsonl")
        self.monitor, self.windows_per_pass = None, []

    def compose(self, *args, dataset):
        """Start the monitor with the stack, and replace it when a command names it."""
        if self.monitor is None or "monitor" in args:
            names = feature_names(dataset)
            policy = {
                **load_config("configs/drift_policy.yaml").data,
                "month_close_after_events": PER_MONTH // 2,
            }
            reference = _kyoto_stream()[names].assign(score=0.5)
            self.monitor = MonitorCore(dataset, policy, self.redis, window_mode="month")
            self.monitor.set_reference(build_reference("1", reference, names, 10, 100), False)

    def collector(self, dataset, start_ms):
        """Stand in for the Kafka collector; `produce` fills it."""
        topics = (topic_name("predictions"), topic_name("labels", dataset), topic_name("drift"))
        self.collected = FakeCollector({topic: [] for topic in topics})
        return self.collected

    def produce(self, frame, dataset, rate, duration_s):
        """Replay the frame through the monitor that is running now."""
        rows = frame.to_dict("records")
        scored = [
            {k: r[k] for k in ("event_id", "event_time")}
            | {"score": 0.5, "decision": 0, "model_alias": "champion"}
            for r in rows
        ]
        before = len(self.monitor.decisions)
        drift = self.monitor.on_flows(rows) + self.monitor.on_predictions(scored)
        self.monitor.on_labels(rows)
        self.windows_per_pass.append(len(self.monitor.decisions) - before)
        self.collected.records[topic_name("predictions")] = scored
        self.collected.records[topic_name("labels", dataset)] = rows
        self.collected.records[topic_name("drift")] = drift
        return {"flows": len(rows)}


class FakeCollector:
    def __init__(self, records):
        self.records, self.progress, self.last_message = records, [], time.monotonic() - 1

    def run(self):
        pass

    def stop(self):
        pass


def test_every_e4_pass_evaluates_the_same_windows(tmp_path, monkeypatch):
    """Regression: the monitor remembered the months of the first pass and dropped the second."""
    stack = FakeStack(tmp_path)
    monkeypatch.setattr(adaptation, "compose", stack.compose)
    monkeypatch.setattr(adaptation, "get_settings", lambda: stack.settings)
    monkeypatch.setattr(adaptation, "MlflowRegistry", lambda uri: stack.registry)
    monkeypatch.setattr(adaptation, "StreamCollector", stack.collector)
    monkeypatch.setattr("redis.Redis.from_url", lambda *args, **kwargs: stack.redis)
    monkeypatch.setattr("driftguard.benchmark.loadtest.produce_rate", stack.produce)
    monkeypatch.setattr("driftguard.data.loader.load_stream_frame", lambda dataset: _kyoto_stream())
    config = {
        "kyoto": {"modes": ["static", "adaptive"], "rate_eps": 1000},
        "drain_timeout_s": 5,
        "drain_idle_s": 0,
    }
    result = adaptation.run_dataset("kyoto", config)
    assert set(result["modes"]) == {"static", "adaptive"}
    # the last month stays open until later events arrive
    assert stack.windows_per_pass == [len(MONTHS) - 1, len(MONTHS) - 1]
