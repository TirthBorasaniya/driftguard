"""The arms that E6 compares: when to retrain, and what a new model must show before it serves."""

from typing import Any

import numpy as np
import pandas as pd

from driftguard.benchmark.replay import ReplayHost
from driftguard.decisions.log import Labelled
from driftguard.monitor.main import MonitorCore
from driftguard.monitor.reference import build_reference
from driftguard.monitor.windows import ClosedWindow, month_id
from driftguard.recovery.controller import ModelKeeper
from driftguard.recovery.model import Model, Scorer
from driftguard.training.gate import shadow_gate
from driftguard.training.train import predict_scores, select_threshold, train_model
from driftguard.training.window import split_window

# ============= Fixed schedules =============


class StaticArm:
    """Serves the first model for the whole stream."""

    def __init__(self, host: ReplayHost, first: Model):
        host.deploy(first, host.stream.start_ms)

    def act(self, now_ms: int) -> None:
        """Do nothing."""


class MonthlyArm:
    """Retrains on the first day of every month and always deploys the new model."""

    def __init__(self, host: ReplayHost, first: Model):
        self.host = host
        self.month = month_id(host.stream.start_ms)
        host.deploy(first, host.stream.start_ms)

    def act(self, now_ms: int) -> None:
        """Retrain when a new month starts."""
        if month_id(now_ms) == self.month:
            return
        self.month = month_id(now_ms)
        model = self.host.train(now_ms)
        if model is not None:
            self.host.deploy(model, now_ms)


# ============= Same rules as the recovery policy =============


class ScheduledArm(ModelKeeper):
    """
    Retrains on the first day of every `months`-th month; a new model serves if it wins a trial.

    Labels are read only while two models are compared, because the schedule itself needs none.
    """

    def __init__(
        self, config: dict[str, Any], host: ReplayHost, model: Model, now_ms: int, months: int
    ):
        self.months = months
        self.period = self._period(now_ms)
        super().__init__(config, host, model, now_ms)

    def _period(self, now_ms: int) -> int:
        """Number of the period that holds this time."""
        month = np.datetime64(now_ms, "ms").astype("datetime64[M]")
        return int(month.astype(np.int64)) // self.months

    def _read(self, now_ms: int) -> Labelled:
        if self.trial is None and self.probation is None:
            self._read_until = now_ms
        return super()._read(now_ms)

    def _decide(self, rows: Labelled, now_ms: int) -> None:
        """Retrain when a new period starts."""
        if self._period(now_ms) != self.period:
            self.period = self._period(now_ms)
            self._retrain(now_ms, "scheduled")


class ErrorTriggeredArm(ModelKeeper):
    """
    Retrains as soon as a labelled window is past a limit; a new model serves if it wins a trial.

    This is the recovery policy without its judgement: no wait for a confirmation, no threshold
    reset, no explanation, and no question to a person. After a refused model it retrains on the
    next window that is past a limit.
    """

    def _decide(self, rows: Labelled, now_ms: int) -> None:
        """Retrain when a full window is past a limit and no trial is running."""
        window = self._next_window(rows)
        if window is None or self.trial is not None:
            return
        past = self._past_limits(*self._tables(window), o_sure=True)
        if past:
            self._retrain(now_ms, " and ".join(past))


# ============= Live system =============


class DriftTriggeredArm:
    """
    The live system's policy: monthly drift signals, then a gate on PR-AUC.

    It runs the monitor's own signals and policy, the live training split, and the live shadow
    gate. The canary stage is left out: its guardrails check latency, errors, and the share of
    alarms, not ranking quality. The data quality check is left out too: Kyoto windows pass it
    (DECISIONS D-022).

    Parameters
    ----------
    host : ReplayHost
        Host that hands out every label.
    dataset : str
        Dataset whose features the monitor reads.
    configs : dict
        Contents of the `model`, `drift_policy`, `retrain`, and `rollout` configs.
    seed : int
        LightGBM seed.
    """

    def __init__(self, host: ReplayHost, dataset: str, configs: dict[str, dict], seed: int):
        self.host = host
        self.configs = configs
        self.seed = seed
        self.core = MonitorCore(dataset, configs["drift_policy"], None, window_mode="month")
        self.month_start = host.stream.start
        self.candidate: tuple[Scorer, pd.DataFrame] | None = None
        self.since_ms = self._read_until = host.stream.start_ms
        self.shadow: list[np.ndarray] = []
        first = self._fit(host.stream.known(-1, self.since_ms), "first")
        if first is None:
            raise ValueError("the history needs attacks in every split")
        self._serve(first, self.since_ms)

    def _fit(self, rows: np.ndarray, version: str) -> tuple[Scorer, pd.DataFrame] | None:
        """
        Train as the live flow does; returns the model and its reference rows.

        None when the live run would end without a model: too few attacks, or a single class to
        learn from.
        """
        stream = self.host.stream
        retrain, model_config = self.configs["retrain"], self.configs["model"]
        splits = split_window(
            pd.DataFrame({"row": rows}),
            float(retrain["holdout_fraction"]),
            float(retrain["validation_fraction"]),
        )
        fit, validation, holdout = (
            part["row"].to_numpy() for part in (splits.fit, splits.validation, splits.holdout)
        )
        label = stream.label
        if (
            len(np.unique(label[fit])) < 2
            or not label[validation].any()
            or label[holdout].sum() < int(retrain["min_holdout_positives"])
        ):
            return None
        fitted, _ = train_model(stream.x[fit], label[fit], model_config["lightgbm"], self.seed)

        def predict(x: np.ndarray) -> np.ndarray:
            """Attack probability of every row."""
            return predict_scores(fitted, x)

        threshold = select_threshold(
            label[validation], predict(stream.x[validation]), float(model_config["target_recall"])
        )
        training = np.concatenate([fit, validation])
        if len(training) > int(retrain["reference_max_rows"]):
            rng = np.random.default_rng(self.seed)
            training = rng.choice(training, int(retrain["reference_max_rows"]), replace=False)
        reference = pd.DataFrame(stream.x[training], columns=self.core.features)
        reference["score"] = predict(stream.x[training])
        return Scorer(version, predict, threshold), reference

    def _serve(self, fitted: tuple[Scorer, pd.DataFrame], now_ms: int) -> None:
        """Deploy a model and compare later months with its training data."""
        model, frame = fitted
        policy = self.configs["drift_policy"]
        reference = build_reference(
            model.version,
            frame,
            self.core.features,
            int(policy["psi_bins"]),
            int(policy["evidently_max_rows"]),
        )
        self.core.set_reference(reference, o_promotion=bool(self.host.deployments))
        self.host.deploy(model, now_ms)

    def act(self, now_ms: int) -> None:
        """Feed the labels that arrived, judge an open shadow stage, and close a finished month."""
        rows = self.host.read(self._read_until, now_ms)
        self._read_until = now_ms
        self.core.policy.add_labels(len(rows))
        self.core.adwin.update((rows.decision != rows.label).astype(int).tolist())
        if self.candidate is not None:
            self.shadow.append(rows.keys[rows.event_time >= self.since_ms])
            self._judge_shadow(now_ms)
        self._close_month(now_ms)

    def _judge_shadow(self, now_ms: int) -> None:
        rollout = self.configs["rollout"]
        keys = np.concatenate(self.shadow)[: int(rollout["shadow_min_labeled"])]
        label = self.host.stream.label[keys]
        if len(keys) < int(rollout["shadow_min_labeled"]) or not label.any():
            return
        gate = shadow_gate(
            label,
            self.host.log.score[keys],
            self.candidate[0].predict(self.host.stream.x[keys]),
            float(rollout["promotion_margin"]),
            int(rollout["bootstrap_resamples"]),
            int(rollout["bootstrap_seed"]),
        )
        candidate, self.candidate = self.candidate, None
        if gate.decision == "promote":
            self._serve(candidate, now_ms)

    def _close_month(self, now_ms: int) -> None:
        """Evaluate the open month once enough later events were seen, and retrain on drift."""
        stream, times = self.host.stream, self.host.stream.event_time
        month = np.datetime64(int(times[self.month_start]), "ms").astype("datetime64[M]")
        end_ms = int((month + 1).astype("datetime64[ms]").astype(np.int64))
        last, now = np.searchsorted(times, [end_ms, now_ms])
        if now - last < int(self.configs["drift_policy"]["month_close_after_events"]):
            return
        window = ClosedWindow(
            str(month),
            np.asarray(stream.x[self.month_start : last], dtype=np.float64),
            self.host.log.score[self.month_start : last],
            end_ms - 1,
        )
        self.month_start = int(last)
        signals = self.core.compute_signals(window)
        decision = self.core.policy.evaluate(window.window_id, signals, o_gx_ok=True)
        if not decision.emit or self.candidate is not None:
            return
        rows = stream.known(-1, window.end_event_time_ms)
        rows = rows[-int(self.configs["retrain"]["train_window_labeled"]) :]
        self.host.note_training(rows, now_ms)
        self.candidate = self._fit(rows, window.window_id)
        self.since_ms, self.shadow = now_ms, []
