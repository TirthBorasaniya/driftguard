"""Training runs of the label-driven strategies: asked for once per day, found again by their id."""

import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from driftguard.common.logging import get_logger
from driftguard.common.metrics import RETRAINING_RUNS, RETRAINING_TRIGGERS
from driftguard.common.mlflow_client import Registry, model_name
from driftguard.orchestrator.triggers import PAUSE_KEY, TERMINAL_MAP
from driftguard.training.flow import STATUS_REGISTERED

# ============= Constants =============

logger = get_logger("orchestrator.runs")
SUBMIT_ATTEMPTS = 5


# ============= Runs =============


class Stopped(Exception):  # noqa: N818 - a request to stop, not an error
    """The service stops while a step waits; the step is repeated after the restart."""


class TrainingRuns:
    """
    Runs the training flow for a strategy and waits for the result.

    The id of a run is the source and the day it was asked for. A step that is repeated after a
    crash asks for the same id, and Prefect and the registry return the run that exists already.

    Parameters
    ----------
    dataset : str
        Source to train for.
    registry : Registry
        Where a finished run registers its model.
    redis_client : redis.Redis
        Holds the pause flag of the operator and of the data-quality check.
    submit : callable
        `submit(parameters, idempotency_key)`, returns the run id without waiting.
    state_of : callable
        Prefect state name of a run id, or None while it cannot be read.
    result_of : callable
        Final status that the flow reported for a trigger id, or None.
    complete : callable
        `complete(now_ms)` tells whether the training data has every label that the log has.
    stop : threading.Event
        Set when the service stops.
    poll_s, timeout_s : float
        Seconds between checks, and until a run counts as failed.
    settle_s : float
        Seconds after which training goes on without the labels that are still missing.
    """

    def __init__(
        self,
        dataset: str,
        registry: Registry,
        redis_client,
        submit: Callable[[dict[str, Any], str], str],
        state_of: Callable[[str], str | None],
        result_of: Callable[[str], str | None],
        complete: Callable[[int], bool],
        stop: threading.Event,
        poll_s: float = 5.0,
        timeout_s: float = 3600.0,
        settle_s: float = 60.0,
    ):
        self.dataset = dataset
        self.registry = registry
        self.redis = redis_client
        self.submit = submit
        self.state_of = state_of
        self.result_of = result_of
        self.complete = complete
        self.stop = stop
        self.poll_s = poll_s
        self.timeout_s = timeout_s
        self.settle_s = settle_s

    def train(self, now_ms: int) -> str | None:
        """
        Version that was trained on the labels up to `now_ms`, or None when no model came out of it.

        Raises
        ------
        Stopped
            If the service stops while the run goes on.
        """
        day = str(np.datetime64(now_ms, "ms").astype("datetime64[D]"))
        trigger_id = f"{self.dataset}-{day}"
        name = model_name(self.dataset)
        version = self.registry.find_trigger(name, trigger_id)
        if version is not None:
            return version
        paused = self.redis.get(PAUSE_KEY.format(dataset=self.dataset))
        if paused:
            logger.warning("retraining_paused", reason=paused, trigger_id=trigger_id)
            RETRAINING_TRIGGERS.labels(dataset=self.dataset, result="skipped_paused").inc()
            return None
        parameters = {
            "dataset": self.dataset,
            "trigger_id": trigger_id,
            "window_id": day,
            "window_end_ms": int(now_ms),
        }
        self._settle(now_ms)
        run_id = self._submit(parameters)
        if run_id is None:
            return None
        status = self._wait(trigger_id, run_id)
        RETRAINING_RUNS.labels(dataset=self.dataset, status=status).inc()
        logger.info("training_run_finished", trigger_id=trigger_id, status=status)
        if status != STATUS_REGISTERED:
            return None
        return self.registry.find_trigger(name, trigger_id)

    def _settle(self, now_ms: int) -> None:
        """
        Wait until the training data is as new as what the strategy has seen.

        Labels reach the offline store later than the log and in larger steps. A model that is
        trained too early would miss the newest traffic, which is the reason to train it.
        """
        deadline = time.monotonic() + self.settle_s
        while not self.complete(now_ms):
            if time.monotonic() >= deadline:
                logger.warning("training_data_incomplete", until_ms=now_ms)
                return
            if self.stop.wait(self.poll_s):
                raise Stopped

    def _submit(self, parameters: dict[str, Any]) -> str | None:
        """Run id, or None after several failed attempts; the strategy asks again on a later day."""
        for attempt in range(SUBMIT_ATTEMPTS):
            try:
                run_id = self.submit(parameters, parameters["trigger_id"])
            except Exception as exc:  # noqa: BLE001
                # Prefect API errors vary by transport; a short outage must not cost the retraining
                logger.warning("training_submit_failed", attempt=attempt, error=str(exc)[:200])
                if self.stop.wait(self.poll_s * 2**attempt):
                    raise Stopped from exc
                continue
            RETRAINING_TRIGGERS.labels(dataset=self.dataset, result="submitted").inc()
            return run_id
        RETRAINING_TRIGGERS.labels(dataset=self.dataset, result="submit_failed").inc()
        return None

    def _wait(self, trigger_id: str, run_id: str) -> str:
        """Final status of a run: what the flow reported, or how Prefect saw it end."""
        deadline = time.monotonic() + self.timeout_s
        while True:
            # the flow reports its result last, so a result without a finished run is complete too
            result = self.result_of(trigger_id)
            if result is not None:
                return result
            state = self.state_of(run_id)
            if state in TERMINAL_MAP:
                return self.result_of(trigger_id) or TERMINAL_MAP[state]
            if time.monotonic() >= deadline:
                return "timed_out"
            if self.stop.wait(self.poll_s):
                raise Stopped
