"""Offline replay: one arm serves a recorded stream day by day and reads labels as they arrive."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from driftguard.benchmark.drift_benchmark import label_arrivals
from driftguard.data.kyoto import EventArrays
from driftguard.decisions.log import Decisions, Labelled, ReplayLog
from driftguard.recovery.model import DAY_MS, Model, Scorer, fit_model, newest_per_class
from driftguard.recovery.quality import ATTACK, NORMAL
from driftguard.recovery.segments import Segmenter

# ============= Constants =============

NEVER = np.iinfo(np.int64).max


# ============= Stream =============


@dataclass(frozen=True)
class Stream:
    """
    Labelled events in time order.

    Events before position `start` are history: the first model learns from them and no arm serves
    them. `label_time` is the event time at which each label arrives.
    """

    x: np.ndarray
    label: np.ndarray
    event_time: np.ndarray
    segment: np.ndarray
    label_time: np.ndarray
    segments: list[str]
    start: int

    @classmethod
    def build(
        cls,
        arrays: EventArrays,
        segmenter: Segmenter,
        start_ms: int,
        delay: dict[str, int],
        seed: int,
    ) -> "Stream":
        """
        Give every event a segment and a label delay.

        Parameters
        ----------
        arrays : EventArrays
            Events in time order.
        segmenter : Segmenter
            Segment definition of the source.
        start_ms : int
            First event time that is served.
        delay : dict
            Label delay in events, `{min, max}`, drawn uniformly.
        seed : int
            Seed of the delays.
        """
        n = len(arrays.event_time)
        rng = np.random.default_rng(seed)
        arrival = label_arrivals(n, 1.0, int(delay["min"]), int(delay["max"]), rng)
        label_time = np.full(n, NEVER)
        inside = arrival < n
        label_time[inside] = arrays.event_time[arrival[inside]]
        return cls(
            x=arrays.x,
            label=arrays.label,
            event_time=arrays.event_time,
            segment=segmenter.codes(arrays.x),
            label_time=label_time,
            segments=segmenter.names,
            start=int(np.searchsorted(arrays.event_time, start_ms)),
        )

    @property
    def start_ms(self) -> int:
        """Start of the first served day."""
        return int(self.event_time[self.start]) // DAY_MS * DAY_MS

    def known(self, after_ms: int, now_ms: int) -> np.ndarray:
        """Positions of events later than `after_ms` whose label had arrived by `now_ms`."""
        first, last = np.searchsorted(self.event_time, [after_ms, now_ms], side="right")
        return first + np.flatnonzero(self.label_time[first:last] <= now_ms)


# ============= Training =============


class Trainer:
    """
    Trains models with the recipe that the arms share.

    A model depends on the labels that had arrived and on nothing an arm did, so arms that retrain
    on the same day get the same model.

    Parameters
    ----------
    stream : Stream
        Source of the training rows.
    recipe : dict
        `training` block of the recovery policy.
    budget : float
        False-alarm budget of every threshold.
    lightgbm : dict
        Model parameters.
    seed : int
        LightGBM seed.
    """

    def __init__(
        self,
        stream: Stream,
        recipe: dict[str, Any],
        budget: float,
        lightgbm: dict[str, Any],
        seed: int,
    ):
        self.stream = stream
        self.recipe = recipe
        self.budget = budget
        self.lightgbm = lightgbm
        self.seed = seed
        self._models: dict[int, tuple[Model | None, np.ndarray]] = {}

    def first(self) -> Model:
        """The model that serves first, trained on all of the history."""
        rows = self.stream.known(-1, self.stream.start_ms)
        model = self._fit(rows, "first")
        if model is None:
            raise ValueError("the history needs normal and attack rows on its held-out days")
        return model

    def train(self, now_ms: int) -> tuple[Model | None, np.ndarray]:
        """The model for `now_ms` and the positions of the rows it learned from."""
        if now_ms not in self._models:
            window = int(self.recipe["window_days"]) * DAY_MS
            rows = self.stream.known(now_ms - window, now_ms)
            label, event_time = self.stream.label[rows], self.stream.event_time[rows]
            limit = int(self.recipe["max_rows_per_class"])
            rows = rows[newest_per_class(label, event_time, limit)]
            version = str(np.datetime64(now_ms, "ms").astype("datetime64[D]"))
            self._models[now_ms] = self._fit(rows, version), rows
        return self._models[now_ms]

    def _fit(self, rows: np.ndarray, version: str) -> Model | None:
        stream = self.stream
        return fit_model(
            stream.x[rows],
            stream.label[rows],
            stream.event_time[rows],
            stream.segment[rows],
            len(stream.segments),
            version,
            self.budget,
            int(self.recipe["holdout_every_days"]),
            self.lightgbm,
            self.seed,
        )


# ============= Host =============


@dataclass(frozen=True)
class Deployment:
    """A change of the serving model or of its threshold."""

    at_ms: int
    version: str
    threshold: float
    model: Scorer = field(repr=False, compare=False)


class ReplayHost:
    """
    Serves one arm on a stream: records its decisions and hands out labels as they arrive.

    Parameters
    ----------
    stream : Stream
        Events to serve.
    trainer : Trainer
        Shared training recipe.
    rows_per_class : int or None
        Most labelled rows of each class handed out per read, sampled at random; None for all.
    seed : int
        Seed of the sample.
    """

    def __init__(
        self, stream: Stream, trainer: Trainer, rows_per_class: int | None = None, seed: int = 0
    ):
        self.stream = stream
        self.segments = stream.segments
        self.trainer = trainer
        self.rows_per_class = rows_per_class
        self.seed = seed
        self.log = ReplayLog(stream.event_time)
        self.log.add_labels(np.arange(len(stream.label)), stream.label, stream.label_time)
        self.model: Scorer | None = None
        self.deployments: list[Deployment] = []
        self.trained_at: list[int] = []
        # labelled events that the arm has read, for monitoring, comparison, or training
        self.used = np.zeros(len(stream.label), dtype=bool)
        # events that a person decided instead of the model, and the segment holds that sent them
        self.review = np.zeros(len(stream.label), dtype=bool)
        self.holds: Any = None

    def read(self, after_ms: int, until_ms: int) -> Labelled:
        """Decisions whose label arrived in (after_ms, until_ms], at most `rows_per_class` each."""
        rows = self.log.labelled(after_ms, until_ms)
        if self.rows_per_class is not None:
            rng = np.random.default_rng([self.seed, until_ms // DAY_MS])
            keep = [np.flatnonzero(rows.label == value) for value in (NORMAL, ATTACK)]
            size = self.rows_per_class
            keep = [k if len(k) <= size else rng.choice(k, size, replace=False) for k in keep]
            rows = rows.take(np.sort(np.concatenate(keep)))
        self.used[rows.keys] = True
        return rows

    def train(self, now_ms: int) -> Model | None:
        """Train on labels that had arrived by `now_ms`; None when a class is missing."""
        model, rows = self.trainer.train(now_ms)
        self.note_training(rows, now_ms)
        return model

    def note_training(self, rows: np.ndarray, now_ms: int) -> None:
        """Count a training run and the labels it read."""
        self.trained_at.append(now_ms)
        self.used[rows] = True

    def score(self, model: Scorer, rows: Labelled) -> np.ndarray:
        """Scores of a model that is not serving, for these events."""
        return model.predict(self.stream.x[rows.keys])

    def deploy(self, model: Scorer, now_ms: int) -> None:
        """Serve this model and threshold from `now_ms` on."""
        self.model = model
        self.deployments.append(Deployment(now_ms, model.version, model.threshold, model))

    def serve(self, first: int, last: int) -> None:
        """Score the events at these positions and record the decisions."""
        stream, model = self.stream, self.model
        score = model.predict(stream.x[first:last])
        self.log.record(
            Decisions(
                keys=np.arange(first, last),
                event_time=stream.event_time[first:last],
                score=score,
                decision=(score >= model.threshold).astype(np.int8),
                segment=stream.segment[first:last],
                model=model.version,
                threshold=model.threshold,
            )
        )


# ============= Loop =============


def replay(host: ReplayHost, act: Callable[[int], Any]) -> None:
    """Serve the stream day by day; `act(now_ms)` runs at the start of a day, before its events."""
    event_time = host.stream.event_time
    first = host.stream.start
    while first < len(event_time):
        now_ms = int(event_time[first]) // DAY_MS * DAY_MS
        act(now_ms)
        last = int(np.searchsorted(event_time, now_ms + DAY_MS))
        host.serve(first, last)
        first = last
