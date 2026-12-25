"""Synthetic breaks on real days: remove, add, or shift one segment at a known moment."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from driftguard.data.kyoto import EventArrays
from driftguard.recovery.model import DAY_MS
from driftguard.recovery.quality import ATTACK, NORMAL
from driftguard.recovery.segments import Segmenter

# ============= Constants =============

# draws of days and break before giving up on a scenario
ATTEMPTS = 50


# ============= Scenario =============


@dataclass(frozen=True)
class Break:
    """
    The injected change, or `kind` none.

    `segment` is the segment that was changed. `looks_like` says for an added or shifted segment
    which class its events imitate: normal traffic that looks like attacks raises false alarms, and
    attacks that look like normal traffic are missed.
    """

    kind: str
    at_ms: int
    segment: str | None = None
    looks_like: str | None = None
    size: float | None = None


@dataclass(frozen=True)
class Scenario:
    """Events with at most one break; those before `start_ms` train the first model."""

    arrays: EventArrays
    start_ms: int
    injected: Break


class ScenarioMaker:
    """
    Builds scenarios from real days in random order.

    Shuffling the days of one stretch keeps the variation from day to day but removes any trend, so
    the only lasting change is the injected one. No day appears twice, so a retrained model never
    meets an event again.

    Parameters
    ----------
    arrays : EventArrays
        Events in time order.
    segmenter : Segmenter
        Segment definition of the source; its columns are overwritten to move an event to another
        segment.
    first_ms, end_ms : int
        Time range that the days are taken from.
    config : dict
        `scenarios` block of `configs/eval/e7.yaml`.
    """

    def __init__(
        self,
        arrays: EventArrays,
        segmenter: Segmenter,
        first_ms: int,
        end_ms: int,
        config: dict[str, Any],
    ):
        self.arrays = arrays
        self.segmenter = segmenter
        self.config = config
        self.segment = segmenter.codes(arrays.x)
        first, end = np.searchsorted(arrays.event_time, [first_ms, end_ms])
        day = arrays.event_time[first:end] // DAY_MS
        self.days, starts = np.unique(day, return_index=True)
        self.bounds = np.append(starts, end - first) + first
        self._values = segment_values(segmenter)

    def make(self, kind: str, seed: int) -> Scenario:
        """
        One scenario.

        Parameters
        ----------
        kind : str
            `none`, `remove`, `add`, or `shift`.
        seed : int
            Seed of every random choice.
        """
        rng = np.random.default_rng(seed)
        for _ in range(ATTEMPTS):
            scenario = self._try(kind, rng)
            if scenario is not None:
                return scenario
        raise ValueError(f"no stretch of days allows a break of kind {kind}")

    def _try(self, kind: str, rng: np.random.Generator) -> Scenario | None:
        """One draw of days and break; None when no segment is eligible in these days."""
        config = self.config
        n_history, n_served = int(config["history_days"]), int(config["served_days"])
        size = n_history + n_served
        first = int(rng.integers(0, len(self.days) - size + 1))
        order = first + rng.permutation(size)
        rows = [np.arange(self.bounds[d], self.bounds[d + 1]) for d in order]
        time = [
            self.arrays.event_time[r] % DAY_MS + number * DAY_MS for number, r in enumerate(rows)
        ]
        rows, time = np.concatenate(rows), np.concatenate(time)
        x, label = self.arrays.x[rows].copy(), self.arrays.label[rows].copy()
        segment = self.segment[rows]
        low, high = config["break_day"]
        at_ms = int((n_history + rng.integers(low, high + 1)) * DAY_MS + rng.integers(DAY_MS))
        injected = Break("none", at_ms)
        if kind != "none":
            change = {"remove": self._remove, "add": self._add, "shift": self._shift}[kind]
            changed = change(rng, x, label, time, segment, at_ms)
            if changed is None:
                return None
            x, label, time, injected = changed
        by_time = np.argsort(time, kind="stable")
        arrays = EventArrays(self.arrays.features, x[by_time], label[by_time], time[by_time])
        return Scenario(arrays, n_history * DAY_MS, injected)

    # ----- changes -----

    def _large(self, segment: np.ndarray, label: np.ndarray, value: int | None) -> np.ndarray:
        """Segments with enough of the traffic, and enough events of a class when one is given."""
        n = len(self.segmenter.names)
        enough = np.bincount(segment, minlength=n) >= self.config["large_share"] * len(segment)
        if value is not None:
            own = np.bincount(segment[label == value], minlength=n)
            enough &= own >= self.config["class_share"] * len(segment)
        return np.flatnonzero(enough)

    def _remove(self, rng, x, label, time, segment, at_ms):
        """One large segment falls silent."""
        eligible = self._large(segment, label, None)
        if not len(eligible):
            return None
        target = int(rng.choice(eligible))
        keep = (segment != target) | (time < at_ms)
        injected = Break("remove", at_ms, self.segmenter.names[target])
        return x[keep], label[keep], time[keep], injected

    def _add(self, rng, x, label, time, segment, at_ms):
        """Normal traffic of a kind that was rare or unknown appears."""
        names = self.segmenter.names
        possible = np.bincount(self.segment, minlength=len(names)) > 0
        possible[[names.index(name) for name in self.config["new_segments"]]] = True
        share = np.bincount(segment, minlength=len(names)) / len(segment)
        target = int(rng.choice(np.flatnonzero(possible & (share < self.config["rare_share"]))))
        looks_like = rng.choice(["normal", "attack"])
        size = float(rng.uniform(*self.config["added_share"]))
        after = np.flatnonzero(time >= at_ms)
        count = int(size * len(after))
        donors = np.flatnonzero(label == (NORMAL if looks_like == "normal" else ATTACK))
        added = self._moved(x[rng.choice(donors, count)], target)
        x = np.concatenate([x, added])
        label = np.concatenate([label, np.full(count, NORMAL, label.dtype)])
        time = np.concatenate([time, rng.choice(time[after], count)])
        return x, label, time, Break("add", at_ms, names[target], str(looks_like), size)

    def _shift(self, rng, x, label, time, segment, at_ms):
        """Part of one class in a large segment starts to look like the other class."""
        looks_like = rng.choice(["normal", "attack"])
        value, other = (NORMAL, ATTACK) if looks_like == "attack" else (ATTACK, NORMAL)
        eligible = self._large(segment, label, value)
        if not len(eligible):
            return None
        target = int(rng.choice(eligible))
        size = float(rng.uniform(*self.config["shifted_share"]))
        own = np.flatnonzero((segment == target) & (label == value) & (time >= at_ms))
        own = own[rng.random(len(own)) < size]
        donors = rng.choice(np.flatnonzero(label == other), len(own))
        x[own] = self._moved(x[donors], target)
        name = self.segmenter.names[target]
        return x, label, time, Break("shift", at_ms, name, str(looks_like), size)

    def _moved(self, x: np.ndarray, target: int) -> np.ndarray:
        """The same events, moved to another segment."""
        x = x.copy()
        for column, value in zip(self.segmenter.columns, self._values[target], strict=True):
            x[:, column.index] = value
        return x


def segment_values(segmenter: Segmenter) -> np.ndarray:
    """
    Column values that put an event in each segment, shape (segments, columns).

    An unknown value is written as -1, as the adapter does. Ranges are not supported.
    """
    columns = []
    for column in segmenter.columns:
        if column.values is None:
            raise ValueError("injected breaks need segments with listed values")
        columns.append([*column.values, -1.0])
    grid = np.meshgrid(*columns, indexing="ij")
    return np.stack([axis.ravel() for axis in grid], axis=1)


# ============= Runs =============


def make_all(
    maker: ScenarioMaker, kinds: dict[str, int], first_seed: int
) -> list[tuple[int, Callable[[], Scenario]]]:
    """Seeds and builders for every scenario, so that one is in memory at a time."""
    plan = []
    for kind, count in kinds.items():
        for _ in range(count):
            seed = first_seed + len(plan)
            plan.append((seed, lambda kind=kind, seed=seed: maker.make(kind, seed)))
    return plan
