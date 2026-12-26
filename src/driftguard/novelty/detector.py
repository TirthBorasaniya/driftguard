"""Unknown-attack detector: two parts that learn from normal events only."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np

from driftguard.recovery.quality import budget_threshold
from driftguard.training.train import train_model

# ============= Constants =============

COMBINATION, EXTREME = "unusual combination", "extreme values"
# value of each part in a flag; an event that both parts flag has the sum
PARTS = {COMBINATION: 1, EXTREME: 2}
Scorer = Callable[[np.ndarray], np.ndarray]


def describe(flag: int) -> str | None:
    """Why an event was flagged, in words; None when it was not."""
    return ", ".join(name for name, value in PARTS.items() if int(flag) & value) or None


# ============= Unusual combination =============


def mix_rows(
    rows: np.ndarray, n: int, keep: Sequence[float], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """
    Artificial events that have only ordinary values, in combinations that do not belong together.

    Each one starts as a normal event and takes some of its columns from other normal events, every
    column from another one.

    Parameters
    ----------
    rows : np.ndarray
        Normal events, shape (m, f).
    n : int
        Number of artificial events.
    keep : (float, float)
        The share of columns that an event keeps is drawn between these limits.
    rng : np.random.Generator
        Source of randomness.

    Returns
    -------
    mixed, origin : tuple of np.ndarray
        Artificial events, shape (n, f), and the position of the event each one started as.
    """
    origin = rng.integers(0, len(rows), n)
    mixed = rows[origin]
    swapped = rng.random(mixed.shape) >= rng.uniform(*keep, (n, 1))
    for column in range(mixed.shape[1]):
        own = np.flatnonzero(swapped[:, column])
        mixed[own, column] = rows[rng.integers(0, len(rows), len(own)), column]
    return mixed, origin


def fit_combination(
    normal: np.ndarray, config: dict[str, Any], lightgbm: dict[str, Any], seed: int
) -> lgb.LGBMClassifier:
    """
    Train the model that tells normal events from mixed ones.

    Parameters
    ----------
    normal : np.ndarray
        Normal events, shape (m, f).
    config : dict
        `combination` block of `configs/novelty.yaml`.
    lightgbm : dict
        Model parameters of the classifier; the number of trees and their rate come from `config`.
    seed : int
        Seed of the mixed events and of LightGBM.

    Returns
    -------
    model : lgb.LGBMClassifier
        Its probability is high for events that look mixed.
    """
    rng = np.random.default_rng(seed)
    n = min(int(config["rows"]), len(normal))
    real = normal[np.sort(rng.choice(len(normal), n, replace=False))]
    mixed, _ = mix_rows(normal, n, config["keep"], rng)
    changes = {name: config[name] for name in ("n_estimators", "learning_rate")}
    label = np.repeat(np.array([0, 1], dtype=np.int8), n)
    return train_model(np.concatenate([real, mixed]), label, {**lightgbm, **changes}, seed)[0]


# ============= Extreme values =============


@dataclass(frozen=True)
class ExtremeValues:
    """
    How far the columns of an event lie above normal traffic.

    Attributes
    ----------
    levels : np.ndarray
        Row k holds, per column, a value that at most one in 10^((k + 1) / steps_per_decade) normal
        events exceeds. Shape (levels, columns).
    steps_per_decade : int
        Levels per power of ten.
    largest : int
        Number of columns that count, the most extreme ones of each event.
    """

    levels: np.ndarray
    steps_per_decade: int
    largest: int

    @classmethod
    def fit(cls, normal: np.ndarray, config: dict[str, Any]) -> "ExtremeValues":
        """Read the levels off normal events; `config` is the `extreme` block of the settings."""
        steps = int(config["steps_per_decade"])
        exponent = np.arange(1, steps * int(config["decades"]) + 1) / steps
        levels = np.quantile(normal, 1 - 10.0**-exponent, axis=0, method="higher")
        return cls(levels, steps, int(config["largest"]))

    def score(self, x: np.ndarray) -> np.ndarray:
        """Powers of ten of normal events below each value, summed over the extreme columns."""
        exceeded = np.empty(x.shape, dtype=np.int64)
        for column in range(x.shape[1]):
            exceeded[:, column] = np.searchsorted(self.levels[:, column], x[:, column])
        # columns that do not count come first
        first = max(x.shape[1] - self.largest, 0)
        most = np.partition(exceeded, first, axis=1)[:, first:] if first else exceeded
        return most.sum(axis=1) / self.steps_per_decade


# ============= Detector =============


def thresholds_at(held: Mapping[str, np.ndarray], budget: float) -> dict[str, float]:
    """
    Threshold of every part at which all of them together flag at most `budget` of these events.

    Parameters
    ----------
    held : mapping
        Part to its scores of normal events that no part has learned from.
    budget : float
        Share of normal events that may be flagged; each part gets an equal share of it.
    """
    return {name: budget_threshold(score, budget / len(held)) for name, score in held.items()}


@dataclass(frozen=True)
class Detector:
    """
    Flags the events that do not look like normal traffic.

    Attributes
    ----------
    combination : callable
        Feature matrix to the probability that an event is a mixed one.
    extreme : ExtremeValues
        Table of the values that normal traffic reaches.
    thresholds : dict
        Part to the score from which it flags an event.
    """

    combination: Scorer
    extreme: ExtremeValues
    thresholds: dict[str, float]

    def scores(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Score of every event by each part."""
        return {COMBINATION: self.combination(x), EXTREME: self.extreme.score(x)}

    def flags(self, x: np.ndarray) -> np.ndarray:
        """0 for an ordinary event, otherwise the sum of the `PARTS` that flag it; shape (n,)."""
        flags = np.zeros(len(x), dtype=np.int8)
        for name, score in self.scores(x).items():
            flags += (score >= self.thresholds[name]).astype(np.int8) * PARTS[name]
        return flags

    def as_dict(self) -> dict[str, Any]:
        """Everything but the scorer, as plain values for JSON."""
        return {
            "thresholds": self.thresholds,
            "steps_per_decade": self.extreme.steps_per_decade,
            "largest": self.extreme.largest,
            "levels": self.extreme.levels.tolist(),
        }

    @classmethod
    def from_dict(cls, saved: dict[str, Any], combination: Scorer) -> "Detector":
        """The detector that `as_dict` described, with its scorer."""
        extreme = ExtremeValues(
            np.array(saved["levels"]), int(saved["steps_per_decade"]), int(saved["largest"])
        )
        return cls(combination, extreme, dict(saved["thresholds"]))


def fit_detector(
    normal: np.ndarray,
    held: np.ndarray,
    config: dict[str, Any],
    lightgbm: dict[str, Any],
    seed: int,
    served: Callable[[lgb.LGBMClassifier], Scorer] | None = None,
) -> Detector:
    """
    Train both parts and set their thresholds.

    Parameters
    ----------
    normal, held : np.ndarray
        Normal events that teach the parts, and others that set the thresholds.
    config : dict
        `configs/novelty.yaml` content.
    lightgbm : dict
        Model parameters of the classifier.
    seed : int
        Seed of the training.
    served : callable or None
        Turns the trained model into the scorer that will be used, for example an exported one, so
        that the thresholds belong to its scores. By default the model itself scores.

    Returns
    -------
    detector : Detector
    """
    model = fit_combination(normal, config["combination"], lightgbm, seed)
    threads = int(lightgbm.get("n_jobs", 0))

    def native(x: np.ndarray) -> np.ndarray:
        """Probability of the trained model."""
        return model.booster_.predict(x, num_threads=threads)

    combination = native if served is None else served(model)
    extreme = ExtremeValues.fit(normal, config["extreme"])
    scores = {COMBINATION: combination(held), EXTREME: extreme.score(held)}
    return Detector(combination, extreme, thresholds_at(scores, float(config["budget"])))
