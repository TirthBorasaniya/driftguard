"""A model with its operating point, and the recipe that trains one from labelled decisions."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from driftguard.common.clock import MINUTE_MS
from driftguard.recovery.quality import ATTACK, NORMAL, ErrorTable, budget_threshold
from driftguard.training.train import train_model

# ============= Model =============


@dataclass(frozen=True)
class Scorer:
    """
    What serving needs.

    Attributes
    ----------
    version : str
        Identifies the trained model; a threshold reset keeps it.
    predict : callable
        Feature matrix to scores.
    threshold : float
        An event alarms when its score reaches this value.
    """

    version: str
    predict: Callable[[np.ndarray], np.ndarray]
    threshold: float


@dataclass(frozen=True)
class Model(Scorer):
    """
    A scorer and what is known about its errors on the held-out hours.

    Attributes
    ----------
    recall : float
        Recall at the first threshold; the reference that later windows are compared with.
    normal, attack : ErrorTable
        Errors per segment, the healthy side of the first explanation.
    """

    recall: float
    normal: ErrorTable
    attack: ErrorTable

    def as_dict(self) -> dict[str, Any]:
        """Everything but the scorer, as plain values for JSON."""
        return {
            "version": self.version,
            "threshold": self.threshold,
            "recall": self.recall,
            "normal": self.normal.as_dict(),
            "attack": self.attack.as_dict(),
        }

    @classmethod
    def from_dict(
        cls, saved: dict[str, Any], predict: Callable[[np.ndarray], np.ndarray]
    ) -> "Model":
        """The model that `as_dict` described, with its scorer."""
        tables = {name: ErrorTable.from_dict(saved[name]) for name in ("normal", "attack")}
        return cls(saved["version"], predict, saved["threshold"], saved["recall"], **tables)


# ============= Recipe =============


def newest_per_class(label: np.ndarray, event_time: np.ndarray, limit: int) -> np.ndarray:
    """Positions of the newest `limit` events of each class, in time order."""
    order = np.argsort(event_time, kind="stable")
    keep = [order[label[order] == value][-limit:] for value in (NORMAL, ATTACK)]
    keep = np.concatenate(keep)
    return keep[np.argsort(event_time[keep], kind="stable")]


def held_out(event_time: np.ndarray, holdout: dict[str, int]) -> np.ndarray:
    """
    Rows that set the threshold instead of teaching the model: one block of time in `every`.

    Neighbouring events stay on the same side. A block is much shorter than a day, so each day is on
    both sides. With whole days, the busiest day of a new kind of traffic could end up only on the
    side that sets the threshold: the model scored it as attacks and the threshold rose above them.
    """
    length, every = int(holdout["block_minutes"]) * MINUTE_MS, int(holdout["every"])
    _, block = np.unique(event_time // length, return_inverse=True)
    return block % every == every // 2


def both_classes(label: np.ndarray) -> bool:
    """True when these rows hold normal events and attacks."""
    return bool((label == NORMAL).any() and (label == ATTACK).any())


def operating_point(
    score: np.ndarray, label: np.ndarray, segment: np.ndarray, n_segments: int, budget: float
) -> dict[str, Any]:
    """
    Threshold at the false-alarm budget and what it means on the same held-out rows.

    The scores must be the ones that will be served. An exported model can differ from the trained
    one in the last digits, which is enough to move a group of equal scores across the threshold.

    Returns
    -------
    point : dict
        `threshold`, `recall`, and the error tables `normal` and `attack` of a `Model`.
    """
    threshold = budget_threshold(score[label == NORMAL], budget)
    alarm = score >= threshold
    normal, attack = label == NORMAL, label == ATTACK
    return {
        "threshold": threshold,
        "recall": float(alarm[attack].mean()),
        "normal": ErrorTable.count(segment[normal], alarm[normal], n_segments),
        "attack": ErrorTable.count(segment[attack], ~alarm[attack], n_segments),
    }


def fit_model(
    x: np.ndarray,
    label: np.ndarray,
    event_time: np.ndarray,
    segment: np.ndarray,
    n_segments: int,
    version: str,
    budget: float,
    holdout: dict[str, int],
    lightgbm: dict[str, Any],
    seed: int,
) -> Model | None:
    """
    Train on most hours and set the operating point on the others.

    Parameters
    ----------
    x, label, event_time, segment : np.ndarray
        Training rows.
    n_segments : int
        Number of segments of the source.
    version : str
        Version of the new model.
    budget : float
        False-alarm budget of the threshold.
    holdout : dict
        `{every, block_minutes}`, see `held_out`.
    lightgbm : dict
        Model parameters.
    seed : int
        LightGBM seed.

    Returns
    -------
    model : Model or None
        None when one part lacks a class.
    """
    held = held_out(event_time, holdout)
    if not (both_classes(label[held]) and both_classes(label[~held])):
        return None
    booster = train_model(x[~held], label[~held], lightgbm, seed)[0].booster_
    threads = int(lightgbm.get("n_jobs", 0))

    def predict(rows: np.ndarray) -> np.ndarray:
        """Attack probability of every row."""
        return booster.predict(rows, num_threads=threads)

    point = operating_point(predict(x[held]), label[held], segment[held], n_segments, budget)
    return Model(version=version, predict=predict, **point)
