"""A model with its operating point, and the recipe that trains one from labelled decisions."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from driftguard.recovery.quality import ATTACK, NORMAL, ErrorTable, budget_threshold
from driftguard.training.train import train_model

# ============= Constants =============

DAY_MS = 86_400_000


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
    A scorer and what is known about its errors on held-out days.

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


# ============= Recipe =============


def newest_per_class(label: np.ndarray, event_time: np.ndarray, limit: int) -> np.ndarray:
    """Positions of the newest `limit` events of each class, in time order."""
    order = np.argsort(event_time, kind="stable")
    keep = [order[label[order] == value][-limit:] for value in (NORMAL, ATTACK)]
    keep = np.concatenate(keep)
    return keep[np.argsort(event_time[keep], kind="stable")]


def fit_model(
    x: np.ndarray,
    label: np.ndarray,
    event_time: np.ndarray,
    segment: np.ndarray,
    n_segments: int,
    version: str,
    budget: float,
    holdout_every_days: int,
    lightgbm: dict[str, Any],
    seed: int,
) -> Model | None:
    """
    Train on most days and set the operating point on the others.

    Every `holdout_every_days`-th day is held out, so both parts cover the whole window,
    including its newest days, and neighbouring events stay on the same side.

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
    holdout_every_days : int
        One day in this many is held out.
    lightgbm : dict
        Model parameters.
    seed : int
        LightGBM seed.

    Returns
    -------
    model : Model or None
        None when one part lacks a class.
    """
    _, day = np.unique(event_time // DAY_MS, return_inverse=True)
    held = day % holdout_every_days == holdout_every_days // 2
    for part in (label[held], label[~held]):
        if not (part == NORMAL).any() or not (part == ATTACK).any():
            return None
    booster = train_model(x[~held], label[~held], lightgbm, seed)[0].booster_
    threads = int(lightgbm.get("n_jobs", 0))

    def predict(rows: np.ndarray) -> np.ndarray:
        """Attack probability of every row."""
        return booster.predict(rows, num_threads=threads)

    score, label, segment = predict(x[held]), label[held], segment[held]
    threshold = budget_threshold(score[label == NORMAL], budget)
    alarm = score >= threshold
    normal, attack = label == NORMAL, label == ATTACK
    return Model(
        version=version,
        predict=predict,
        threshold=threshold,
        recall=float(alarm[attack].mean()),
        normal=ErrorTable.count(segment[normal], alarm[normal], n_segments),
        attack=ErrorTable.count(segment[attack], ~alarm[attack], n_segments),
    )
