"""Quality of a model on labelled decisions: error rates with bounds and recall at a budget."""

from dataclasses import dataclass

import numpy as np

from driftguard.decisions.log import Labelled

# ============= Constants =============

NORMAL, ATTACK = 0, 1
Z95 = 1.959964


# ============= Rates =============


@dataclass(frozen=True)
class Rate:
    """A proportion with its 95% Wilson bounds."""

    count: int
    n: int

    @property
    def value(self) -> float:
        """Observed proportion; NaN without rows."""
        return self.count / self.n if self.n else float("nan")

    def _bound(self, sign: float) -> float:
        if not self.n:
            return 0.0 if sign < 0 else 1.0
        z2 = Z95**2
        centre = self.value + z2 / (2 * self.n)
        spread = Z95 * np.sqrt(self.value * (1 - self.value) / self.n + z2 / (4 * self.n**2))
        return float(np.clip((centre + sign * spread) / (1 + z2 / self.n), 0.0, 1.0))

    @property
    def low(self) -> float:
        """Lower 95% bound."""
        return self._bound(-1.0)

    @property
    def high(self) -> float:
        """Upper 95% bound."""
        return self._bound(1.0)

    def as_dict(self) -> dict[str, float | int]:
        """Values for evidence records."""
        return {"value": self.value, "low": self.low, "high": self.high, "n": self.n}


# ============= Budget threshold =============


def budget_threshold(normal_scores: np.ndarray, budget: float) -> float:
    """
    Lowest threshold that lets at most a `budget` share of these normal rows alarm.

    An event alarms when `score >= threshold`. Tied scores never exceed the budget: the threshold
    sits just above the first score that would break it.

    Parameters
    ----------
    normal_scores : np.ndarray
        Scores of normal rows, shape (n,), n >= 1.
    budget : float
        False-alarm budget in [0, 1).

    Returns
    -------
    threshold : float
    """
    if len(normal_scores) == 0:
        raise ValueError("a budget threshold needs normal rows")
    allowed = int(np.floor(budget * len(normal_scores) + 1e-9))
    first_over = np.partition(np.asarray(normal_scores, dtype=np.float64), -(allowed + 1))
    return float(np.nextafter(first_over[-(allowed + 1)], np.inf))


def recall_at_budget(label: np.ndarray, score: np.ndarray, budget: float) -> float:
    """Recall when the threshold is set on the same rows' normal scores at the budget."""
    label = np.asarray(label)
    threshold = budget_threshold(score[label == NORMAL], budget)
    return float((score[label == ATTACK] >= threshold).mean())


# ============= Errors per segment =============


@dataclass(frozen=True)
class ErrorTable:
    """
    Rows and errors per segment for one class.

    An error is an alarm on a normal row or a miss on an attack.
    """

    rows: np.ndarray
    errors: np.ndarray

    @classmethod
    def count(cls, segment: np.ndarray, error: np.ndarray, n_segments: int) -> "ErrorTable":
        """Count rows and errors in each segment."""
        rows = np.bincount(segment, minlength=n_segments)
        return cls(rows, np.bincount(segment[error], minlength=n_segments))

    @classmethod
    def of(cls, rows: Labelled, label: int, n_segments: int) -> "ErrorTable":
        """Errors of the served decisions on rows with this label."""
        own = rows.label == label
        return cls.count(rows.segment[own], rows.decision[own] != label, n_segments)

    @property
    def rate(self) -> Rate:
        """Error rate over every segment."""
        return Rate(int(self.errors.sum()), int(self.rows.sum()))

    def as_dict(self) -> dict[str, list[int]]:
        """Plain values for JSON."""
        return {"rows": self.rows.tolist(), "errors": self.errors.tolist()}

    @classmethod
    def from_dict(cls, saved: dict[str, list[int]]) -> "ErrorTable":
        """The table that `as_dict` described."""
        return cls(np.array(saved["rows"]), np.array(saved["errors"]))
