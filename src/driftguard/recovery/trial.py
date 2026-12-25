"""A trial: two models compared on labelled events that both of them have scored."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from driftguard.common.clock import DAY_MS
from driftguard.decisions.log import Labelled
from driftguard.recovery.model import Model, newest_per_class
from driftguard.recovery.quality import ATTACK, NORMAL
from driftguard.training.gate import Served, TrialGate, trial_gate

# ============= Trial =============


def enough_rows(parts: list[Labelled], minimum: int) -> bool:
    """True when the parts together hold `minimum` rows of each class."""
    return all(sum(int((p.label == c).sum()) for p in parts) >= minimum for c in (NORMAL, ATTACK))


@dataclass(frozen=True)
class Outcome:
    """End of a trial; `gate` is None when there were too few events to compare."""

    o_won: bool
    reason: str
    gate: TrialGate | None

    @property
    def evidence(self) -> dict[str, Any] | None:
        """The comparison as a plain dict."""
        return self.gate.as_dict() if self.gate else None


class Trial:
    """
    Compares a candidate with the serving model on events from its start on.

    Only those events count, so a retrained candidate is never judged on its own training data. The
    models are compared on their ranking and, with `check_decisions`, on what they decide at the
    thresholds that they serve with. The comparison looks at the events at most twice: at
    `min_rows_per_class`, so that a clear difference is acted on early, and at `max_rows_per_class`
    or the deadline. `confidence` applies to each look; 97.5% keeps the chance of a false difference
    over both looks at 5% per measure.

    Parameters
    ----------
    candidate : Model
        Model that may replace the serving one: a retrained model, or the one it replaced.
    since_ms : int
        First event time that counts.
    max_days : int
        Days until the trial ends with what it has.
    config : dict
        `gate` block of the policy.
    budget : float
        False-alarm budget at which recall is compared.
    """

    def __init__(
        self, candidate: Model, since_ms: int, max_days: int, config: dict[str, Any], budget: float
    ):
        self.candidate = candidate
        self.since_ms = since_ms
        self.deadline_ms = since_ms + max_days * DAY_MS
        self.config = config
        self.budget = budget
        self._parts: list[Labelled] = []
        self._scores: list[np.ndarray] = []
        self._looks = 0

    def step(
        self, rows: Labelled, now_ms: int, score: Callable[[Model, Labelled], np.ndarray]
    ) -> Outcome | None:
        """
        Add newly labelled events of the serving model and compare if a look is due.

        Parameters
        ----------
        rows : Labelled
            Events whose label arrived since the last step.
        now_ms : int
            Current time.
        score : callable
            `score(model, rows)`, the candidate's scores for these events; NaN where it has none,
            and such an event does not count.

        Returns
        -------
        outcome : Outcome or None
            None while the trial goes on.
        """
        new = rows.take(rows.event_time >= self.since_ms)
        if len(new):
            scores = score(self.candidate, new)
            answered = ~np.isnan(scores)
            self._parts.append(new.take(answered))
            self._scores.append(scores[answered])
        o_last = now_ms >= self.deadline_ms
        if not enough_rows(self._parts, int(self.config["min_rows_per_class"])):
            return Outcome(False, "too few labelled events to compare", None) if o_last else None
        limit = int(self.config["max_rows_per_class"])
        o_last = o_last or enough_rows(self._parts, limit)
        if self._looks and not o_last:
            return None
        self._looks += 1
        gate = self._compare(limit)
        if gate.verdict == "unclear" and not o_last:
            return None
        return Outcome(gate.verdict == "better", gate.reason, gate)

    def _compare(self, limit: int) -> TrialGate:
        """Both models on the newest `limit` events of each class."""
        events, scores = Labelled.concat(self._parts), np.concatenate(self._scores)
        # the rows are sampled per class; their weights give the mix that both models really met
        attack_share = float(events.weight[events.label == ATTACK].sum() / events.weight.sum())
        newest = newest_per_class(events.label, events.event_time, limit)
        events, scores = events.take(newest), scores[newest]
        served = None
        if self.config["check_decisions"]:
            alarm = scores >= self.candidate.threshold
            served = Served(events.decision == ATTACK, alarm, attack_share)
        return trial_gate(
            events.label,
            events.score,
            scores,
            self.budget,
            int(self.config["resamples"]),
            confidence=float(self.config["confidence"]),
            served=served,
        )

    # ----- memory -----

    def state(self) -> dict[str, Any]:
        """Everything that the next step depends on, as plain values for JSON."""
        return {
            "candidate": self.candidate.as_dict(),
            "since_ms": self.since_ms,
            "deadline_ms": self.deadline_ms,
            "looks": self._looks,
            "parts": [part.as_dict() for part in self._parts],
            "scores": [scores.tolist() for scores in self._scores],
        }

    @classmethod
    def resume(
        cls, state: dict[str, Any], candidate: Model, config: dict[str, Any], budget: float
    ) -> "Trial":
        """Continue from `state()` with the candidate that it names."""
        trial = cls(candidate, state["since_ms"], 0, config, budget)
        trial.deadline_ms, trial._looks = state["deadline_ms"], state["looks"]
        trial._parts = [Labelled.from_dict(part) for part in state["parts"]]
        trial._scores = [np.array(scores, dtype=np.float64) for scores in state["scores"]]
        return trial
