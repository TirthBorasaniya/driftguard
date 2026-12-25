"""Recovery controller: reads labelled decisions and takes one justified action at a time."""

from dataclasses import dataclass, replace
from typing import Any, Protocol

import numpy as np

from driftguard.common.logging import get_logger
from driftguard.decisions.log import Labelled
from driftguard.recovery.explain import describe, explain_change
from driftguard.recovery.model import DAY_MS, Model
from driftguard.recovery.quality import ATTACK, NORMAL, ErrorTable, Rate, budget_threshold
from driftguard.recovery.trial import Trial, enough_rows

# ============= Constants =============

logger = get_logger("recovery")
WAIT, BURST, RECALIBRATE, RETRAIN = "wait", "burst", "recalibrate", "retrain"
PROMOTE, REFUSE, ROLL_BACK, ESCALATE = "promote", "refuse", "roll_back", "escalate"
FALSE_ALARMS, MISSES = "false alarms", "misses"


# ============= Interfaces =============


@dataclass(frozen=True)
class Action:
    """One decision of the controller with the numbers behind it."""

    at_ms: int
    kind: str
    reason: str
    evidence: dict[str, Any]


class Host(Protocol):
    """What the controller needs from the service or the replay around it."""

    segments: list[str]

    def read(self, after_ms: int, until_ms: int) -> Labelled:
        """Decisions whose label arrived in (after_ms, until_ms]."""
        ...

    def train(self, now_ms: int) -> Model | None:
        """Train on labels that had arrived by `now_ms`; None when a class is missing."""
        ...

    def score(self, model: Model, rows: Labelled) -> np.ndarray:
        """Scores of a model that is not serving, for these events."""
        ...

    def deploy(self, model: Model, now_ms: int) -> None:
        """Serve this model and threshold from `now_ms` on."""
        ...


# ============= Controller =============


class RecoveryController:
    """
    Judges the serving model on labelled windows and recovers when it stays outside its limits.

    The order of preference is to wait, reset the threshold, and retrain. A short excursion ends
    as a burst. A threshold reset needs recent labels that show recall holds at the new
    threshold; a good ROC-AUC is not enough. A retrained model serves only after a trial, and
    the model it replaced can come back. Every wait has a maximum, after which a person is asked;
    the serving model stays in place and the controller tries again after a pause.

    Parameters
    ----------
    config : dict
        `configs/recovery_policy.yaml` content.
    host : Host
        Labels, training, scoring, and deployment.
    model : Model
        Model that serves from `now_ms` on.
    now_ms : int
        Start time.
    """

    def __init__(self, config: dict[str, Any], host: Host, model: Model, now_ms: int):
        self.config = config
        self.host = host
        self.budget = float(config["false_alarm_budget"])
        self.max_wait_ms = int(config["wait"]["max_days"]) * DAY_MS
        self.actions: list[Action] = []
        self.paused_until = now_ms
        self._read_until = now_ms
        self._serve(model, now_ms, None)

    # ----- helpers -----

    def _serve(self, model: Model, now_ms: int, replaced: Model | None) -> None:
        """Deploy a model and start judging it from scratch."""
        self.model = model
        self.since_ms = now_ms
        self.trial: Trial | None = None
        days = int(self.config["probation_days"])
        self.probation = self._start_trial(replaced, now_ms, days) if replaced else None
        self._window: list[Labelled] = []
        self._judged_at = now_ms
        self._outside: list[Labelled] = []
        self._outside_since = now_ms
        self.refusals = 0
        self._starved = False
        self.host.deploy(model, now_ms)

    def _start_trial(self, candidate: Model, now_ms: int, max_days: int) -> Trial:
        return Trial(candidate, now_ms, max_days, self.config["gate"], self.budget)

    def _log(self, now_ms: int, kind: str, reason: str, **evidence: Any) -> None:
        action = Action(now_ms, kind, reason, {"model": self.model.version, **evidence})
        self.actions.append(action)
        logger.info("recovery_action", kind=kind, reason=reason, model=self.model.version)

    def _escalate(self, now_ms: int, reason: str, **evidence: Any) -> None:
        """Ask a person and pause automatic retraining."""
        self.paused_until = now_ms + self.max_wait_ms
        self._log(now_ms, ESCALATE, reason, **evidence)

    # ----- step -----

    def step(self, now_ms: int) -> list[Action]:
        """Use the labels that arrived since the last step; returns the actions taken."""
        first = len(self.actions)
        rows = self.host.read(self._read_until, now_ms)
        self._read_until = now_ms
        if self.trial is not None:
            self._judge_trial(rows, now_ms)
        elif self.probation is not None:
            self._judge_probation(rows, now_ms)
        self._judge_window(rows, now_ms)
        return self.actions[first:]

    def _judge_trial(self, rows: Labelled, now_ms: int) -> None:
        """Promote or refuse the retrained model."""
        outcome = self.trial.step(rows, now_ms, self.host.score)
        if outcome is None:
            return
        candidate, self.trial = self.trial.candidate, None
        evidence = {"candidate": candidate.version, "gate": outcome.evidence}
        if outcome.o_won:
            self._log(now_ms, PROMOTE, outcome.reason, **evidence)
            self._serve(candidate, now_ms, self.model)
            return
        self._log(now_ms, REFUSE, outcome.reason, **evidence)
        self.refusals += 1
        if self._outside and self.refusals >= int(self.config["refusals_before_escalation"]):
            self._escalate(now_ms, f"{self.refusals} retrained models did not end this excursion")
            self.refusals = 0

    def _judge_probation(self, rows: Labelled, now_ms: int) -> None:
        """Bring the replaced model back if it is the better one after all."""
        outcome = self.probation.step(rows, now_ms, self.host.score)
        if outcome is None:
            return
        back, self.probation = self.probation.candidate, None
        if outcome.o_won:
            reason = f"the replaced model is {outcome.reason}"
            self._log(now_ms, ROLL_BACK, reason, restored=back.version, gate=outcome.evidence)
            self._serve(back, now_ms, None)

    def _judge_window(self, rows: Labelled, now_ms: int) -> None:
        """Judge the serving model once a window is full, and act on a confirmed excursion."""
        self._window.append(rows.take(rows.event_time >= self.since_ms))
        if not enough_rows(self._window, int(self.config["window"]["min_rows_per_class"])):
            if now_ms - self._judged_at >= self.max_wait_ms and not self._starved:
                self._starved = True
                self._escalate(now_ms, "too few labelled events to judge the model")
            return
        window, self._window = Labelled.concat(self._window), []
        self._judged_at, self._starved = now_ms, False
        normal, attack = self._tables(window)
        # an excursion starts when a whole interval is past its limit and ends when the rate itself
        # is back inside, so a rate near the limit does not start and end one every day
        if not self._past_limits(normal, attack, o_sure=not self._outside):
            if self._outside:
                days = (now_ms - self._outside_since) // DAY_MS
                reason = f"back within limits after {days} days"
                self._log(now_ms, BURST, reason, **self._rates(normal, attack))
            self._outside, self.refusals = [], 0
            return
        if not self._outside:
            self._outside_since = now_ms
            reason = "outside the limits, not yet confirmed"
            self._log(now_ms, WAIT, reason, **self._rates(normal, attack))
        self._outside = [w for w in self._outside if now_ms - w.label_time[-1] <= self.max_wait_ms]
        self._outside.append(window)
        if self.trial is None and now_ms >= self.paused_until:
            self._judge_excursion(now_ms)

    def _judge_excursion(self, now_ms: int) -> None:
        """Act once the excursion has lasted long enough and its events together confirm it."""
        lasted = now_ms - self._outside_since
        if lasted < int(self.config["wait"]["confirm_days"]) * DAY_MS:
            return
        recent = Labelled.concat(self._outside)
        normal, attack = self._tables(recent)
        past = self._past_limits(normal, attack, o_sure=True)
        if past:
            self._recover(now_ms, recent, normal, attack, past)
        elif lasted >= self.max_wait_ms:
            reason = "near the limits for too long without enough evidence to act"
            self._escalate(now_ms, reason, **self._rates(normal, attack))

    def _past_limits(self, normal: ErrorTable, attack: ErrorTable, o_sure: bool) -> list[str]:
        """The error rates past their limit; `o_sure` asks for the lower 95% bound to be."""
        limits = self.config["limits"]
        most = {
            FALSE_ALARMS: float(limits["false_alarm_rate"]),
            MISSES: 1 - self.model.recall + float(limits["recall_drop"]),
        }
        rates = {FALSE_ALARMS: normal.rate, MISSES: attack.rate}
        return [name for name, r in rates.items() if (r.low if o_sure else r.value) > most[name]]

    def _rates(self, normal: ErrorTable, attack: ErrorTable) -> dict[str, Any]:
        return {
            FALSE_ALARMS: normal.rate.as_dict(),
            MISSES: attack.rate.as_dict(),
            "reference_recall": self.model.recall,
        }

    def _tables(self, rows: Labelled) -> tuple[ErrorTable, ErrorTable]:
        n = len(self.host.segments)
        return ErrorTable.of(rows, NORMAL, n), ErrorTable.of(rows, ATTACK, n)

    # ----- recovery -----

    def _recover(
        self,
        now_ms: int,
        recent: Labelled,
        normal: ErrorTable,
        attack: ErrorTable,
        past: list[str],
    ) -> None:
        """Reset the threshold if recent labels show that recall holds; otherwise retrain."""
        explained = {
            FALSE_ALARMS: explain_change(self.model.normal, normal, self.host.segments),
            MISSES: explain_change(self.model.attack, attack, self.host.segments),
        }
        cause = "; ".join(describe(explained[name], name) for name in past)
        is_attack = recent.label == ATTACK
        threshold = budget_threshold(recent.score[~is_attack], self.budget)
        caught = Rate(int((recent.score[is_attack] >= threshold).sum()), int(is_attack.sum()))
        evidence = {
            **self._rates(normal, attack),
            "recall_after_reset": caught.as_dict(),
            "explanation": explained,
        }
        if caught.low >= self.model.recall - float(self.config["limits"]["recall_drop"]):
            self._log(now_ms, RECALIBRATE, cause, threshold=threshold, **evidence)
            decision = (recent.score >= threshold).astype(np.int8)
            normal, attack = self._tables(replace(recent, decision=decision))
            model = replace(self.model, threshold=threshold, normal=normal, attack=attack)
            self._serve(model, now_ms, None)
            return
        candidate = self.host.train(now_ms)
        if candidate is None:
            self._escalate(now_ms, "no labelled events of one class to train on", **evidence)
            return
        self.trial = self._start_trial(candidate, now_ms, int(self.config["wait"]["max_days"]))
        self._log(now_ms, RETRAIN, cause, candidate=candidate.version, **evidence)
