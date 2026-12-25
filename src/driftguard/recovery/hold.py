"""Segment hold: name the part of the traffic that changed, and review it until it is cleared."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from driftguard.recovery.model import DAY_MS
from driftguard.recovery.quality import Rate

# ============= Constants =============

BANDS = ("passed clearly", "passed narrowly", "alarm")
SURGE, COLLAPSE = "surge", "collapse"
HOLD, CONFIRM, RELEASE = "hold", "confirm", "release"
# what a hold can be based on, besides a surge
LABELS = "labels"


# ============= Parts =============


def part_of(
    segment: np.ndarray, score: np.ndarray, threshold: np.ndarray | float, edges: Sequence[float]
) -> np.ndarray:
    """Part of every event: its segment times the number of bands, plus its score band."""
    band = sum((score >= edge * threshold).astype(np.int64) for edge in edges)
    return segment.astype(np.int64) * len(BANDS) + band


def _within_cap(wanted: np.ndarray, cap: float) -> np.ndarray:
    """The wanted events that can be taken one by one with at most `cap` of the events so far."""
    position = np.flatnonzero(wanted)
    rank = np.arange(1, len(position) + 1)
    quota = np.floor(cap * (position + 1) + 1e-9)
    # number taken up to each wanted event: it grows by one unless the quota is used up
    taken = np.minimum(rank, rank + np.minimum.accumulate(quota - rank))
    out = np.zeros(len(wanted), dtype=bool)
    out[position[np.diff(taken, prepend=0) > 0]] = True
    return out


def part_name(part: int, segments: list[str]) -> str:
    """Readable name of a part, for example `udp/dns, passed clearly`."""
    return f"{segments[part // len(BANDS)]}, {BANDS[part % len(BANDS)]}"


# ============= Explanation without labels =============


@dataclass
class Seen:
    """Highest and lowest day of every part, as a number of events and as a share of the day."""

    high: np.ndarray
    high_share: np.ndarray
    low: np.ndarray
    low_share: np.ndarray

    @classmethod
    def of(cls, days: np.ndarray) -> "Seen":
        """From the events per day and part, shape (days, parts); at least one day."""
        total = np.maximum(days.sum(axis=1, keepdims=True), 1)
        by_segment = _by_segment(days)
        return cls(
            high=days.max(axis=0).astype(np.float64),
            high_share=(days / total).max(axis=0),
            low=by_segment.min(axis=0).astype(np.float64),
            low_share=(by_segment / total).min(axis=0),
        )

    def accept_high(self, day: np.ndarray, part: int) -> None:
        """Count a day as normal for a part that grew."""
        self.high[part] = max(self.high[part], day[part])
        self.high_share[part] = max(self.high_share[part], day[part] / max(day.sum(), 1))

    def accept_low(self, day: np.ndarray, segment: int) -> None:
        """Count a day as normal for a segment that fell silent, so that it is named once."""
        events = _by_segment(day)[segment]
        self.low[segment] = min(self.low[segment], events)
        self.low_share[segment] = min(self.low_share[segment], events / max(day.sum(), 1))


@dataclass(frozen=True)
class Shift:
    """
    What changed in the traffic of one day, without labels.

    `cause` names the segment that accounts for `blame` of all changes, and `kind` says whether it
    surged or collapsed. `part` is the surging part to review: only a surge can be held, so a
    collapse elsewhere does not compete with it, and `part_blame` counts surges only.
    """

    cause: int
    kind: str
    blame: float
    part: int | None
    part_blame: float


def _by_segment(parts: np.ndarray) -> np.ndarray:
    """Sum over the score bands, on the last axis."""
    return parts.reshape(*parts.shape[:-1], -1, len(BANDS)).sum(axis=-1)


def explain_shift(day: np.ndarray, seen: Seen, factor: float, min_share: float) -> Shift | None:
    """
    Name the segment behind a change in the mix of segments and scores.

    A part surges when both its share of the day and its number of events are at least `factor`
    times the highest day seen, so neither a busier day nor the disappearance of another segment
    counts as one. A segment collapses when both fall below the lowest day seen by the same factor.

    Parameters
    ----------
    day : np.ndarray
        Events per part on the day, shape (parts,).
    seen : Seen
        What was normal before.
    factor : float
        Ratio that counts as a change.
    min_share : float
        Smallest share of the day, now or before, that is worth naming.

    Returns
    -------
    shift : Shift or None
        None when no segment surged or collapsed.
    """
    total = max(day.sum(), 1)
    share = day / total
    surged = (
        (share >= min_share)
        & (share >= factor * seen.high_share)
        & (day >= factor * np.maximum(seen.high, 1))
    )
    excess = np.where(surged, share - seen.high_share, 0.0)
    segment, segment_share = _by_segment(day), _by_segment(share)
    collapsed = (
        (seen.low_share >= min_share)
        & (segment_share * factor <= seen.low_share)
        & (segment * factor <= seen.low)
    )
    change = _by_segment(excess) + np.where(collapsed, seen.low_share - segment_share, 0.0)
    if not change.any():
        return None
    cause = int(change.argmax())
    surge = _by_segment(excess)
    part = int(excess.argmax()) if surge.any() else None
    return Shift(
        cause=cause,
        kind=SURGE if surge[cause] > 0 else COLLAPSE,
        blame=float(change[cause] / change.sum()),
        part=part,
        part_blame=float(surge[part // len(BANDS)] / surge.sum()) if part is not None else 0.0,
    )


# ============= Hold =============


@dataclass
class Hold:
    """
    One held part.

    `o_sure` is False during the probe. `sent` counts the events that went to review, and `wrong`
    has one entry per answer so far: 1 where the reviewer disagreed with the model.
    """

    part: int
    since_ms: int
    o_sure: bool
    wrong: list[int] = field(default_factory=list)
    sent: int = 0


@dataclass(frozen=True)
class HoldEvent:
    """A change of the held parts, with the numbers behind it."""

    at_ms: int
    kind: str
    part: int
    reason: str
    evidence: dict[str, Any]


class SegmentHold:
    """
    Sends one suspicious part of the traffic to review until evidence clears it.

    Two kinds of evidence start a hold. Without labels: a part surges far beyond anything seen
    before the model served, and its segment accounts for most of the surge. That is only a
    suspicion, so a few events are reviewed first. With labels: one part holds most of the wrong
    decisions and is wrong too often. When neither is clear, nothing happens.

    A hold ends when the verdicts show that the model is reliable there, or when another model or
    threshold starts to serve. It never changes the model, its threshold, or when to retrain.

    Parameters
    ----------
    config : dict
        `configs/segment_hold.yaml` content.
    n_segments : int
        Number of segments of the source.
    """

    def __init__(self, config: dict[str, Any], n_segments: int):
        self.config = config
        self.n_parts = n_segments * len(BANDS)
        self.holds: dict[int, Hold] = {}
        self.events: list[HoldEvent] = []
        self._labels: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    # ----- inputs -----

    def reset(self, now_ms: int, days: np.ndarray) -> None:
        """
        Another model or threshold serves from now on: end every hold and learn its normal traffic.

        Parameters
        ----------
        now_ms : int
            Start of the first day it serves.
        days : np.ndarray
            Events per day and part in the reference days, as this model scores them.
        """
        for part in list(self.holds):
            self._end(now_ms, part, "another model or threshold serves")
        self.seen = Seen.of(days)
        self._labels = []
        self._cleared_ms = np.full(self.n_parts, now_ms)

    def step(
        self,
        now_ms: int,
        day: np.ndarray,
        verdicts: tuple[np.ndarray, np.ndarray],
        labelled: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> Shift | None:
        """
        Update the holds at the start of a day with what is known by then.

        Parameters
        ----------
        now_ms : int
            Start of the day.
        day : np.ndarray
            Events per part on the day before, shape (parts,).
        verdicts : tuple of np.ndarray
            Answers that came in since the last step: the part of the event, and 1 where the
            reviewer disagreed with the model.
        labelled : tuple of np.ndarray
            Decisions whose label arrived on the day before: event time, part, 1 where the model
            was wrong, and how many labelled decisions each row stands for (labels are sampled
            per class).

        Returns
        -------
        shift : Shift or None
            The explanation without labels.
        """
        for part, wrong in zip(*verdicts, strict=True):
            if part in self.holds:
                self.holds[part].wrong.append(int(wrong))
        self._judge(now_ms, day)
        surge = self.config["surge"]
        shift = explain_shift(day, self.seen, float(surge["factor"]), float(surge["min_share"]))
        if shift is not None:
            if shift.kind == COLLAPSE:
                self.seen.accept_low(day, shift.cause)
            self._suspect(now_ms, day, shift)
        self._labels.append((now_ms, *labelled))
        self._convict(now_ms)
        return shift

    def route(self, part: np.ndarray) -> np.ndarray:
        """
        Which of a day's events go to review, in stream order, shape (n,).

        An event of a held part is reviewed if at most `cap` of the events so far have been. A probe
        stops once its number of reviews is complete; the next day's verdicts decide how it goes on.
        """
        wanted = np.isin(part, list(self.holds))
        while True:
            review = _within_cap(wanted, float(self.config["cap"]))
            complete = True
            for number, hold in self.holds.items():
                own = np.flatnonzero(review & (part == number))
                left = max(0, int(self.config["probe"]) - hold.sent)
                if not hold.o_sure and len(own) > left:
                    # the events after the probe are not wanted, which leaves room for other parts
                    wanted[own[left] :] &= part[own[left] :] != number
                    complete = False
            if complete:
                for number, hold in self.holds.items():
                    hold.sent += int((review & (part == number)).sum())
                return review

    # ----- decisions -----

    def _start(self, now_ms: int, part: int, o_sure: bool, reason: str, **evidence: float) -> None:
        self.holds[part] = Hold(part, now_ms, o_sure)
        self.events.append(HoldEvent(now_ms, HOLD, part, reason, evidence))

    def _end(self, now_ms: int, part: int, reason: str) -> None:
        hold = self.holds.pop(part)
        evidence = {"reviews": len(hold.wrong), "wrong": int(sum(hold.wrong))}
        self.events.append(HoldEvent(now_ms, RELEASE, part, reason, evidence))

    def _judge(self, now_ms: int, day: np.ndarray) -> None:
        """Confirm or release each hold once there are enough verdicts."""
        rule = self.config["verdicts"]
        for part, hold in list(self.holds.items()):
            # what a held part reaches counts as seen, so that a cleared surge is not held again
            self.seen.accept_high(day, part)
            newest = hold.wrong[-int(rule["newest"]) :]
            if len(newest) < int(rule["min"]):
                continue
            rate = sum(newest) / len(newest)
            if rate <= float(self.config["evidence"]["error_rate"]):
                self._cleared_ms[part] = now_ms
                self._end(now_ms, part, "the verdicts show that the model is reliable here")
            elif not hold.o_sure:
                hold.o_sure = True
                evidence = {"reviews": len(newest), "wrong": int(sum(newest))}
                reason = "the verdicts show that the model is wrong here"
                self.events.append(HoldEvent(now_ms, CONFIRM, part, reason, evidence))

    def _suspect(self, now_ms: int, day: np.ndarray, shift: Shift) -> None:
        """Start a probe when one segment clearly accounts for the surge."""
        if shift.part is None or shift.part in self.holds:
            return
        if shift.part_blame >= float(self.config["evidence"]["blame"]):
            before = float(self.seen.high_share[shift.part])
            now = float(day[shift.part] / max(day.sum(), 1))
            evidence = {"share": now, "highest_share_before": before, "blame": shift.part_blame}
            self._start(now_ms, shift.part, False, SURGE, **evidence)

    def _convict(self, now_ms: int) -> None:
        """Start a hold when recent labels show that one part holds most of the wrong decisions."""
        rule = self.config["labels"]
        oldest = now_ms - int(rule["days"]) * DAY_MS
        self._labels = [batch for batch in self._labels if batch[0] > oldest]
        event_time, part, wrong, weight = (
            np.concatenate([batch[i] for batch in self._labels]) for i in (1, 2, 3, 4)
        )
        # evidence from before a release, or from another model, says nothing about now
        fresh = event_time >= self._cleared_ms[part]
        part, wrong, weight = part[fresh], wrong[fresh], weight[fresh]
        errors = np.bincount(part, weights=weight * wrong, minlength=self.n_parts)
        worst = int(errors.argmax())
        if worst in self.holds or not errors.any():
            return
        weight = weight[part == worst]
        # rows of unequal weight carry less evidence than their number suggests
        rows = int(weight.sum() ** 2 / (weight**2).sum())
        rate = Rate(round(rows * errors[worst] / weight.sum()), rows)
        blame = float(errors[worst] / errors.sum())
        if (
            rows >= int(rule["min_rows"])
            and rate.low > float(self.config["evidence"]["error_rate"])
            and blame >= float(self.config["evidence"]["blame"])
        ):
            self._start(now_ms, worst, True, LABELS, **rate.as_dict(), blame=blame)
