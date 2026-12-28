"""What the live strategy reads from the decision log, and the state it keeps there."""

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sqlalchemy import Connection, case, func, select, update

from driftguard.common.clock import DAY_MS, day_start
from driftguard.decisions.log import SqlDecisionLog
from driftguard.decisions.tables import (
    actions,
    decisions,
    drift_events,
    insert,
    labels,
    progress,
    review_answers,
    reviews,
    strategy_state,
)
from driftguard.recovery.parts import BANDS, HELD_PART

# ============= Records =============


@dataclass(frozen=True)
class Verdicts:
    """Answers of reviewers that the segment hold has not used yet."""

    event_ids: list[str]
    part: np.ndarray
    # 1 where the reviewer disagreed with the model
    wrong: np.ndarray


# ============= Log =============


class LiveLog(SqlDecisionLog):
    """
    Decision log with the queries and the memory of the live strategy.

    The strategy works in event time, one day at a time. Everything it must not forget is saved in
    one transaction per day, so a restart continues with the day after the last saved one.
    """

    # ----- clock -----

    def closed_day(self) -> int | None:
        """
        Start of the newest day before which the log is complete, as far as it can know.

        A day is over once every partition of the predictions and of the labels has passed it. A
        partition without events, or a source without labels for a while, holds this back by at
        most one day of event time.
        """
        query = (
            select(progress.c.stream, func.min(progress.c.position_ms))
            .where(progress.c.source == self.source)
            .group_by(progress.c.stream)
        )
        last = self.newest_event()
        if last is None:
            return None
        with self.engine.connect() as connection:
            slowest = [int(at_ms) for _, at_ms in connection.execute(query)]
        passed = min(slowest) if len(slowest) == 2 else 0
        return day_start(max(passed, last - DAY_MS))

    def newest_event(self) -> int | None:
        """Newest event time in the log, or None while it is empty."""
        query = select(func.max(progress.c.position_ms)).where(
            progress.c.source == self.source, progress.c.stream == "decisions"
        )
        with self.engine.connect() as connection:
            last = connection.execute(query).scalar_one()
        return None if last is None else int(last)

    def next_day(self, after_ms: int) -> int | None:
        """Start of the first day from `after_ms` on that has events."""
        query = select(func.min(decisions.c.event_time)).where(
            decisions.c.source == self.source, decisions.c.event_time >= int(after_ms)
        )
        with self.engine.connect() as connection:
            first = connection.execute(query).scalar_one()
        return None if first is None else day_start(first)

    def count_labels(self, after_ms: int, until_ms: int) -> int:
        """Decided events whose label arrived in (after_ms, until_ms]."""
        query = (
            select(func.count())
            .select_from(labels)
            .join(decisions, decisions.c.event_id == labels.c.event_id)
            .where(
                decisions.c.source == self.source,
                labels.c.label_time > int(after_ms),
                labels.c.label_time <= int(until_ms),
            )
        )
        with self.engine.connect() as connection:
            return int(connection.execute(query).scalar_one())

    # ----- segment hold -----

    def _band(self, edges: Sequence[float]):
        """Score band of a stored decision, the same as `part_of` computes."""
        return sum(
            case((decisions.c.score >= float(edge) * decisions.c.threshold, 1), else_=0)
            for edge in edges
        )

    def _parts(self, segments: Iterable[str], bands: Iterable[int]) -> np.ndarray:
        code = {name: i for i, name in enumerate(self.segments)}
        pairs = zip(segments, bands, strict=True)
        return np.array([code[s] * len(BANDS) + int(b) for s, b in pairs], dtype=np.int64)

    def part_counts(
        self, first_ms: int, end_ms: int, edges: Sequence[float], model: str, threshold: float
    ) -> np.ndarray:
        """
        Events per part with an event time in [first_ms, end_ms) that this model decided.

        What another model decided, or the same one at another threshold, is left out: its score
        bands mean something else.
        """
        band = self._band(edges).label("band")
        query = (
            select(decisions.c.segment, band, func.count())
            .where(
                decisions.c.source == self.source,
                decisions.c.event_time >= int(first_ms),
                decisions.c.event_time < int(end_ms),
                decisions.c.model_version == model,
                decisions.c.threshold == float(threshold),
                decisions.c.segment.in_(self.segments),
            )
            .group_by(decisions.c.segment, "band")
        )
        counts = np.zeros(len(self.segments) * len(BANDS), dtype=np.int64)
        with self.engine.connect() as connection:
            rows = connection.execute(query).all()
        if rows:
            segments, bands, numbers = zip(*rows, strict=True)
            counts[self._parts(segments, bands)] = numbers
        return counts

    def reviews_per_part(self, first_ms: int, edges: Sequence[float]) -> np.ndarray:
        """Events per part that a hold sent to review, with an event time from `first_ms` on."""
        band = self._band(edges).label("band")
        query = (
            select(decisions.c.segment, band, func.count())
            .join(reviews, reviews.c.event_id == decisions.c.event_id)
            .where(
                reviews.c.source == self.source,
                reviews.c.reason == HELD_PART,
                reviews.c.event_time >= int(first_ms),
                decisions.c.segment.in_(self.segments),
            )
            .group_by(decisions.c.segment, "band")
        )
        counts = np.zeros(len(self.segments) * len(BANDS), dtype=np.int64)
        with self.engine.connect() as connection:
            for segment, number, count in connection.execute(query):
                counts[self._parts([segment], [number])] = count
        return counts

    def new_verdicts(self, edges: Sequence[float]) -> Verdicts:
        """
        Answers about held parts that no step has used, in the order of their events.

        An event that is reviewed for a reason of its own is no sample of its part, so the answer
        about it says nothing about the part. An answer about a group counts for each of its events.
        """
        given = (review_answers.c.group_id == reviews.c.group_id) & (
            review_answers.c.number == reviews.c.answer
        )
        query = (
            select(
                reviews.c.event_id,
                decisions.c.segment,
                self._band(edges).label("band"),
                (review_answers.c.verdict != decisions.c.decision).label("wrong"),
            )
            .join(decisions, decisions.c.event_id == reviews.c.event_id)
            .join(review_answers, given)
            .where(
                reviews.c.source == self.source,
                reviews.c.reason == HELD_PART,
                review_answers.c.verdict.is_not(None),
                reviews.c.used_ms.is_(None),
                decisions.c.segment.in_(self.segments),
            )
            .order_by(reviews.c.event_time, reviews.c.event_id)
        )
        with self.engine.connect() as connection:
            rows = connection.execute(query).all()
        return Verdicts(
            [row.event_id for row in rows],
            self._parts([row.segment for row in rows], [row.band for row in rows]),
            np.array([int(row.wrong) for row in rows], dtype=np.int64),
        )

    # ----- drift signals -----

    def add_drift_event(self, event: dict[str, Any]) -> None:
        """Store a record of `drift.events`; one that arrives again changes nothing."""
        row = {
            "source": self.source,
            "window_id": event["window_id"],
            "detected_at": int(event["detected_at"]),
            "severity": event["severity"],
            "signals": json.dumps(event["signals"]),
        }
        with self.engine.begin() as connection:
            statement = insert(connection, drift_events).on_conflict_do_nothing()
            connection.execute(statement, [row])

    def drift_events(self, limit: int = 5) -> list[dict[str, Any]]:
        """The newest windows in which the drift signals passed their limits, newest first."""
        query = (
            select(drift_events)
            .where(drift_events.c.source == self.source)
            .order_by(drift_events.c.detected_at.desc())
            .limit(limit)
        )
        with self.engine.connect() as connection:
            rows = [dict(row) for row in connection.execute(query).mappings()]
        return [{**row, "signals": json.loads(row["signals"])} for row in rows]

    # ----- memory of the strategy -----

    def load_state(self) -> dict[str, Any] | None:
        """The state after the last finished step, or None before the first one."""
        query = select(strategy_state.c.state).where(strategy_state.c.source == self.source)
        with self.engine.connect() as connection:
            saved = connection.execute(query).scalar_one_or_none()
        return None if saved is None else json.loads(saved)

    def save_step(
        self,
        now_ms: int,
        state: dict[str, Any],
        taken: Sequence[dict[str, Any]] = (),
        used: Sequence[str] = (),
        also: Callable[[Connection], None] = lambda connection: None,
    ) -> None:
        """
        Finish a step: its state, its actions, and the verdicts it used, all of it or nothing.

        Parameters
        ----------
        now_ms : int
            Day of the step.
        state : dict
            Everything a restarted strategy needs to go on.
        taken : sequence of dict
            Actions in their order, each with `at_ms`, `kind`, `reason`, and `evidence`.
        used : sequence of str
            Event ids whose verdicts the step has counted.
        also : callable
            Writes what else belongs to the step.
        """
        with self.engine.begin() as connection:
            also(connection)
            statement = insert(connection, strategy_state)
            row = {"source": self.source, "now_ms": int(now_ms), "state": json.dumps(state)}
            new = {name: statement.excluded[name] for name in ("now_ms", "state")}
            connection.execute(
                statement.on_conflict_do_update(index_elements=["source"], set_=new), [row]
            )
            if taken:
                number = select(func.count()).select_from(actions)
                own = (actions.c.source == self.source) & (actions.c.at_ms == int(now_ms))
                first = connection.execute(number.where(own)).scalar_one()
                connection.execute(
                    actions.insert(),
                    [
                        {
                            "source": self.source,
                            "at_ms": int(now_ms),
                            "number": first + i,
                            "kind": action["kind"],
                            "reason": action["reason"],
                            "evidence": json.dumps(action["evidence"]),
                        }
                        for i, action in enumerate(taken)
                    ],
                )
            for start in range(0, len(used), 500):
                part = list(used[start : start + 500])
                connection.execute(
                    update(reviews)
                    .where(reviews.c.event_id.in_(part), reviews.c.used_ms.is_(None))
                    .values(used_ms=int(now_ms))
                )

    def taken(self, since_ms: int = 0) -> list[dict[str, Any]]:
        """Actions from a day on, oldest first."""
        query = (
            select(actions)
            .where(actions.c.source == self.source, actions.c.at_ms >= int(since_ms))
            .order_by(actions.c.at_ms, actions.c.number)
        )
        with self.engine.connect() as connection:
            rows = [dict(row) for row in connection.execute(query).mappings()]
        return [{**row, "evidence": json.loads(row["evidence"])} for row in rows]
