"""The decision log interface and its two stores: SQL for services, arrays for replays."""

from dataclasses import dataclass, fields
from typing import Protocol

import numpy as np
from sqlalchemy import Engine, select
from sqlalchemy.dialects import postgresql, sqlite

from driftguard.decisions.tables import decisions, labels

# ============= Records =============


@dataclass(frozen=True)
class Decisions:
    """A scored batch as parallel arrays, all from one model and threshold."""

    keys: np.ndarray
    event_time: np.ndarray
    score: np.ndarray
    decision: np.ndarray
    segment: np.ndarray
    model: str
    threshold: float


@dataclass(frozen=True)
class Labelled:
    """Decisions whose label has arrived, as parallel arrays in label-arrival order."""

    keys: np.ndarray
    event_time: np.ndarray
    label_time: np.ndarray
    label: np.ndarray
    score: np.ndarray
    decision: np.ndarray
    segment: np.ndarray

    def __len__(self) -> int:
        return len(self.keys)

    def take(self, index: np.ndarray) -> "Labelled":
        """Rows at `index` (positions or a boolean mask)."""
        return Labelled(*(getattr(self, f.name)[index] for f in fields(self)))

    @classmethod
    def concat(cls, parts: list["Labelled"]) -> "Labelled":
        """Join several reads."""
        columns = (np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(cls))
        return cls(*columns)


class DecisionLog(Protocol):
    """
    What the monitor, the policy, and the gate read.

    An event has at most one decision and one label. Writing either again keeps the first one and
    returns only the number of new rows, so a redelivered batch changes nothing.
    """

    def record(self, batch: Decisions) -> int:
        """Store decisions; returns how many events were new."""
        ...

    def add_labels(self, keys: np.ndarray, label: np.ndarray, label_time: np.ndarray) -> int:
        """Store labels with the time each one arrived; returns how many were new."""
        ...

    def labelled(self, after_ms: int, until_ms: int) -> Labelled:
        """Decisions whose label arrived in (after_ms, until_ms]."""
        ...


# ============= SQL store =============


class SqlDecisionLog:
    """
    Decision log in SQLite or Postgres.

    A decision that is stored after its label was read is not returned by a later range, so a
    reader that must not miss it has to read an overlapping range.

    Parameters
    ----------
    engine : Engine
        Database that `migrate` has prepared.
    source : str
        Source whose events this log holds.
    segments : list of str
        Segment names; stored as text so that evidence stays readable.
    """

    def __init__(self, engine: Engine, source: str, segments: list[str]):
        self.engine = engine
        self.source = source
        self.segments = segments
        self.repeats = 0

    def _insert(self, table, rows: list[dict]) -> int:
        """Insert rows whose `event_id` is new; returns how many there were."""
        if not rows:
            return 0
        dialects = {"sqlite": sqlite.insert, "postgresql": postgresql.insert}
        statement = dialects[self.engine.dialect.name](table).on_conflict_do_nothing(
            index_elements=["event_id"]
        )
        with self.engine.begin() as connection:
            added = connection.execute(statement.returning(table.c.event_id), rows).all()
        self.repeats += len(rows) - len(added)
        return len(added)

    def record(self, batch: Decisions) -> int:
        """Store decisions; returns how many events were new."""
        columns = zip(
            batch.keys, batch.event_time, batch.score, batch.decision, batch.segment, strict=True
        )
        return self._insert(
            decisions,
            [
                {
                    "event_id": str(key),
                    "source": self.source,
                    "event_time": int(event_time),
                    "model_version": batch.model,
                    "score": float(score),
                    "threshold": batch.threshold,
                    "decision": int(decision),
                    "segment": self.segments[segment],
                }
                for key, event_time, score, decision, segment in columns
            ],
        )

    def add_labels(self, keys: np.ndarray, label: np.ndarray, label_time: np.ndarray) -> int:
        """Store labels with the time each one arrived; returns how many were new."""
        return self._insert(
            labels,
            [
                {"event_id": str(key), "label": int(value), "label_time": int(at)}
                for key, value, at in zip(keys, label, label_time, strict=True)
            ],
        )

    def labelled(self, after_ms: int, until_ms: int) -> Labelled:
        """Decisions whose label arrived in (after_ms, until_ms]."""
        query = (
            select(
                decisions.c.event_id,
                decisions.c.event_time,
                labels.c.label_time,
                labels.c.label,
                decisions.c.score,
                decisions.c.decision,
                decisions.c.segment,
            )
            .join(labels, labels.c.event_id == decisions.c.event_id)
            .where(
                decisions.c.source == self.source,
                labels.c.label_time > int(after_ms),
                labels.c.label_time <= int(until_ms),
            )
            .order_by(labels.c.label_time, labels.c.event_id)
        )
        with self.engine.connect() as connection:
            rows = connection.execute(query).all()
        columns = list(zip(*rows, strict=True)) if rows else [()] * 7
        code = {name: i for i, name in enumerate(self.segments)}
        return Labelled(
            np.array(columns[0], dtype=object),
            np.array(columns[1], dtype=np.int64),
            np.array(columns[2], dtype=np.int64),
            np.array(columns[3], dtype=np.int8),
            np.array(columns[4], dtype=np.float64),
            np.array(columns[5], dtype=np.int8),
            np.array([code[name] for name in columns[6]], dtype=np.int16),
        )


# ============= Array store =============


class ReplayLog:
    """
    Decision log of one replay, kept in arrays; an event's key is its position in the stream.

    Parameters
    ----------
    event_time : np.ndarray
        Event time of every stream position in ms, ascending, shape (n,).
    """

    def __init__(self, event_time: np.ndarray):
        n = len(event_time)
        self.event_time = event_time
        self.models: list[str] = []
        self.model = np.full(n, -1, dtype=np.int16)
        self.score = np.zeros(n, dtype=np.float64)
        self.decision = np.zeros(n, dtype=np.int8)
        self.segment = np.zeros(n, dtype=np.int16)
        self.label = np.full(n, -1, dtype=np.int8)
        self.label_time = np.zeros(n, dtype=np.int64)
        self._arrivals: tuple[np.ndarray, np.ndarray] | None = None
        self.repeats = 0

    def record(self, batch: Decisions) -> int:
        """Store decisions; returns how many events were new."""
        if batch.model not in self.models:
            self.models.append(batch.model)
        new = self.model[batch.keys] < 0
        keys = batch.keys[new]
        self.model[keys] = self.models.index(batch.model)
        self.score[keys] = batch.score[new]
        self.decision[keys] = batch.decision[new]
        self.segment[keys] = batch.segment[new]
        self.repeats += int((~new).sum())
        return len(keys)

    def add_labels(self, keys: np.ndarray, label: np.ndarray, label_time: np.ndarray) -> int:
        """Store labels with the time each one arrived; returns how many were new."""
        new = self.label[keys] < 0
        self.label[keys[new]] = label[new]
        self.label_time[keys[new]] = label_time[new]
        self._arrivals = None
        self.repeats += int((~new).sum())
        return int(new.sum())

    def labelled(self, after_ms: int, until_ms: int) -> Labelled:
        """Decisions whose label arrived in (after_ms, until_ms]."""
        if self._arrivals is None:
            known = np.flatnonzero(self.label >= 0)
            order = known[np.argsort(self.label_time[known], kind="stable")]
            self._arrivals = order, self.label_time[order]
        order, times = self._arrivals
        first, last = np.searchsorted(times, [after_ms, until_ms], side="right")
        keys = order[first:last]
        keys = keys[self.model[keys] >= 0]
        return Labelled(
            keys,
            self.event_time[keys],
            self.label_time[keys],
            self.label[keys],
            self.score[keys],
            self.decision[keys],
            self.segment[keys],
        )
