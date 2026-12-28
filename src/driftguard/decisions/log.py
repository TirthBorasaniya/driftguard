"""The decision log interface and its two stores: SQL for services, arrays for replays."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any, Protocol

import numpy as np
from sqlalchemy import Connection, Engine, Table, case, select

from driftguard.decisions.reviews import send_to_review
from driftguard.decisions.tables import (
    decisions,
    insert,
    labels,
    progress,
    rule_hits,
    take_turn,
)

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
    """
    Decisions whose label has arrived, as parallel arrays in label-arrival order.

    `weight` is the number of labelled decisions that a row stands for: one, or more after `sample`.
    """

    keys: np.ndarray
    event_time: np.ndarray
    label_time: np.ndarray
    label: np.ndarray
    score: np.ndarray
    decision: np.ndarray
    segment: np.ndarray
    weight: np.ndarray | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.weight is None:
            object.__setattr__(self, "weight", np.ones(len(self.keys)))

    def __len__(self) -> int:
        return len(self.keys)

    def take(self, index: np.ndarray) -> "Labelled":
        """Rows at `index` (positions or a boolean mask)."""
        return type(self)(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    @classmethod
    def concat(cls, parts: list["Labelled"]) -> "Labelled":
        """Join several reads."""
        names = [f.name for f in fields(cls)]
        return cls(**{name: np.concatenate([getattr(p, name) for p in parts]) for name in names})

    def sample(self, per_class: int, seed: Sequence[int]) -> "Labelled":
        """At most `per_class` rows of each class, drawn at random, in the same order."""
        rng = np.random.default_rng(seed)
        keep, weight = [], self.weight.copy()
        for value in (0, 1):
            own = np.flatnonzero(self.label == value)
            if len(own) > per_class:
                weight[own] *= len(own) / per_class
                own = rng.choice(own, per_class, replace=False)
            keep.append(own)
        return replace(self, weight=weight).take(np.sort(np.concatenate(keep)))

    def as_dict(self) -> dict[str, list]:
        """Plain values for JSON, without the columns that a subclass adds."""
        return {f.name: getattr(self, f.name).tolist() for f in fields(Labelled)}

    @classmethod
    def from_dict(cls, saved: dict[str, list]) -> "Labelled":
        """The rows that `as_dict` described."""
        kinds = {
            "event_time": np.int64,
            "label_time": np.int64,
            "label": np.int8,
            "score": np.float64,
            "decision": np.int8,
            "segment": np.int16,
            "weight": np.float64,
        }
        return cls(**{name: np.array(v, dtype=kinds.get(name)) for name, v in saved.items()})


@dataclass(frozen=True)
class LabelledBy(Labelled):
    """Labelled decisions with the model that made each one, and the answer of the shadow model."""

    model: np.ndarray
    threshold: np.ndarray
    shadow_model: np.ndarray
    # NaN where no model ran in shadow, or it did not answer
    shadow_score: np.ndarray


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

    def _insert(self, connection: Connection, table: Table, rows: list[dict]) -> set[str]:
        """Insert rows whose `event_id` is new; returns these ids."""
        if not rows:
            return set()
        statement = insert(connection, table).on_conflict_do_nothing(index_elements=["event_id"])
        added = connection.execute(statement.returning(table.c.event_id), rows).scalars().all()
        self.repeats += len(rows) - len(added)
        return set(added)

    def _hit(self, prediction: dict[str, Any], hit: dict[str, Any]) -> dict[str, Any]:
        """A rule that the event of a prediction has met, as a row."""
        event = {name: prediction[name] for name in ("event_id", "event_time")}
        met = {"rule": hit["rule"], "version": hit["version"], "decided": int(hit["decided"])}
        return {"source": self.source, **event, **met}

    def store(
        self,
        predictions: list[dict[str, Any]],
        label_records: list[dict[str, Any]],
        positions: Mapping[tuple[str, int], int],
    ) -> int:
        """
        Store what one poll of the topics returned, all of it or nothing.

        Parameters
        ----------
        predictions : list of dict
            Records of `predictions.v1`. An event with `review` set joins the review queue together
            with its decision, and so do the rules that it has met, so a repeated event never
            enters or counts a second time.
        label_records : list of dict
            Records of the label topic.
        positions : mapping
            Newest event time or label time per (stream, partition), stream `decisions` or
            `labels`; it only ever moves forward.

        Returns
        -------
        added : int
            Events that were new.
        """
        columns = ("event_id", "event_time", "model_version", "score", "threshold", "decision")
        columns += ("segment", "shadow_version", "shadow_score", "unusual", "rule_decision")
        # both copies of an event can come in one poll, and only the first one counts
        first: dict[str, dict[str, Any]] = {}
        for prediction in predictions:
            first.setdefault(prediction["event_id"], prediction)
        rows = [{"source": self.source} | {c: p[c] for c in columns} for p in first.values()]
        with self.engine.begin() as connection:
            change = {"change": take_turn(connection, self.source)}
            added = self._insert(connection, decisions, [row | change for row in rows])
            self.repeats += len(predictions) - len(first)
            new = [p for p in first.values() if p["event_id"] in added]
            held = [p for p in new if p["review"]]
            if held:
                send_to_review(connection, self.source, held)
            hits = [self._hit(p, hit) for p in new for hit in p["rule_hits"]]
            if hits:
                connection.execute(rule_hits.insert(), hits)
            self._insert(
                connection,
                labels,
                [{c: r[c] for c in ("event_id", "label", "label_time")} for r in label_records],
            )
            moved = [
                {"source": self.source, "stream": s, "partition": p, "position_ms": at_ms}
                for (s, p), at_ms in positions.items()
            ]
            if moved:
                statement = insert(connection, progress)
                old, new = progress.c.position_ms, statement.excluded.position_ms
                forward = {"position_ms": case((new > old, new), else_=old)}
                keys = ["source", "stream", "partition"]
                connection.execute(
                    statement.on_conflict_do_update(index_elements=keys, set_=forward), moved
                )
        return len(added)

    def record(self, batch: Decisions) -> int:
        """Store decisions; returns how many events were new."""
        columns = zip(
            batch.keys, batch.event_time, batch.score, batch.decision, batch.segment, strict=True
        )
        rows = [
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
        ]
        with self.engine.begin() as connection:
            change = {"change": take_turn(connection, self.source)}
            return len(self._insert(connection, decisions, [row | change for row in rows]))

    def add_labels(self, keys: np.ndarray, label: np.ndarray, label_time: np.ndarray) -> int:
        """Store labels with the time each one arrived; returns how many were new."""
        rows = [
            {"event_id": str(key), "label": int(value), "label_time": int(at)}
            for key, value, at in zip(keys, label, label_time, strict=True)
        ]
        with self.engine.begin() as connection:
            return len(self._insert(connection, labels, rows))

    def labelled(self, after_ms: int, until_ms: int) -> LabelledBy:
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
                decisions.c.model_version,
                decisions.c.threshold,
                decisions.c.shadow_version,
                decisions.c.shadow_score,
            )
            .join(labels, labels.c.event_id == decisions.c.event_id)
            .where(
                decisions.c.source == self.source,
                labels.c.label_time > int(after_ms),
                labels.c.label_time <= int(until_ms),
            )
            .order_by(labels.c.label_time, labels.c.event_id)
        )
        code = {name: i for i, name in enumerate(self.segments)}
        with self.engine.connect() as connection:
            # a segment that the source no longer defines says nothing about the current ones
            rows = [row for row in connection.execute(query) if row.segment in code]
        columns = list(zip(*rows, strict=True)) if rows else [()] * 11
        return LabelledBy(
            np.array(columns[0], dtype=object),
            np.array(columns[1], dtype=np.int64),
            np.array(columns[2], dtype=np.int64),
            np.array(columns[3], dtype=np.int8),
            np.array(columns[4], dtype=np.float64),
            np.array(columns[5], dtype=np.int8),
            np.array([code[name] for name in columns[6]], dtype=np.int16),
            np.array(columns[7], dtype=object),
            np.array(columns[8], dtype=np.float64),
            np.array(columns[9], dtype=object),
            np.array(columns[10], dtype=np.float64),  # None becomes NaN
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
