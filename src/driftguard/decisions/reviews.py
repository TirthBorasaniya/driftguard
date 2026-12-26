"""Review queue: events that wait for a person, and what became of an event."""

from typing import Any

from sqlalchemy import Engine, func, select, update

from driftguard.decisions.tables import decisions, labels, reviews

# ============= Constants =============

MODEL, REVIEWER, IN_REVIEW = "model", "reviewer", "in review"


# ============= Queue =============


class AnsweredError(RuntimeError):
    """The event has its answer already; the first one stays."""


class ReviewQueue:
    """
    Events of one source that a person decides.

    Parameters
    ----------
    engine : Engine
        Migrated decision log database.
    source : str
        Source whose events are listed.
    """

    def __init__(self, engine: Engine, source: str):
        self.engine = engine
        self.source = source

    def _open(self):
        return (reviews.c.source == self.source) & reviews.c.verdict.is_(None)

    def count(self) -> int:
        """Events that wait for an answer."""
        with self.engine.connect() as connection:
            query = select(func.count()).select_from(reviews).where(self._open())
            return int(connection.execute(query).scalar_one())

    def waiting(self, limit: int = 50) -> list[dict[str, Any]]:
        """The oldest open events with what the model saw in them."""
        query = (
            select(
                reviews.c.event_id,
                reviews.c.event_time,
                reviews.c.reason,
                decisions.c.segment,
                decisions.c.score,
                decisions.c.threshold,
                decisions.c.decision.label("model_decision"),
                decisions.c.model_version,
            )
            .join(decisions, decisions.c.event_id == reviews.c.event_id)
            .where(self._open())
            .order_by(reviews.c.event_time, reviews.c.event_id)
            .limit(limit)
        )
        with self.engine.connect() as connection:
            return [dict(row) for row in connection.execute(query).mappings()]

    def answer(self, event_id: str, verdict: int, reviewer: str, now_ms: int) -> None:
        """
        Store what a person decided about an event.

        Parameters
        ----------
        event_id : str
            Event in the queue.
        verdict : int
            1 for an attack, 0 for normal traffic.
        reviewer : str
            Who decided.
        now_ms : int
            Wall-clock time.

        Raises
        ------
        KeyError
            If the event is not in the queue of this source.
        AnsweredError
            If it was answered before.
        """
        own = (reviews.c.event_id == event_id) & (reviews.c.source == self.source)
        values = {"verdict": int(verdict), "reviewer": reviewer, "answered_at": int(now_ms)}
        with self.engine.begin() as connection:
            query = update(reviews).where(own, reviews.c.verdict.is_(None)).values(**values)
            if connection.execute(query).rowcount:
                return
            if connection.execute(select(reviews.c.event_id).where(own)).first() is None:
                raise KeyError(event_id)
        raise AnsweredError(event_id)

    def outcome(self, event_id: str) -> dict[str, Any]:
        """
        The decision about one event and who made it.

        A held event has no decision until its review is answered.

        Raises
        ------
        KeyError
            If the log has no such event.
        """
        query = (
            select(
                decisions,
                reviews.c.event_id.label("review_id"),
                reviews.c.reason,
                reviews.c.verdict,
                labels.c.label,
            )
            .outerjoin(reviews, reviews.c.event_id == decisions.c.event_id)
            .outerjoin(labels, labels.c.event_id == decisions.c.event_id)
            .where(decisions.c.event_id == event_id, decisions.c.source == self.source)
        )
        with self.engine.connect() as connection:
            row = connection.execute(query).mappings().first()
        if row is None:
            raise KeyError(event_id)
        held = row["review_id"] is not None
        by = (IN_REVIEW if row["verdict"] is None else REVIEWER) if held else MODEL
        return {
            "event_id": event_id,
            "event_time": row["event_time"],
            "decision": row["verdict"] if held else row["decision"],
            "decided_by": by,
            "model_decision": row["decision"],
            "score": row["score"],
            "threshold": row["threshold"],
            "model_version": row["model_version"],
            "segment": row["segment"],
            "unusual": row["unusual"],
            "review_reason": row["reason"],
            "label": row["label"],
        }
