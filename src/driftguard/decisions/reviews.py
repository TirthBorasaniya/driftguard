"""Review queue: groups of events that wait for a person, and what became of an event."""

import json
from collections.abc import Iterable
from typing import Any

import numpy as np
from sqlalchemy import Column, Connection, Engine, and_, func, literal, select, tuple_, update

from driftguard.decisions.tables import (
    decisions,
    insert,
    labels,
    review_answers,
    review_groups,
    reviews,
    take_turn,
)

# ============= Constants =============

MODEL, RULE, REVIEWER, IN_REVIEW = "model", "rule", "reviewer", "in review"
NEWEST, FIRST, MOST_DIFFERENT = "newest", "first", "most different"
# most hosts of each kind that a group lists
MOST_HOSTS = 20
# newest events of a group among which the one that differs most is looked for
COMPARED = 200


# ============= Writing =============


def _rows(connection: Connection, column: Column, values: Iterable[str]) -> list[dict[str, Any]]:
    """Rows of the column's table that hold one of these values, read in portions."""
    found, values = [], list(values)
    for start in range(0, len(values), 500):
        query = select(column.table).where(column.in_(values[start : start + 500]))
        found += [dict(row) for row in connection.execute(query).mappings()]
    return found


def _covering(answers: list[dict[str, Any]], question: int) -> int | None:
    """
    Number of the answer that counts for a question, None while it has none.

    An answer covers every earlier question that was open. If one was answered by itself, that
    answer stays, and of several to the same question the newest counts.
    """
    known = [answer for answer in answers if answer["question"] >= question]
    if not known:
        return None
    return min(known, key=lambda answer: (answer["question"], -answer["number"]))["number"]


def _new_group(source: str, event: dict[str, Any]) -> dict[str, Any]:
    """A group without events; the first one gives it what all of them have in common."""
    shared = ("segment", "model_version", "decision", "threshold", "review_threshold")
    return {
        "id": event["review_group"],
        "source": source,
        "reason": event["review_reason"],
        **{name: event[name] for name in shared},
        **dict.fromkeys(("events", "waiting", "question"), 0),
        "first_ms": event["event_time"],
        "last_ms": event["event_time"],
        "newest_event": event["event_id"],
        "low_score": event["score"],
        "high_score": event["score"],
        "common": {"values": {}, "hosts": {}},
    }


def _add(group: dict[str, Any], event: dict[str, Any], o_waits: bool) -> None:
    """Count an event in its group and widen the ranges that the group reports."""
    group["events"] += 1
    group["waiting"] += int(o_waits)
    group["question"] = max(group["question"], event["review_question"])
    group["first_ms"] = min(group["first_ms"], event["event_time"])
    if event["event_time"] >= group["last_ms"]:
        group["last_ms"], group["newest_event"] = event["event_time"], event["event_id"]
    group["low_score"] = min(group["low_score"], event["score"])
    group["high_score"] = max(group["high_score"], event["score"])
    details = json.loads(event["review_details"] or "{}")
    values, hosts = (group["common"].setdefault(name, {}) for name in ("values", "hosts"))
    for name, value in details.get("values", {}).items():
        low, high = values.get(name, (value, value))
        values[name] = [min(low, value), max(high, value)]
    for name, host in details.get("hosts", {}).items():
        seen = hosts.setdefault(name, [])
        if host not in seen and len(seen) < MOST_HOSTS:
            seen.append(host)


def send_to_review(connection: Connection, source: str, events: list[dict[str, Any]]) -> None:
    """
    Put events into the queue together with their groups.

    If the question that covers an event has an answer already, the event gets it at once.

    Parameters
    ----------
    connection : Connection
        Transaction that holds the turn of the source, see `take_turn`.
    source : str
        Source of the events.
    events : list of dict
        New predictions with `review` set.
    """
    by_group: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        by_group.setdefault(event["review_group"], []).append(event)
    groups = {
        row["id"]: {**row, "common": json.loads(row["common"])}
        for row in _rows(connection, review_groups.c.id, by_group)
    }
    answers: dict[str, list[dict[str, Any]]] = {}
    for row in _rows(connection, review_answers.c.group_id, by_group):
        answers.setdefault(row["group_id"], []).append(row)
    rows = []
    for group_id, members in by_group.items():
        group = groups.setdefault(group_id, _new_group(source, members[0]))
        for event in members:
            answer = _covering(answers.get(group_id, []), event["review_question"])
            _add(group, event, answer is None)
            rows.append(
                {
                    "event_id": event["event_id"],
                    "source": source,
                    "event_time": event["event_time"],
                    "reason": event["review_reason"],
                    "group_id": group_id,
                    "question": event["review_question"],
                    "details": event["review_details"],
                    "answer": answer,
                }
            )
    changed = [{**group, "common": json.dumps(group["common"])} for group in groups.values()]
    statement = insert(connection, review_groups)
    new = {c.name: statement.excluded[c.name] for c in review_groups.c if not c.primary_key}
    connection.execute(statement.on_conflict_do_update(index_elements=["id"], set_=new), changed)
    connection.execute(reviews.insert(), rows)


# ============= Queue =============


class AnsweredError(RuntimeError):
    """The question has its answer already; it stays unless it is changed on purpose."""


class OutdatedError(RuntimeError):
    """The group has asked again since the reviewer looked at it."""


class ReviewQueue:
    """
    Groups of events of one source that a person decides.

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
        return (review_groups.c.source == self.source) & (review_groups.c.waiting > 0)

    def count(self) -> int:
        """Groups that wait for an answer."""
        with self.engine.connect() as connection:
            query = select(func.count()).select_from(review_groups).where(self._open())
            return int(connection.execute(query).scalar_one())

    def waiting(self, limit: int = 50) -> list[dict[str, Any]]:
        """The groups that wait, the oldest first."""
        order = review_groups.c.first_ms, review_groups.c.id
        query = select(review_groups).where(self._open()).order_by(*order).limit(limit)
        with self.engine.connect() as connection:
            rows = [dict(row) for row in connection.execute(query).mappings()]
        return [{**row, "common": json.loads(row["common"])} for row in rows]

    def _group(self, connection: Connection, group_id: str) -> dict[str, Any]:
        own = (review_groups.c.id == group_id) & (review_groups.c.source == self.source)
        row = connection.execute(select(review_groups).where(own)).mappings().first()
        if row is None:
            raise KeyError(group_id)
        return dict(row)

    def group(self, group_id: str) -> dict[str, Any]:
        """
        Everything about one group.

        Returns
        -------
        group : dict
            The columns of `review_groups`, and `questions` (when each was asked and how many events
            it covers), `answers` in their order, and `examples` of its events.

        Raises
        ------
        KeyError
            If this source has no such group.
        """
        asked = (
            select(
                reviews.c.question.label("number"),
                func.min(reviews.c.event_time).label("asked_ms"),
                func.count().label("events"),
            )
            .where(reviews.c.group_id == group_id)
            .group_by(reviews.c.question)
            .order_by(reviews.c.question)
        )
        given = select(review_answers).where(review_answers.c.group_id == group_id)
        with self.engine.connect() as connection:
            row = self._group(connection, group_id)
            questions = [dict(q) for q in connection.execute(asked).mappings()]
            order = given.order_by(review_answers.c.number)
            answers = [dict(answer) for answer in connection.execute(order).mappings()]
            examples = self._examples(connection, group_id)
        return {
            **row,
            "common": json.loads(row["common"]),
            "questions": questions,
            "answers": answers,
            "examples": examples,
        }

    def _examples(self, connection: Connection, group_id: str) -> list[dict[str, Any]]:
        """The newest event, the first one, and the one whose values differ most from the rest."""
        columns = reviews.c.event_id, reviews.c.event_time, reviews.c.details, decisions.c.score
        query = (
            select(*columns)
            .join(decisions, decisions.c.event_id == reviews.c.event_id)
            .where(reviews.c.group_id == group_id)
        )
        time, name = reviews.c.event_time, reviews.c.event_id
        newest = query.order_by(time.desc(), name.desc()).limit(COMPARED)
        rows = [dict(row) for row in connection.execute(newest).mappings()]
        first = connection.execute(query.order_by(time, name).limit(1)).mappings().first()
        chosen = {rows[0]["event_id"]: (NEWEST, rows[0])}
        chosen.setdefault(first["event_id"], (FIRST, dict(first)))
        other = rows[_farthest([json.loads(row["details"] or "{}") for row in rows])]
        chosen.setdefault(other["event_id"], (MOST_DIFFERENT, other))
        return [
            {**row, "details": json.loads(row["details"] or "{}"), "why": why}
            for why, row in chosen.values()
        ]

    def answer(
        self,
        group_id: str,
        verdict: int | None,
        question: int,
        reviewer: str,
        now_ms: int,
        o_change: bool = False,
    ) -> int:
        """
        Store what a person decided about a group.

        The answer decides every event that waits, and later events until the group asks again.

        Parameters
        ----------
        group_id : str
            Group in the queue.
        verdict : int or None
            1 for an attack, 0 for normal traffic, None when the reviewer is not sure; the model's
            decision then stands.
        question : int
            Newest question that the reviewer saw.
        reviewer : str
            Who decided.
        now_ms : int
            Wall-clock time.
        o_change : bool
            Replace the last answer. Both stay stored, and the new one decides the same events.

        Returns
        -------
        decided : int
            Events that the answer decided.

        Raises
        ------
        KeyError
            If this source has no such group.
        OutdatedError
            If the group has asked again since then.
        AnsweredError
            If nothing waits and the answer is not meant as a change.
        """
        own = reviews.c.group_id == group_id
        with self.engine.begin() as connection:
            change = take_turn(connection, self.source)
            group = self._group(connection, group_id)
            if group["question"] != question:
                raise OutdatedError(group_id)
            if not group["waiting"] and not o_change:
                raise AnsweredError(group_id)
            newest = select(func.max(review_answers.c.number))
            last = connection.execute(newest.where(review_answers.c.group_id == group_id))
            last = last.scalar_one() or 0
            row = {
                "group_id": group_id,
                "number": last + 1,
                "question": question,
                "verdict": verdict,
                "reviewer": reviewer,
                "answered_at": int(now_ms),
                "seen": group["events"],
            }
            connection.execute(review_answers.insert(), [row])
            meant = reviews.c.answer.is_(None) if group["waiting"] else reviews.c.answer == last
            decide = update(reviews).where(own, meant).values(answer=last + 1)
            decided = connection.execute(decide).rowcount
            events = select(reviews.c.event_id).where(own, reviews.c.answer == last + 1)
            connection.execute(
                update(decisions).where(decisions.c.event_id.in_(events)).values(change=change)
            )
            closed = update(review_groups).where(review_groups.c.id == group_id)
            connection.execute(closed.values(waiting=0))
        return decided

    # ----- what became of an event -----

    def _outcomes(self):
        """Decisions of this source with their review, its answer, and the label."""
        given = and_(
            review_answers.c.group_id == reviews.c.group_id,
            review_answers.c.number == reviews.c.answer,
        )
        return (
            select(
                decisions,
                reviews.c.group_id,
                reviews.c.reason,
                reviews.c.answer,
                review_answers.c.verdict,
                review_answers.c.reviewer,
                review_answers.c.answered_at,
                labels.c.label,
            )
            .outerjoin(reviews, reviews.c.event_id == decisions.c.event_id)
            .outerjoin(review_answers, given)
            .outerjoin(labels, labels.c.event_id == decisions.c.event_id)
            .where(decisions.c.source == self.source)
        )

    @staticmethod
    def _outcome(row) -> dict[str, Any]:
        """
        The decision about one event and who made it.

        An event in review has no decision until its question is answered. A person comes before the
        rules, and the rules before the model. When the reviewer was not sure, what comes next
        stands.
        """
        if row["group_id"] is not None and row["answer"] is None:
            by, decision = IN_REVIEW, None
        else:
            said = ((REVIEWER, "verdict"), (RULE, "rule_decision"), (MODEL, "decision"))
            by, decision = next((who, row[c]) for who, c in said if row[c] is not None)
        return {
            "event_id": row["event_id"],
            "event_time": row["event_time"],
            "decision": decision,
            "decided_by": by,
            "model_decision": row["decision"],
            "rule_decision": row["rule_decision"],
            "score": row["score"],
            "threshold": row["threshold"],
            "model_version": row["model_version"],
            "segment": row["segment"],
            "unusual": row["unusual"],
            "review_reason": row["reason"],
            "group": row["group_id"],
            "reviewer": row["reviewer"],
            "answered_at": row["answered_at"],
            "label": row["label"],
        }

    def outcome(self, event_id: str) -> dict[str, Any]:
        """
        What is decided about one event, see `_outcome`.

        Raises
        ------
        KeyError
            If the log has no such event.
        """
        query = self._outcomes().where(decisions.c.event_id == event_id)
        with self.engine.connect() as connection:
            row = connection.execute(query).mappings().first()
        if row is None:
            raise KeyError(event_id)
        return self._outcome(row)

    def changes(
        self, after: tuple[int, str] = (0, ""), limit: int = 1000
    ) -> tuple[list[dict[str, Any]], tuple[int, str]]:
        """
        Events in the order in which something was last decided about them.

        An event in review appears without a decision and comes again when it has one, so a reader
        that goes on from the returned position never misses a decision.

        Parameters
        ----------
        after : tuple of int and str
            Position that an earlier call returned.
        limit : int
            Most events.

        Returns
        -------
        outcomes, position : tuple
            What is decided about each event, and where the next call goes on.
        """
        place = tuple_(decisions.c.change, decisions.c.event_id)
        query = (
            self._outcomes()
            .where(place > tuple_(literal(after[0]), literal(after[1])))
            .order_by(decisions.c.change, decisions.c.event_id)
            .limit(limit)
        )
        with self.engine.connect() as connection:
            rows = connection.execute(query).mappings().all()
        position = (rows[-1]["change"], rows[-1]["event_id"]) if rows else after
        return [self._outcome(row) for row in rows], position


def _farthest(details: list[dict[str, Any]]) -> int:
    """Position of the event whose values are farthest from the medians, on a log scale."""
    names = sorted({name for item in details for name in item.get("values", {})})
    if not names:
        return len(details) - 1
    values = [[item.get("values", {}).get(name, 0.0) for name in names] for item in details]
    scale = np.log1p(np.maximum(np.array(values, dtype=np.float64), 0))
    return int(np.abs(scale - np.median(scale, axis=0)).sum(axis=1).argmax())
