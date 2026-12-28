"""How often a rule was right on past and on live traffic, as far as labels and answers say."""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import pyarrow.dataset as ds
from sqlalchemy import ColumnElement, Engine, FromClause, and_, case, func, select

from driftguard.common.clock import DAY_MS, day_start
from driftguard.decisions.tables import decisions, labels, review_answers, reviews, rule_hits
from driftguard.features.offline import OfflineStore
from driftguard.rules.book import Version
from driftguard.rules.conditions import Rule

# ============= Constants =============

# newest wrong hits that a record lists, and event ids in one query
MOST_EXAMPLES, PORTION = 10, 1000
# a label says what an event was; until it arrives, the answer of a person does
known_truth = func.coalesce(labels.c.label, review_answers.c.verdict)
EVENT = (
    decisions.c.event_id,
    decisions.c.event_time,
    decisions.c.score,
    decisions.c.decision,
    known_truth.label("truth"),
)


def with_truth(events: FromClause, event_id: ColumnElement) -> FromClause:
    """Events with their label and the answer of a person, for `known_truth`."""
    given = and_(
        review_answers.c.group_id == reviews.c.group_id,
        review_answers.c.number == reviews.c.answer,
    )
    return (
        events.outerjoin(labels, labels.c.event_id == event_id)
        .outerjoin(reviews, reviews.c.event_id == event_id)
        .outerjoin(review_answers, given)
    )


# ============= Records =============


@dataclass
class Count:
    """Hits of a rule, and how many of them are known to be right or wrong."""

    hits: int = 0
    right: int = 0
    wrong: int = 0

    def add(self, number: int, o_right: bool | None) -> None:
        """Count hits; `o_right` is None while nobody knows."""
        self.hits += number
        self.right += number * (o_right is True)
        self.wrong += number * (o_right is False)

    @property
    def unknown(self) -> int:
        """Hits about which nobody knows yet."""
        return self.hits - self.right - self.wrong


@dataclass
class Day:
    """
    What a rule met on one day, or in all days together.

    Attributes
    ----------
    day_ms : int
        Start of the day.
    events : int
        Scored events.
    changed, same : Count
        Hits on which the model has decided otherwise, and those on which it says the same.
    left : int
        Wrong decisions of the model of the kind that the rule corrects, on events that it does not
        meet: attacks that both miss, or false alarms that stay.
    """

    day_ms: int
    events: int = 0
    changed: Count = field(default_factory=Count)
    same: Count = field(default_factory=Count)
    left: int = 0


@dataclass(frozen=True)
class Record:
    """What a rule met from `first_ms` until before `end_ms`, per day, and its newest mistakes."""

    first_ms: int
    end_ms: int
    days: list[Day]
    examples: list[dict[str, Any]]

    @property
    def total(self) -> Day:
        """All days together."""
        out = Day(self.first_ms)
        for day in self.days:
            out.events += day.events
            out.left += day.left
            for mine, theirs in ((out.changed, day.changed), (out.same, day.same)):
                mine.hits += theirs.hits
                mine.right += theirs.right
                mine.wrong += theirs.wrong
        return out


# ============= Counting =============


class RuleRecords:
    """
    Compares rules with the model and with what is known about the events.

    Parameters
    ----------
    engine : Engine
        Migrated decision log database.
    source : str
        Source of the events.
    offline : OfflineStore
        Inputs of every scored event.
    tables : mapping
        Offline table to the inputs that it holds.
    shown : iterable of str
        Inputs that an example shows besides those in the conditions.
    """

    def __init__(
        self,
        engine: Engine,
        source: str,
        offline: OfflineStore,
        tables: Mapping[str, list[str]],
        shown: Iterable[str] = (),
    ):
        self.engine = engine
        self.source = source
        self.offline = offline
        self.tables = tables
        self.shown = list(shown)

    def _known(self, *columns, joined=None):
        """Decisions of this source with what is known about their events, or some of them."""
        events = decisions if joined is None else decisions.join(*joined)
        known = with_truth(events, decisions.c.event_id)
        return select(*columns).select_from(known).where(decisions.c.source == self.source)

    def _days(self, decision: int, first_ms: int, end_ms: int) -> dict[int, Day]:
        """Every day with events; `left` still holds all mistakes that the rule could correct."""
        day = (decisions.c.event_time // DAY_MS).label("day")
        mistake = (known_truth == decision) & (decisions.c.decision == 1 - decision)
        query = self._known(day, func.count(), func.sum(case((mistake, 1), else_=0))).where(
            decisions.c.event_time >= int(first_ms), decisions.c.event_time < int(end_ms)
        )
        with self.engine.connect() as connection:
            rows = connection.execute(query.group_by(day).order_by(day)).all()
        return {n: Day(n * DAY_MS, events=events, left=int(left)) for n, events, left in rows}

    def past(self, rule: Rule, first_ms: int, end_ms: int) -> Record:
        """
        What the rule would have met in the days from `first_ms` until before `end_ms`.

        One day of inputs is in memory at a time. An event without a decision, for example one that
        could not be scored, does not count.
        """
        first_ms, wrong = day_start(first_ms), []
        days = self._days(rule.decision, first_ms, end_ms)
        for number, day in days.items():
            inputs = self.offline.inputs(self.source, self.tables, day.day_ms, rule.inputs)
            ids = inputs.loc[rule.matches(inputs), "event_id"].tolist()
            counts: Counter = Counter()
            with self.engine.connect() as connection:
                for start in range(0, len(ids), PORTION):
                    own = decisions.c.event_id.in_(ids[start : start + PORTION])
                    rows = connection.execute(self._known(*EVENT).where(own)).mappings().all()
                    counts.update((row["decision"], row["truth"]) for row in rows)
                    wrong += [row for row in rows if row["truth"] == 1 - rule.decision]
            wrong = sorted(wrong, key=lambda row: row["event_time"])[-MOST_EXAMPLES:]
            self._count(days[number], rule.decision, counts)
        return Record(first_ms, end_ms, list(days.values()), self._examples(rule, wrong))

    def live(self, version: Version, end_ms: int) -> Record:
        """
        What a version has met on live traffic since it is checked there.

        Parameters
        ----------
        version : Version
            One that is, or was, silent or live.
        end_ms : int
            Event time up to which its hits count.
        """
        decision, first_ms = version.rule.decision, int(version.since_ms)
        met = (
            rule_hits.c.source == self.source,
            rule_hits.c.rule == version.number,
            rule_hits.c.version == version.version,
            rule_hits.c.event_time >= first_ms,
            rule_hits.c.event_time < int(end_ms),
        )
        day = (rule_hits.c.event_time // DAY_MS).label("day")
        known = decisions.c.decision, known_truth
        joined = rule_hits, rule_hits.c.event_id == decisions.c.event_id
        counted = self._known(day, *known, func.count(), joined=joined).where(*met)
        newest = self._known(*EVENT, joined=joined).where(*met, known_truth == 1 - decision)
        newest = newest.order_by(decisions.c.event_time.desc()).limit(MOST_EXAMPLES)
        counts: dict[int, dict[tuple[int, int | None], int]] = {}
        with self.engine.connect() as connection:
            for number, model, truth, hits in connection.execute(counted.group_by(day, *known)):
                counts.setdefault(number, {})[model, truth] = hits
            wrong = connection.execute(newest).mappings().all()
        # read last, so that it has every day on which something was met
        days = self._days(decision, first_ms, end_ms)
        for number, own in counts.items():
            self._count(days[number], decision, own)
        examples = self._examples(version.rule, wrong[::-1])
        return Record(first_ms, end_ms, list(days.values()), examples)

    @staticmethod
    def _count(day: Day, decision: int, counts: Mapping[tuple[int, int | None], int]) -> None:
        """Add hits by the decision of the model and by the truth."""
        for (model, truth), number in counts.items():
            o_right = None if truth is None else truth == decision
            (day.same if model == decision else day.changed).add(number, o_right)
        # a label can arrive between the two queries
        day.left = max(day.left - day.changed.right, 0)

    def _examples(self, rule: Rule, events: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """These events with their inputs, the newest first."""
        names, values = list(dict.fromkeys([*rule.inputs, *self.shown])), {}
        for day_ms in {day_start(event["event_time"]) for event in events}:
            wanted = ds.field("event_id").isin([event["event_id"] for event in events])
            part = self.offline.inputs(self.source, self.tables, day_ms, names, wanted)
            values |= {row.pop("event_id"): row for row in part.to_dict("records")}
        shown = [{**event, "values": values.get(event["event_id"], {})} for event in events]
        return shown[::-1]
