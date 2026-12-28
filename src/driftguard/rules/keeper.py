"""Ends rules by themselves: when their time is over, or when they are wrong too often."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Connection, select

from driftguard.decisions.tables import rule_hits, take_turn
from driftguard.recovery.controller import Action
from driftguard.rules.book import ENDED, LIVE, SILENT, RuleBook, Version
from driftguard.rules.record import known_truth, with_truth

# ============= Constants =============

RULE_ENDED = "rule_ended"


# ============= Keeper =============


@dataclass(frozen=True)
class RuleEnd:
    """A version that ends by itself, why, and what shows it."""

    version: Version
    reason: str
    evidence: dict[str, Any]

    def action(self, day_ms: int) -> Action:
        """The end as an action of the strategy service, which people see on the review screen."""
        which = {"rule": self.version.number, "version": self.version.version}
        reason = f"{self.version.name}: {self.reason}"
        return Action(day_ms, RULE_ENDED, reason, {**which, **self.evidence})


class RuleKeeper:
    """
    Judges the rules once per finished day of event time, beside the strategy.

    Parameters
    ----------
    book : RuleBook
        Rules of the source, with their settings.
    """

    def __init__(self, book: RuleBook):
        self.book = book
        self.limits = book.config["ends"]

    def publish(self, redis_client) -> None:
        """See `RuleBook.publish`."""
        self.book.publish(redis_client)

    def due(self, day_ms: int) -> list[RuleEnd]:
        """
        Versions that end at the start of a day.

        A silent rule harms nobody, so only a live one is judged by its hits.
        """
        ends = []
        for version in self.book.versions():
            if version.state not in (SILENT, LIVE):
                continue
            if version.until_ms <= day_ms:
                ends.append(RuleEnd(version, "nobody has renewed it", {}))
            elif version.state == LIVE:
                known, wrong = self._newest(version)
                if known >= self.limits["known"] and wrong / known > self.limits["wrong"]:
                    reason = f"{wrong} of its last {known} known hits were wrong"
                    ends.append(RuleEnd(version, reason, {"known": known, "wrong": wrong}))
        return ends

    def _newest(self, version: Version) -> tuple[int, int]:
        """How many of the newest hits have a known truth, up to a limit, and how many are wrong."""
        source = self.book.source
        query = (
            select(known_truth)
            .select_from(with_truth(rule_hits, rule_hits.c.event_id))
            .where(
                rule_hits.c.source == source,
                rule_hits.c.rule == version.number,
                rule_hits.c.version == version.version,
                known_truth.is_not(None),
            )
            .order_by(rule_hits.c.event_time.desc())
            .limit(int(self.limits["last"]))
        )
        with self.book.engine.connect() as connection:
            truth = connection.execute(query).scalars().all()
        return len(truth), sum(value != version.rule.decision for value in truth)

    def end(
        self, connection: Connection, ends: Sequence[RuleEnd], now_ms: int, day_ms: int
    ) -> None:
        """Store these ends in the transaction of a step; what a person has ended stays as it is."""
        if ends:
            take_turn(connection, self.book.source)
        for end in ends:
            number, version = end.version.number, end.version.version
            if self.book.state_of(connection, number, version) != ENDED:
                self.book.end_by_itself(connection, number, version, now_ms, day_ms, end.reason)
