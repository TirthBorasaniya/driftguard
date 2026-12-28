"""The rules of a source: their versions, where each one stands, and who changed what."""

from dataclasses import dataclass
from typing import Any

from sqlalchemy import Connection, Engine, func, select

from driftguard.decisions.tables import rule_changes, rules, take_turn
from driftguard.rules.conditions import Rule
from driftguard.rules.live import LiveRule, publish_rules

# ============= Constants =============

# written, checked without deciding, deciding a share of its hits, and over
STATES = DRAFT, SILENT, LIVE, ENDED = "draft", "silent", "live", "ended"
# kinds of changes besides the states
WRITTEN = "written"


# ============= Records =============


@dataclass(frozen=True)
class Version:
    """
    One version of a rule.

    Attributes
    ----------
    number, version : int
        The rule that it belongs to, and its place among the versions of that rule.
    name : str
        What people call it.
    rule : Rule
        Conditions and decision.
    written_ms : int
        Newest event when it was written.
    state : str
        One of `STATES`.
    share : float
        Share of its hits that it decides; 0 unless it is live.
    since_ms, until_ms : int or None
        Event time from which it was checked on live traffic, and at which it ends.
    """

    number: int
    version: int
    name: str
    rule: Rule
    written_ms: int
    state: str
    share: float
    since_ms: int | None
    until_ms: int | None


def _version(row) -> Version:
    rule = Rule.from_json(row["conditions"], row["decision"])
    names = ("version", "name", "written_ms", "state", "share", "since_ms", "until_ms")
    return Version(number=row["rule"], rule=rule, **{name: row[name] for name in names})


# ============= Book =============


class RuleBook:
    """
    Keeps the rules of one source in the decision log database.

    A version never changes what it checks or decides. Everything else that happens to it is a row
    of its own, with the person who did it.

    Parameters
    ----------
    engine : Engine
        Migrated decision log database.
    source : str
        Source whose events the rules are about.
    """

    def __init__(self, engine: Engine, source: str):
        self.engine = engine
        self.source = source

    # ----- reading -----

    def versions(self, number: int | None = None) -> list[Version]:
        """Every version of all rules, or of one, in the order of their numbers."""
        query = select(rules).where(rules.c.source == self.source)
        if number is not None:
            query = query.where(rules.c.rule == number)
        with self.engine.connect() as connection:
            rows = connection.execute(query.order_by(rules.c.rule, rules.c.version)).mappings()
            return [_version(row) for row in rows]

    def changes(self, number: int) -> list[dict[str, Any]]:
        """What happened to a rule, oldest first."""
        columns = [c for c in rule_changes.c if c.name not in ("source", "rule", "number")]
        order = rule_changes.c.changed_at, rule_changes.c.version, rule_changes.c.number
        query = select(*columns).where(
            rule_changes.c.source == self.source, rule_changes.c.rule == number
        )
        with self.engine.connect() as connection:
            return [dict(row) for row in connection.execute(query.order_by(*order)).mappings()]

    def publish(self, redis_client) -> None:
        """Tell the consumer which versions it has to check."""
        own = rules.c.source == self.source
        newest = select(func.max(rule_changes.c.changed_at)).where(
            rule_changes.c.source == self.source
        )
        active = select(rules).where(own, rules.c.state.in_((SILENT, LIVE)))
        with self.engine.connect() as connection:
            changed_at = connection.execute(newest).scalar_one() or 0
            rows = connection.execute(active.order_by(rules.c.rule, rules.c.version)).mappings()
            found = [_version(row) for row in rows]
        published = [LiveRule(v.number, v.version, v.rule, v.share, v.until_ms) for v in found]
        publish_rules(redis_client, self.source, changed_at, published)

    # ----- writing -----

    def write(
        self,
        name: str,
        rule: Rule,
        person: str,
        now_ms: int,
        event_ms: int,
        number: int | None = None,
    ) -> Version:
        """
        Store a new rule, or a new version of one.

        Parameters
        ----------
        name : str
            What people call it.
        rule : Rule
            Conditions and decision, checked before.
        person : str
            Who wrote it.
        now_ms, event_ms : int
            Wall-clock time, and the newest event time.
        number : int or None
            The rule that gets a new version; None for a new rule.

        Returns
        -------
        version : Version
            The draft.

        Raises
        ------
        KeyError
            If there is no rule with this number.
        """
        with self.engine.begin() as connection:
            take_turn(connection, self.source)
            own = rules.c.source == self.source
            if number is None:
                newest = select(func.max(rules.c.rule)).where(own)
                number, version = (connection.execute(newest).scalar_one() or 0) + 1, 1
            else:
                newest = select(func.max(rules.c.version)).where(own, rules.c.rule == number)
                last = connection.execute(newest).scalar_one()
                if last is None:
                    raise KeyError(number)
                version = last + 1
            row = {
                "rule": number,
                "version": version,
                "name": name,
                "conditions": rule.as_json(),
                "decision": rule.decision,
                "written_ms": int(event_ms),
                "state": DRAFT,
                "share": 0.0,
                "since_ms": None,
                "until_ms": None,
            }
            connection.execute(rules.insert(), [{"source": self.source, **row}])
            self._note(connection, number, version, WRITTEN, person, now_ms, event_ms)
        return _version(row)

    def _note(
        self,
        connection: Connection,
        number: int,
        version: int,
        kind: str,
        person: str | None,
        now_ms: int,
        event_ms: int,
        share: float | None = None,
        reason: str | None = None,
    ) -> None:
        """Add a row to what happened to a version."""
        own = (rule_changes.c.source == self.source) & (rule_changes.c.rule == number)
        own &= rule_changes.c.version == version
        last = connection.execute(select(func.max(rule_changes.c.number)).where(own)).scalar_one()
        row = {
            "source": self.source,
            "rule": number,
            "version": version,
            "number": (last or 0) + 1,
            "kind": kind,
            "share": share,
            "reason": reason,
            "person": person,
            "changed_at": int(now_ms),
            "event_ms": int(event_ms),
        }
        connection.execute(rule_changes.insert(), [row])
