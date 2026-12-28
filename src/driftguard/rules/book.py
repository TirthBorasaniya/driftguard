"""The rules of a source: their versions, where each one stands, and who changed what."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Connection, Engine, func, select, update

from driftguard.common.clock import DAY_MS
from driftguard.decisions.tables import rule_changes, rules, take_turn
from driftguard.rules.conditions import Rule
from driftguard.rules.live import LiveRule, publish_rules

# ============= Constants =============

# written, checked without deciding, deciding a share of its hits, and over
STATES = DRAFT, SILENT, LIVE, ENDED = "draft", "silent", "live", "ended"
# kinds of changes besides the states: a request that waits for a second reviewer, and a later end
WRITTEN, ASKED, RENEWED = "written", "asked", "renewed"


# ============= Records =============


class RuleStateError(RuntimeError):
    """The version is in a state that does not allow the change; the message says why."""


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


def missing(version: Version, known: int, wrong: int, event_ms: int, limits) -> list[str]:
    """
    What a version still has to show before one reviewer can switch it on alone.

    Parameters
    ----------
    version : Version
        One that is silent or live.
    known, wrong : int
        Hits whose truth is known since it is checked, and how many of them it decides wrongly.
    event_ms : int
        Newest event time.
    limits : mapping
        `silent` block of `configs/rules.yaml`.

    Returns
    -------
    texts : list of str
        One entry per limit that it does not meet; empty if it meets all of them.
    """
    days, out = (event_ms - version.since_ms) / DAY_MS, []
    if days < limits["days"]:
        out.append(f"{limits['days']} days on live traffic, so far {days:.1f}")
    if known < limits["known"]:
        out.append(f"{limits['known']} hits whose truth is known, so far {known}")
    if known and wrong / known > limits["wrong"]:
        out.append(f"at most {limits['wrong']:.0%} wrong hits, so far {wrong / known:.0%}")
    return out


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
    config : mapping
        `configs/rules.yaml` content.
    """

    def __init__(self, engine: Engine, source: str, config: Mapping[str, Any]):
        self.engine = engine
        self.source = source
        self.config = config
        self.lasts_ms = int(config["ends"]["days"]) * DAY_MS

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

    # ----- changing the state -----

    def silent(self, number: int, version: int, person: str, now_ms: int, event_ms: int) -> None:
        """
        Check a draft on live traffic from now on; it decides nothing.

        Another silent version of the same rule ends, because the new one takes its place.

        Raises
        ------
        KeyError
            If there is no such version.
        RuleStateError
            If it is no draft.
        """
        with self.engine.begin() as connection:
            take_turn(connection, self.source)
            if self._own(connection, number, version).state != DRAFT:
                raise RuleStateError("only a draft can be switched to silent")
            self._replace(connection, number, version, SILENT, now_ms, event_ms)
            times = {"since_ms": int(event_ms), "until_ms": int(event_ms) + self.lasts_ms}
            self._set(connection, number, version, state=SILENT, **times)
            self._note(connection, number, version, SILENT, person, now_ms, event_ms)

    def share(
        self,
        number: int,
        version: int,
        share: float,
        unmet: Sequence[str],
        person: str,
        now_ms: int,
        event_ms: int,
    ) -> bool:
        """
        Let a version decide a share of its hits, or keep the request for a second reviewer.

        One reviewer is enough for a smaller share than now, and for up to `alone` if the version
        has shown what it has to. Otherwise the request waits until somebody else asks for the same.
        The version that was live before ends.

        Parameters
        ----------
        number, version : int
            The version.
        share : float
            One of the `shares` in `configs/rules.yaml`.
        unmet : sequence of str
            What `missing` has said.
        person : str
            Who wants it.
        now_ms, event_ms : int
            Wall-clock time, and the newest event time.

        Returns
        -------
        o_on : bool
            False while a second reviewer has to agree.

        Raises
        ------
        KeyError
            If there is no such version.
        ValueError
            If a rule cannot decide this share.
        RuleStateError
            If the version is not on live traffic, or decides this share already.
        """
        if share not in self.config["shares"]:
            offered = ", ".join(f"{value:.0%}" for value in self.config["shares"])
            raise ValueError(f"a rule decides one of these shares of its hits: {offered}")
        with self.engine.begin() as connection:
            take_turn(connection, self.source)
            own = self._own(connection, number, version)
            if own.state not in (SILENT, LIVE):
                raise RuleStateError("only a version that is checked on live traffic can decide")
            if share == own.share:
                raise RuleStateError(f"it decides {share:.0%} of its hits already")
            asked = self._asked(connection, number, version)
            o_same = asked is not None and asked["share"] == share
            o_second = o_same and asked["person"] != person
            o_alone = share < own.share or (share <= self.config["alone"] and not unmet)
            if not (o_alone or o_second):
                if not o_same:
                    reason = "; ".join(unmet) or None
                    self._note(
                        connection, number, version, ASKED, person, now_ms, event_ms, share, reason
                    )
                return False
            self._replace(connection, number, version, LIVE, now_ms, event_ms)
            until_ms = int(event_ms) + self.lasts_ms
            self._set(connection, number, version, state=LIVE, share=share, until_ms=until_ms)
            reason = f"asked by {asked['person']}" if o_second and not o_alone else None
            self._note(connection, number, version, LIVE, person, now_ms, event_ms, share, reason)
        return True

    def renew(self, number: int, version: int, person: str, now_ms: int, event_ms: int) -> None:
        """
        Let a version go on for as long as a new one from now on.

        Raises
        ------
        KeyError
            If there is no such version.
        RuleStateError
            If it is not on live traffic.
        """
        with self.engine.begin() as connection:
            take_turn(connection, self.source)
            if self._own(connection, number, version).state not in (SILENT, LIVE):
                raise RuleStateError("only a version that is checked on live traffic can go on")
            self._set(connection, number, version, until_ms=int(event_ms) + self.lasts_ms)
            self._note(connection, number, version, RENEWED, person, now_ms, event_ms)

    def asked(self, number: int, version: int) -> dict[str, Any] | None:
        """The request that waits for a second reviewer: its `share`, `person`, and `reason`."""
        with self.engine.connect() as connection:
            return self._asked(connection, number, version)

    def end(self, number: int, version: int, person: str, now_ms: int, event_ms: int) -> None:
        """
        Stop checking a version; it never comes back, but it can be written again.

        Raises
        ------
        KeyError
            If there is no such version.
        RuleStateError
            If it is over already.
        """
        with self.engine.begin() as connection:
            take_turn(connection, self.source)
            if self._own(connection, number, version).state == ENDED:
                raise RuleStateError("this version has ended already")
            self._end(connection, number, version, person, now_ms, event_ms)

    def state_of(self, connection: Connection, number: int, version: int) -> str:
        """State of a version within a transaction."""
        return self._own(connection, number, version).state

    def end_by_itself(
        self,
        connection: Connection,
        number: int,
        version: int,
        now_ms: int,
        event_ms: int,
        reason: str,
    ) -> None:
        """End a version within a transaction, without a person."""
        self._end(connection, number, version, None, now_ms, event_ms, reason)

    def _own(self, connection: Connection, number: int, version: int) -> Version:
        own = (rules.c.source == self.source) & (rules.c.rule == number)
        query = select(rules).where(own, rules.c.version == version)
        row = connection.execute(query).mappings().first()
        if row is None:
            raise KeyError((number, version))
        return _version(row)

    def _asked(self, connection: Connection, number: int, version: int) -> dict[str, Any] | None:
        """The newest change of a version if it is a request; only a renewal leaves it open."""
        own = (rule_changes.c.source == self.source) & (rule_changes.c.rule == number)
        own &= rule_changes.c.kind != RENEWED
        query = (
            select(rule_changes)
            .where(own, rule_changes.c.version == version)
            .order_by(rule_changes.c.number.desc())
            .limit(1)
        )
        row = connection.execute(query).mappings().first()
        return dict(row) if row is not None and row["kind"] == ASKED else None

    def _set(self, connection: Connection, number: int, version: int, **values: Any) -> None:
        own = (rules.c.source == self.source) & (rules.c.rule == number)
        change = update(rules).where(own, rules.c.version == version).values(**values)
        connection.execute(change)

    def _end(
        self,
        connection: Connection,
        number: int,
        version: int,
        person: str | None,
        now_ms: int,
        event_ms: int,
        reason: str | None = None,
    ) -> None:
        """End a version, by a person or by itself."""
        self._set(connection, number, version, state=ENDED, share=0.0, until_ms=int(event_ms))
        self._note(connection, number, version, ENDED, person, now_ms, event_ms, reason=reason)

    def _replace(
        self,
        connection: Connection,
        number: int,
        version: int,
        state: str,
        now_ms: int,
        event_ms: int,
    ) -> None:
        """End the other versions of a rule that are in a state which only one can have."""
        own = (rules.c.source == self.source) & (rules.c.rule == number)
        others = select(rules.c.version).where(
            own, rules.c.state == state, rules.c.version != version
        )
        for other in connection.execute(others).scalars().all():
            reason = f"version {version} has taken its place"
            self._end(connection, number, other, None, now_ms, event_ms, reason)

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
