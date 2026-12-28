"""The part of the review API that is about rules."""

import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict
from itertools import groupby
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from redis.exceptions import RedisError

from driftguard.common.clock import DAY_MS, day_start
from driftguard.common.logging import get_logger
from driftguard.decisions import shapes
from driftguard.decisions.accounts import Caller
from driftguard.rules.book import (
    ENDED,
    LIVE,
    RENEWED,
    SILENT,
    RuleBook,
    RuleStateError,
    Version,
    missing,
)
from driftguard.rules.conditions import Condition, Rule
from driftguard.rules.record import Day, Record, RuleRecords

# ============= Constants =============

logger = get_logger("reviews.rules")
NAMES = {0: "normal", 1: "attack"}
DECISIONS = {name: value for value, name in NAMES.items()}


# ============= Shapes =============


def _count(count) -> dict[str, int]:
    return {**asdict(count), "unknown": count.unknown}


def _day(day: Day) -> dict[str, Any]:
    return {**asdict(day), "changed": _count(day.changed), "same": _count(day.same)}


def record_shape(record: Record) -> shapes.RuleRecord:
    """A record as the API returns it."""
    examples = [
        {**example, "model_decision": NAMES[example["decision"]], "truth": NAMES[example["truth"]]}
        for example in record.examples
    ]
    return shapes.RuleRecord(
        first_ms=record.first_ms,
        end_ms=record.end_ms,
        total=_day(record.total),
        days=[_day(day) for day in record.days],
        examples=examples,
    )


def _version(version: Version) -> dict[str, Any]:
    conditions, decision = version.rule.conditions, NAMES[version.rule.decision]
    return {**asdict(version), "conditions": list(map(asdict, conditions)), "decision": decision}


def _rule(draft: shapes.RuleDraft, inputs: Mapping[str, Any]) -> Rule:
    """The rule in a request, or a refusal that says what is wrong with it."""
    conditions = tuple(Condition(**condition.model_dump()) for condition in draft.conditions)
    rule = Rule(conditions, DECISIONS[draft.decision])
    try:
        rule.check(inputs)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return rule


# ============= Router =============


def rules_router(
    book: RuleBook,
    records: RuleRecords,
    config: Mapping[str, Any],
    inputs: Mapping[str, dict[str, float]],
    usual: Callable[[], Mapping[str, list[float]]],
    newest: Callable[[], int | None],
    publish: Callable[[], None],
    reader: Callable[..., Caller],
    reviewer: Callable[..., Caller],
) -> APIRouter:
    """
    Build the endpoints below `/rules`.

    Parameters
    ----------
    book, records
        The rules of the source, and what they have met.
    config : mapping
        `configs/rules.yaml` content.
    inputs : mapping
        Every input of the model with those of its values that have a name.
    usual : callable
        Lowest and highest usual value of normal traffic by input, as far as they are known.
    newest : callable
        Newest event time in the log.
    publish : callable
        Tells the consumer about a change.
    reader, reviewer : callable
        Dependencies that let somebody read, or change something.
    """
    router = APIRouter(prefix="/rules")
    protected, days = [Depends(reader)], config["past_days"]
    # a run reads whole days from the disk, so one at a time is enough
    running = threading.Lock()

    def event_ms() -> int:
        """Newest event time; without an event nothing can be tested or measured."""
        found = newest()
        if found is None:
            raise HTTPException(409, "nothing has been scored yet")
        return found

    def name_of(caller: Caller, given: str | None) -> str:
        try:
            return caller.named(given)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    def unmet(version: Version, record: Record, now_ms: int) -> list[str]:
        """What a version still has to show before one reviewer can switch it on alone."""
        parts = record.total.changed, record.total.same
        known, wrong = sum(c.right + c.wrong for c in parts), sum(c.wrong for c in parts)
        return missing(version, known, wrong, now_ms, config["silent"])

    def detail(number: int) -> shapes.RuleDetail:
        versions, now_ms = book.versions(number), newest() or 0
        if not versions:
            raise HTTPException(404, "no such rule")
        # an ended version is measured until a newer one is checked on live traffic
        started = [version for version in versions if version.since_ms is not None]
        measured = [v for v in started if v.state != ENDED] or started[-1:]
        shown = []
        for version in versions:
            extra: dict[str, Any] = {"record": None, "missing": [], "asked": None}
            if version in measured:
                o_over = version.state == ENDED
                until_ms = version.until_ms if o_over else day_start(now_ms) + DAY_MS
                record = records.live(version, until_ms)
                extra["record"] = record_shape(record)
                if not o_over:
                    extra["missing"] = unmet(version, record, now_ms)
                    extra["asked"] = book.asked(number, version.version)
            shown.append({**_version(version), **extra})
        return shapes.RuleDetail(rule=number, versions=shown, changes=book.changes(number))

    @router.get("/options", dependencies=protected)
    def options() -> shapes.RuleOptions:
        """What a condition can read, with what is usual, and how far back a rule can run."""
        ranges = usual()
        offered = []
        for name, named in inputs.items():
            low, high = ranges.get(name, (None, None))
            offered.append({"name": name, "usual_low": low, "usual_high": high, "named": named})
        return shapes.RuleOptions(
            inputs=offered,
            past_days=days["default"],
            most_past_days=days["most"],
            shares=config["shares"],
            alone=config["alone"],
        )

    @router.post("/past", dependencies=[Depends(reviewer)])
    def past(body: shapes.PastRun) -> shapes.RuleRecord:
        """What a rule would have done on the last days, the newest one included."""
        rule, wanted = _rule(body, inputs), body.days or int(days["default"])
        if wanted > int(days["most"]):
            raise HTTPException(422, f"a rule runs over at most {days['most']} days")
        end_ms = day_start(event_ms()) + DAY_MS
        if not running.acquire(blocking=False):
            raise HTTPException(409, "another rule is running over past traffic; try again soon")
        try:
            return record_shape(records.past(rule, end_ms - wanted * DAY_MS, end_ms))
        finally:
            running.release()

    @router.get("", dependencies=protected)
    def rules() -> shapes.RuleList:
        """Every rule with its versions."""
        by_rule = groupby(book.versions(), key=lambda version: version.number)
        listed = [{"rule": n, "versions": [_version(v) for v in own]} for n, own in by_rule]
        return shapes.RuleList(dataset=book.source, rules=listed)

    @router.post("")
    def write(
        body: shapes.NewRule, caller: Annotated[Caller, Depends(reviewer)]
    ) -> shapes.RuleDetail:
        """Keep a rule as a draft; an edit is a new version of a rule."""
        rule, person = _rule(body, inputs), name_of(caller, body.reviewer)
        now_ms = int(time.time() * 1000)
        try:
            draft = book.write(body.name, rule, person, now_ms, event_ms(), body.rule)
        except KeyError as exc:
            raise HTTPException(404, "no such rule") from exc
        return detail(draft.number)

    @router.get("/{number}", dependencies=protected)
    def rule(number: int) -> shapes.RuleDetail:
        """A rule, its versions, and everything that happened to it."""
        return detail(number)

    def share(number: int, version: int, wanted: float | None, who: dict[str, Any]) -> None:
        """Let a version decide a share of its hits, if one reviewer is enough for it."""
        found = next((v for v in book.versions(number) if v.version == version), None)
        if found is None:
            raise KeyError((number, version))
        lacks = []
        if found.since_ms is not None:
            record = records.live(found, day_start(who["event_ms"]) + DAY_MS)
            lacks = unmet(found, record, who["event_ms"])
        book.share(number, version, wanted, lacks, **who)

    @router.post("/{number}/versions/{version}")
    def step(
        number: int,
        version: int,
        body: shapes.RuleStep,
        caller: Annotated[Caller, Depends(reviewer)],
    ) -> shapes.RuleDetail:
        """
        Check a draft silently on live traffic, let a version decide a share of its hits, let it go
        on for longer, or end it.

        A share that takes a second reviewer is kept as a request until somebody else asks for it.
        """
        person = name_of(caller, body.reviewer)
        who = {"person": person, "now_ms": int(time.time() * 1000), "event_ms": event_ms()}
        try:
            if body.to == LIVE:
                share(number, version, body.share, who)
            else:
                change = {SILENT: book.silent, RENEWED: book.renew, ENDED: book.end}[body.to]
                change(number, version, **who)
        except KeyError as exc:
            raise HTTPException(404, "no such version of a rule") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuleStateError as exc:
            raise HTTPException(409, str(exc)) from exc
        try:
            publish()
        except RedisError as exc:
            # the strategy service publishes the rules again and again
            logger.warning("rules_not_published", error=type(exc).__name__)
            raise HTTPException(503, "the change is stored and counts within a minute") from exc
        return detail(number)

    return router
