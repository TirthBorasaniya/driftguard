"""The rules of a source, their versions, and what happened to them."""

import json

import fakeredis
import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from driftguard.common.clock import DAY_MS
from driftguard.common.config import load_config
from driftguard.common.settings import REPO_ROOT
from driftguard.decisions.tables import migrate
from driftguard.rules.book import (
    ASKED,
    DRAFT,
    ENDED,
    LIVE,
    RENEWED,
    SILENT,
    WRITTEN,
    RuleBook,
    RuleStateError,
    missing,
)
from driftguard.rules.conditions import Condition, Rule
from driftguard.rules.live import RULES_KEY, LiveRule

pytestmark = pytest.mark.unit
SLOW = Rule((Condition("duration", ">", 60.0),), 1)
SLOWER = Rule((Condition("duration", ">", 90.0),), 1)
CONFIG = load_config(REPO_ROOT / "configs" / "rules.yaml").data


@pytest.fixture
def engine():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    migrate(engine)
    return engine


@pytest.fixture
def book(engine):
    return RuleBook(engine, "kyoto", CONFIG)


def test_an_edit_is_a_new_version_and_the_old_one_stays(book):
    first = book.write("slow", SLOW, "ana", now_ms=1, event_ms=100)
    other = book.write("normal scan", Rule((Condition("count", "<", 3),), 0), "ben", 2, 200)
    second = book.write("slower", SLOWER, "ben", 3, 300, number=1)
    assert [(v.number, v.version) for v in (first, other, second)] == [(1, 1), (2, 1), (1, 2)]
    assert book.versions(1) == [first, second] and len(book.versions()) == 3
    assert (first.rule, first.state, first.share, first.written_ms) == (SLOW, DRAFT, 0.0, 100)
    assert second.rule == SLOWER and second.name == "slower"
    happened = [(c["version"], c["kind"], c["person"], c["event_ms"]) for c in book.changes(1)]
    assert happened == [(1, WRITTEN, "ana", 100), (2, WRITTEN, "ben", 300)]


def test_a_rule_that_does_not_exist_gets_no_version(book):
    with pytest.raises(KeyError):
        book.write("slow", SLOW, "ana", 1, 100, number=7)
    assert book.versions() == [] and book.changes(7) == []


def test_every_source_has_rules_of_its_own(engine, book):
    book.write("slow", SLOW, "ana", 1, 100)
    other = RuleBook(engine, "cicids2017", CONFIG)
    assert other.versions() == []
    assert other.write("slow", SLOW, "ana", 1, 100).number == 1


# ----- states -----


def states(book):
    return [version.state for version in book.versions(1)]


def test_a_silent_version_is_checked_for_two_weeks_and_replaces_the_one_before(book):
    book.write("slow", SLOW, "ana", 1, 100)
    book.write("slower", SLOWER, "ben", 2, 200, number=1)
    book.silent(1, 1, "ana", 3, 300)
    first, _ = book.versions(1)
    assert (first.state, first.since_ms, first.until_ms) == (SILENT, 300, 300 + 14 * DAY_MS)
    book.silent(1, 2, "ben", 4, 400)
    assert states(book) == [ENDED, SILENT]
    first, second = book.versions(1)
    assert first.until_ms == 400 and second.since_ms == 400
    ended = [change for change in book.changes(1) if change["kind"] == ENDED]
    assert [(c["version"], c["person"], c["reason"]) for c in ended] == [
        (1, None, "version 2 has taken its place")
    ]


def test_a_version_goes_through_its_states_only_forwards(book):
    book.write("slow", SLOW, "ana", 1, 100)
    with pytest.raises(KeyError):
        book.silent(1, 2, "ana", 2, 200)
    book.silent(1, 1, "ana", 2, 200)
    with pytest.raises(RuleStateError, match="only a draft"):
        book.silent(1, 1, "ana", 3, 300)
    book.end(1, 1, "ben", 4, 400)
    assert states(book) == [ENDED] and book.changes(1)[-1]["person"] == "ben"
    for change in (book.silent, book.end):
        with pytest.raises(RuleStateError):
            change(1, 1, "ana", 5, 500)


def test_the_consumer_hears_of_every_version_that_it_has_to_check(book):
    redis = fakeredis.FakeRedis(decode_responses=True)

    def published():
        saved = json.loads(redis.get(RULES_KEY.format(dataset="kyoto")))
        return [LiveRule.from_dict(rule) for rule in saved["rules"]]

    book.publish(redis)
    assert published() == []
    book.write("slow", SLOW, "ana", 1, 100)
    book.write("slower", SLOWER, "ana", 2, 100)
    book.silent(2, 1, "ana", 3, 300)
    book.publish(redis)
    assert published() == [LiveRule(2, 1, SLOWER, 0.0, 300 + 14 * DAY_MS)]
    book.end(2, 1, "ana", 4, 400)
    book.publish(redis)
    assert published() == []


# ----- shares -----


@pytest.fixture
def silent(book):
    """A version that has been silent since event time 200."""
    book.write("slow", SLOW, "ana", 1, 100)
    book.silent(1, 1, "ana", 2, 200)
    return book


def share(book, share, person="ana", unmet=(), at=300, version=1):
    return book.share(1, version, share, unmet, person, at, at)


def test_one_reviewer_can_switch_on_a_small_share_of_a_rule_that_has_proved_itself(silent):
    assert share(silent, 0.1)
    (version,) = silent.versions(1)
    assert (version.state, version.share, version.since_ms) == (LIVE, 0.1, 200)
    assert version.until_ms == 300 + 14 * DAY_MS
    # less is always possible, also when the rule no longer meets the limits
    assert share(silent, 0.01, "ben", unmet=["at most 10% wrong hits"], at=400)
    assert silent.versions(1)[0].share == 0.01 and silent.asked(1, 1) is None


@pytest.mark.parametrize(("wanted", "unmet"), [(0.5, []), (0.1, ["3 days on live traffic"])])
def test_everything_else_waits_for_a_second_reviewer(silent, wanted, unmet):
    assert not share(silent, wanted, unmet=unmet)
    assert not share(silent, wanted, unmet=unmet)  # asking twice does not count twice
    asked = silent.asked(1, 1)
    assert (asked["person"], asked["share"]) == ("ana", wanted)
    assert asked["reason"] == ("; ".join(unmet) or None)
    assert states(silent) == [SILENT]
    assert not share(silent, 1.0, "ben", unmet=unmet)  # another share is another request
    assert not share(silent, wanted, "ana", unmet=unmet)
    silent.renew(1, 1, "ana", 400, 400)  # which settles nothing
    assert share(silent, wanted, "ben", unmet=unmet, at=500)
    assert states(silent) == [LIVE] and silent.versions(1)[0].share == wanted
    kinds = [change["kind"] for change in silent.changes(1)]
    assert kinds == [WRITTEN, SILENT, ASKED, ASKED, ASKED, RENEWED, LIVE]
    last = silent.changes(1)[-1]
    assert (last["person"], last["reason"]) == ("ben", "asked by ana")


def test_a_share_needs_a_version_on_live_traffic_and_has_to_be_offered(silent):
    silent.write("slower", SLOWER, "ana", 3, 300, number=1)
    with pytest.raises(RuleStateError, match="checked on live traffic"):
        share(silent, 0.1, version=2)
    with pytest.raises(ValueError, match="1%, 10%, 50%, 100%"):
        share(silent, 0.2)
    share(silent, 0.1)
    with pytest.raises(RuleStateError, match="already"):
        share(silent, 0.1)


def test_a_new_live_version_takes_the_place_of_the_old_one(silent):
    share(silent, 0.1)
    silent.write("slower", SLOWER, "ana", 4, 400, number=1)
    silent.silent(1, 2, "ana", 5, 500)
    assert states(silent) == [LIVE, SILENT]  # the old one goes on deciding meanwhile
    share(silent, 0.1, at=600, version=2)
    assert states(silent) == [ENDED, LIVE]


def test_a_version_goes_on_for_two_more_weeks_when_somebody_renews_it(silent):
    silent.renew(1, 1, "ben", 5 * DAY_MS, 5 * DAY_MS)
    assert silent.versions(1)[0].until_ms == 19 * DAY_MS
    silent.end(1, 1, "ana", 6, 6)
    with pytest.raises(RuleStateError):
        silent.renew(1, 1, "ben", 7, 7)


def test_what_a_version_still_has_to_show(silent):
    (version,) = silent.versions(1)
    limits = CONFIG["silent"]
    after = version.since_ms + 3 * DAY_MS
    assert missing(version, 50, 5, after, limits) == []
    lacks = missing(version, 20, 3, after - DAY_MS // 2, limits)
    assert lacks == [
        "3 days on live traffic, so far 2.5",
        "50 hits whose truth is known, so far 20",
        "at most 10% wrong hits, so far 15%",
    ]
    assert len(missing(version, 0, 0, after, limits)) == 1
