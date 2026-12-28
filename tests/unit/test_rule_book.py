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
from driftguard.rules.book import DRAFT, ENDED, SILENT, WRITTEN, RuleBook, RuleStateError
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
