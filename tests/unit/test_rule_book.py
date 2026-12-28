"""The rules of a source, their versions, and what happened to them."""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from driftguard.decisions.tables import migrate
from driftguard.rules.book import DRAFT, WRITTEN, RuleBook
from driftguard.rules.conditions import Condition, Rule

pytestmark = pytest.mark.unit
SLOW = Rule((Condition("duration", ">", 60.0),), 1)
SLOWER = Rule((Condition("duration", ">", 90.0),), 1)


@pytest.fixture
def engine():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    migrate(engine)
    return engine


@pytest.fixture
def book(engine):
    return RuleBook(engine, "kyoto")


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
    other = RuleBook(engine, "cicids2017")
    assert other.versions() == []
    assert other.write("slow", SLOW, "ana", 1, 100).number == 1
