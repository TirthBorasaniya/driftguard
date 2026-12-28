"""Rules end by themselves: after their time, or when they are wrong too often."""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from driftguard.common.clock import DAY_MS
from driftguard.decisions.live import LiveLog
from driftguard.decisions.tables import migrate
from driftguard.rules.book import ENDED, LIVE, SILENT, RuleBook
from driftguard.rules.keeper import RuleKeeper
from tests.unit.test_decision_writer import SEGMENTS, _label, _prediction
from tests.unit.test_rule_book import CONFIG, SLOW

pytestmark = pytest.mark.unit
DAY = 100 * DAY_MS


@pytest.fixture
def log():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    migrate(engine)
    return LiveLog(engine, "kyoto", SEGMENTS)


@pytest.fixture
def book(log):
    """A live rule and a silent one, both since the same moment."""
    book = RuleBook(log.engine, "kyoto", CONFIG)
    for name in ("live", "silent"):
        number = book.write(name, SLOW, "ana", 1, DAY).number
        book.silent(number, 1, "ana", 2, DAY)
    book.share(1, 1, 0.1, [], "ana", 3, DAY)
    return book


def met(log, first, right, wrong, unknown=0):
    """Events that both rules meet, one after the other; the wrong ones come first."""
    both = [{"rule": rule, "version": 1, "decided": False} for rule in (1, 2)]
    numbers = range(first, first + right + wrong + unknown)
    log.store([_prediction(i, DAY + i, rule_hits=both) for i in numbers], [], {})
    known = [_label(i, int(i >= first + wrong)) for i in numbers[: right + wrong]]
    log.store([], known, {})


def states(book):
    return [version.state for version in book.versions()]


def test_a_live_rule_that_is_wrong_too_often_ends_and_a_silent_one_does_not(log, book):
    keeper = RuleKeeper(book)
    met(log, 0, right=10, wrong=9, unknown=50)
    assert keeper.due(DAY + DAY_MS) == []  # 19 known hits say too little
    met(log, 100, right=5, wrong=0)
    (end,) = keeper.due(DAY + DAY_MS)  # 9 of 24
    assert (end.version.number, end.evidence) == (1, {"known": 24, "wrong": 9})
    action = end.action(DAY + DAY_MS)
    assert action.reason == "live: 9 of its last 24 known hits were wrong"
    assert action.evidence == {"rule": 1, "version": 1, "known": 24, "wrong": 9}
    met(log, 200, right=30, wrong=0)
    assert keeper.due(DAY + DAY_MS) == []  # 9 of 54
    # what was long ago no longer counts
    met(log, 300, right=0, wrong=60)
    met(log, 400, right=190, wrong=0)
    assert keeper.due(DAY + DAY_MS) == []


def test_every_rule_ends_after_its_time(book):
    keeper = RuleKeeper(book)
    assert keeper.due(DAY + 14 * DAY_MS - 1) == []
    book.renew(2, 1, "ana", 4, DAY + DAY_MS)
    (end,) = keeper.due(DAY + 14 * DAY_MS)
    assert end.version.number == 1 and end.reason == "nobody has renewed it"
    assert len(keeper.due(DAY + 15 * DAY_MS)) == 2


def test_an_end_is_stored_with_its_step_or_not_at_all(log, book):
    keeper, day = RuleKeeper(book), DAY + 20 * DAY_MS
    ends = keeper.due(day)
    book.end(2, 1, "ben", 5, day)  # somebody was faster

    def fails(connection):
        keeper.end(connection, ends, 6, day)
        raise RuntimeError("the database is gone")

    with pytest.raises(RuntimeError):
        log.save_step(day, {"n": 1}, also=fails)
    assert states(book) == [LIVE, ENDED] and log.load_state() is None
    log.save_step(day, {"n": 1}, also=lambda connection: keeper.end(connection, ends, 6, day))
    assert states(book) == [ENDED, ENDED] and log.load_state() == {"n": 1}
    last = [book.changes(number)[-1] for number in (1, 2)]
    assert [change["person"] for change in last] == [None, "ben"]
    assert last[0]["reason"] == "nobody has renewed it"
    assert SILENT not in states(book) and keeper.due(day) == []
