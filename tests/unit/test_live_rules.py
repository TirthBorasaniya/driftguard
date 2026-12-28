"""Rules on live traffic: what is published, and which events meet it."""

import fakeredis
import numpy as np
import pytest

from driftguard.recovery.held import Scored
from driftguard.rules.conditions import Condition, Rule
from driftguard.rules.live import LiveRule, RuleChecker, publish_rules

pytestmark = pytest.mark.unit
NAMES = ["duration", "count"]
SLOW = Rule((Condition("duration", ">", 60.0),), 1)
SCAN = Rule((Condition("count", ">=", 50),), 1)


def scored(*rows, time=0):
    """Events with these inputs, one after the other."""
    n = len(rows)
    return Scored(
        event_id=[f"e{i}" for i in range(n)],
        event_time=np.arange(n) + time,
        segment=np.zeros(n, dtype=np.int64),
        score=np.full(n, 0.1),
        threshold=np.full(n, 0.5),
        decision=[0] * n,
        model_version=["1"] * n,
        reason=[None] * n,
        inputs=np.array(rows, dtype=np.float64),
        names=NAMES,
    )


@pytest.fixture
def redis():
    return fakeredis.FakeRedis(decode_responses=True)


def met(hits):
    return [[(hit["rule"], hit["version"]) for hit in own] for own in hits]


def test_every_rule_that_an_event_meets_is_noted_and_decides_nothing(redis):
    checker = RuleChecker(redis, "kyoto")
    events = scored((90, 80), (90, 1), (1, 1))
    assert checker.check(events) == [[], [], []]  # nobody has written a rule
    publish_rules(redis, "kyoto", 1, [LiveRule(1, 2, SLOW, 0.0, 99), LiveRule(4, 1, SCAN, 0.0, 99)])
    hits = checker.check(events)
    assert met(hits) == [[(1, 2), (4, 1)], [(1, 2)], []]
    assert not any(hit["decided"] for own in hits for hit in own)
    assert RuleChecker(redis, "cicids2017").check(events) == [[], [], []]


def test_a_change_counts_from_the_next_batch_on_and_an_older_one_never_comes_back(redis):
    checker = RuleChecker(redis, "kyoto")
    slow = [LiveRule(1, 1, SLOW, 0.0, 99)]
    publish_rules(redis, "kyoto", 5, slow)
    assert met(checker.check(scored((90, 1)))) == [[(1, 1)]]
    publish_rules(redis, "kyoto", 7, [])
    assert checker.check(scored((90, 1))) == [[]]
    # a service that had read the log before the rule was switched off
    publish_rules(redis, "kyoto", 5, slow)
    assert checker.check(scored((90, 1))) == [[]]


def test_a_rule_ends_at_its_event_time(redis):
    publish_rules(redis, "kyoto", 1, [LiveRule(1, 1, SLOW, 0.0, until_ms=11)])
    hits = RuleChecker(redis, "kyoto").check(scored((90, 1), (90, 1), time=10))
    assert met(hits) == [[(1, 1)], []]


def test_a_rule_about_an_input_that_is_gone_does_not_stop_the_others(redis):
    gone = Rule((Condition("size", ">", 1),), 1)
    publish_rules(redis, "kyoto", 1, [LiveRule(1, 1, gone, 0.0, 99), LiveRule(2, 1, SLOW, 0.0, 99)])
    assert met(RuleChecker(redis, "kyoto").check(scored((90, 1)))) == [[(2, 1)]]
