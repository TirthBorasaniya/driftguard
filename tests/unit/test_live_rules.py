"""Rules on live traffic: what is published, and which events meet it."""

from dataclasses import replace

import fakeredis
import numpy as np
import pytest

from driftguard.data.registry import dataset_config
from driftguard.recovery.held import Scored, publish_held, review_router
from driftguard.recovery.parts import HELD_PART, NEAR_THRESHOLD
from driftguard.rules.conditions import Condition, Rule
from driftguard.rules.live import (
    RULE_SAMPLE,
    RULES_DISAGREE,
    LiveRule,
    RuleChecker,
    publish_rules,
)

pytestmark = pytest.mark.unit
NAMES, SAMPLE = ["duration", "count"], 0.01
SLOW = Rule((Condition("duration", ">", 60.0),), 1)
SCAN = Rule((Condition("count", ">=", 50),), 1)
QUIET = Rule((Condition("count", ">=", 50),), 0)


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


def met(checked):
    return [[(hit["rule"], hit["version"]) for hit in own] for own in checked.hits]


def test_every_rule_that_an_event_meets_is_noted_and_decides_nothing(redis):
    checker = RuleChecker(redis, "kyoto", SAMPLE)
    events = scored((90, 80), (90, 1), (1, 1))
    assert checker.check(events).hits == [[], [], []]  # nobody has written a rule
    publish_rules(redis, "kyoto", 1, [LiveRule(1, 2, SLOW, 0.0, 99), LiveRule(4, 1, SCAN, 0.0, 99)])
    checked = checker.check(events)
    assert met(checked) == [[(1, 2), (4, 1)], [(1, 2)], []]
    assert not any(hit["decided"] for own in checked.hits for hit in own)
    assert checked.decision == checked.reason == [None] * 3
    assert RuleChecker(redis, "cicids2017", SAMPLE).check(events).hits == [[], [], []]


def test_a_change_counts_from_the_next_batch_on_and_an_older_one_never_comes_back(redis):
    checker = RuleChecker(redis, "kyoto", SAMPLE)
    slow = [LiveRule(1, 1, SLOW, 0.0, 99)]
    publish_rules(redis, "kyoto", 5, slow)
    assert met(checker.check(scored((90, 1)))) == [[(1, 1)]]
    publish_rules(redis, "kyoto", 7, [])
    assert checker.check(scored((90, 1))).hits == [[]]
    # a service that had read the log before the rule was switched off
    publish_rules(redis, "kyoto", 5, slow)
    assert checker.check(scored((90, 1))).hits == [[]]


def test_a_rule_ends_at_its_event_time(redis):
    publish_rules(redis, "kyoto", 1, [LiveRule(1, 1, SLOW, 0.0, until_ms=11)])
    hits = RuleChecker(redis, "kyoto", SAMPLE).check(scored((90, 1), (90, 1), time=10))
    assert met(hits) == [[(1, 1)], []]


def test_a_rule_about_an_input_that_is_gone_does_not_stop_the_others(redis):
    gone = Rule((Condition("size", ">", 1),), 1)
    publish_rules(redis, "kyoto", 1, [LiveRule(1, 1, gone, 0.0, 99), LiveRule(2, 1, SLOW, 0.0, 99)])
    assert met(RuleChecker(redis, "kyoto", SAMPLE).check(scored((90, 1)))) == [[(2, 1)]]


# ----- decisions -----


def checked(redis, rules, events, sample=SAMPLE):
    publish_rules(redis, "kyoto", 1, rules)
    return RuleChecker(redis, "kyoto", sample).check(events)


def test_a_live_rule_decides_its_share_of_the_hits_and_keeps_it_when_it_grows(redis):
    events, before = scored(*[(90, 1)] * 4000), set()
    for share in (0.01, 0.1, 0.5, 1.0):
        found = checked(redis, [LiveRule(1, 1, SLOW, share, 9999)], events)
        decided = {i for i, decision in enumerate(found.decision) if decision == 1}
        assert decided == {i for i, own in enumerate(found.hits) if own[0]["decided"]}
        assert abs(len(decided) / 4000 - share) < 0.02 and before <= decided
        before = decided
    # another rule takes other events, or both would always be tried on the same hosts
    other = checked(redis, [LiveRule(2, 1, SLOW, 0.5, 9999)], events)
    same = checked(redis, [LiveRule(1, 1, SLOW, 0.5, 9999)], events)
    both = [
        a is not None and b is not None for a, b in zip(other.decision, same.decision, strict=True)
    ]
    assert abs(sum(both) / 4000 - 0.25) < 0.03


def test_rules_that_agree_decide_together_and_those_that_disagree_ask_a_person(redis):
    rules = [
        LiveRule(1, 1, SLOW, 1.0, 99),
        LiveRule(2, 1, SCAN, 1.0, 99),
        LiveRule(3, 1, QUIET, 0.0, 99),  # silent, so it cannot disagree
    ]
    found = checked(redis, rules, scored((90, 80), (90, 1), (1, 1)))
    assert found.decision == [1, 1, None] and found.reason == [None] * 3
    assert [[hit["decided"] for hit in own] for own in found.hits] == [
        [True, True, False],
        [True],
        [],
    ]
    rules[2] = LiveRule(3, 1, QUIET, 1.0, 99)
    found = checked(redis, rules, scored((90, 80), (90, 1)))
    assert found.decision == [None, 1] and found.reason == [RULES_DISAGREE, None]
    assert not any(hit["decided"] for hit in found.hits[0])


def test_a_person_sees_a_sample_of_what_rules_call_normal(redis):
    events = scored(*[(1, 80)] * 4000)
    found = checked(redis, [LiveRule(3, 1, QUIET, 1.0, 9999)], events, sample=0.05)
    assert set(found.decision) == {0} and set(found.reason) == {None, RULE_SAMPLE}
    assert abs(found.reason.count(RULE_SAMPLE) / 4000 - 0.05) < 0.015
    alarms = checked(redis, [LiveRule(3, 1, SCAN, 1.0, 9999)], events, sample=0.05)
    assert set(alarms.decision) == {1} and set(alarms.reason) == {None}


@pytest.mark.parametrize("dataset", ["kyoto", "cicids2017"])
def test_what_rules_have_said_replaces_every_other_reason_for_a_review(redis, dataset):
    """With and without groups: a decided event needs nobody, and no hold can ask for it."""
    n = len(dataset_config(dataset)["reviews"].get("groups", {}).get("columns", []))
    names = [*NAMES, *dataset_config(dataset)["reviews"].get("groups", {}).get("columns", [])]
    rows = [(90, 1), (1, 80), (90, 80), (1, 1), (1, 2)]
    events = replace(
        scored(*[(*row, *[float(i)] * n) for i, row in enumerate(rows)]),
        names=names,
        score=np.full(5, 0.3),
        reason=[NEAR_THRESHOLD, None, None, NEAR_THRESHOLD, None],
    )
    publish_rules(
        redis, "kyoto", 1, [LiveRule(1, 1, SLOW, 1.0, 99), LiveRule(3, 1, QUIET, 1.0, 99)]
    )
    found = RuleChecker(redis, "kyoto", 1.0).check(events)
    assert found.decision == [1, 0, None, None, None]
    # the only part of these events is held
    publish_held(redis, dataset, 0, {1: None}, 1.0, [0.4, 1.0])
    routed = review_router(redis, dataset, 1.0).route(found.route(events))
    reasons = [review and review.reason for review in routed]
    assert reasons == [None, RULE_SAMPLE, RULES_DISAGREE, HELD_PART, HELD_PART]
