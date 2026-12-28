"""Rules in the live services: what a silent rule meets is what a run over the past finds."""

import pytest
from sqlalchemy import select

from driftguard.common.clock import DAY_MS
from driftguard.decisions.tables import rule_hits
from driftguard.producer.replay import flow_record
from driftguard.rules.book import ENDED
from driftguard.rules.conditions import Condition, Rule
from driftguard.rules.keeper import RULE_ENDED
from driftguard.rules.record import RuleRecords
from tests.unit.test_live_detector import DATASET, START_MS, N, serve_a_day
from tests.unit.test_live_strategy import live_configs

pytestmark = pytest.mark.unit
# one input that comes with the event, and one that the consumer computes; most of the events that
# meet both are normal traffic
HEAVY = Rule(
    (Condition("flow_duration", ">", 5.0), Condition("src_mean_fwd_bytes_60s", ">", 3.0)), 1
)


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """A day without a rule, and a second one on which a rule is checked silently."""
    stack, frame = serve_a_day(tmp_path_factory.mktemp("rules"), live_configs(DATASET))
    stack.rules.write("heavy", HEAVY, "ana", 1, START_MS)
    stack.rules.silent(1, 1, "ana", 2, START_MS + DAY_MS)
    stack.rules.publish(stack.redis)
    names = stack.processor.features
    later = frame.assign(
        event_time=frame["event_time"] + DAY_MS, event_id="next-" + frame["event_id"]
    )
    stack.score([flow_record(row, DATASET, names) for row in later.to_dict("records")])
    stack.write()
    stack.send_labels(
        [
            {"event_id": event_id, "label": label, "label_family": "", "label_time": at_ms}
            for event_id, label, at_ms in zip(
                later["event_id"], later["label"].astype(int), later["event_time"], strict=True
            )
        ]
    )
    stack.write()
    return stack


def test_a_silent_rule_meets_the_events_that_a_run_over_the_same_day_finds(served):
    stack, day_ms = served, START_MS + DAY_MS
    records = RuleRecords(stack.engine, DATASET, stack.offline, stack.tables)
    with stack.engine.connect() as connection:
        met = set(connection.execute(select(rule_hits.c.event_id)).scalars())
    inputs = stack.offline.inputs(DATASET, stack.tables, day_ms)
    assert met == set(inputs.loc[HEAVY.matches(inputs), "event_id"])
    # each of the two conditions leaves something out
    assert 100 < len(met) < min((inputs[c.input] > c.value).sum() for c in HEAVY.conditions)
    (version,) = stack.rules.versions(1)
    live, past = (
        records.live(version, day_ms + DAY_MS),
        records.past(HEAVY, day_ms, day_ms + DAY_MS),
    )
    assert live.days == past.days and live.examples == past.examples
    total = live.total
    assert total.events == N and total.changed.hits + total.same.hits == len(met)
    assert total.changed.unknown == 0 and total.changed.wrong > 0 and total.same.right > 0


def test_a_silent_rule_changes_no_decision(served):
    """The model decides about every event as if there were no rule."""
    outcomes, _ = served.queue.changes(limit=3 * N)
    assert {outcome["decided_by"] for outcome in outcomes} <= {"model", "in review"}


def test_the_strategy_service_publishes_the_rules_again(served):
    """The consumer forgets them with Redis, and nobody has to touch the rule for that."""
    key = "dg:rules:cicids2017"
    before = served.redis.get(key)
    served.redis.delete(key)
    assert served.service.load()
    served.service.reconcile()
    assert served.redis.get(key) == before


def test_a_live_rule_that_is_wrong_too_often_ends_with_the_next_step(served):
    """And everybody can see why, next to what the strategy did."""
    stack, day_ms = served, START_MS + 2 * DAY_MS
    assert not stack.rules.share(1, 1, 1.0, [], "ana", 3, day_ms)
    assert stack.rules.share(1, 1, 1.0, [], "ben", 4, day_ms)
    stack.step(day_ms)
    assert stack.rules.versions(1)[0].state == ENDED
    ended = [action for action in stack.service.log.taken() if action["kind"] == RULE_ENDED]
    assert len(ended) == 1 and ended[0]["at_ms"] == day_ms
    assert ended[0]["reason"].startswith("heavy: ") and ended[0]["evidence"]["wrong"] > 40
    assert '"rules": []' in stack.redis.get("dg:rules:cicids2017")
