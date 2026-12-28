"""What a rule is, and which events meet it."""

import numpy as np
import pytest

from driftguard.rules.conditions import LARGEST, Condition, Rule

pytestmark = pytest.mark.unit
SLOW_HTTP = Rule(
    (
        Condition("protocol", "=", 6),
        Condition("dst_port", "=", 80),
        Condition("flow_duration", ">", 60e6),
    ),
    1,
)


def test_an_event_has_to_meet_every_condition():
    columns = {
        "protocol": np.array([6, 6, 17, 6, 6]),
        "dst_port": np.array([80, 443, 80, 80, 80]),
        "flow_duration": np.array([61e6, 61e6, 61e6, 60e6, np.nan]),
        "unused": np.zeros(5),
    }
    assert SLOW_HTTP.matches(columns).tolist() == [True, False, False, False, False]
    assert SLOW_HTTP.inputs == ["protocol", "dst_port", "flow_duration"]


@pytest.mark.parametrize(
    ("test", "expected"),
    [
        ("<", [True, False, False]),
        ("<=", [True, True, False]),
        (">", [False, False, True]),
        (">=", [False, True, True]),
        ("=", [False, True, False]),
    ],
)
def test_the_stored_and_the_live_value_of_an_input_give_the_same_answer(test, expected):
    """The offline store keeps 0.1 in single precision, which is another number than 0.1."""
    rule = Rule((Condition("share", test, 0.1),), 1)
    live = np.array([0.0999, 0.1, 0.1001])
    stored = live.astype(np.float32)
    assert rule.matches({"share": live}).tolist() == expected
    assert rule.matches({"share": stored}).tolist() == expected


def test_a_rule_survives_its_way_through_the_database():
    assert Rule.from_json(SLOW_HTTP.as_json(), 1) == SLOW_HTTP


@pytest.mark.parametrize(
    ("conditions", "decision", "message"),
    [
        ((), 1, "1 to 5 conditions"),
        ((Condition("protocol", "=", 6),) * 6, 1, "1 to 5 conditions"),
        ((Condition("protocol", "=", 6),), 2, "normal or attack"),
        ((Condition("dst_prt", "=", 80),), 1, "no input 'dst_prt'"),
        ((Condition("protocol", "~", 6),), 1, "compares with one of"),
        ((Condition("protocol", "=", float("nan")),), 1, "no value"),
        ((Condition("protocol", "<", 10 * LARGEST),), 1, "no value"),
    ],
)
def test_a_rule_that_could_not_run_is_refused_with_a_reason(conditions, decision, message):
    with pytest.raises(ValueError, match=message):
        Rule(conditions, decision).check(["protocol", "dst_port"])
