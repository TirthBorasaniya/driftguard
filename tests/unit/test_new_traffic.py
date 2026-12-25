"""Regression tests for August 2014: a new kind of normal traffic and a threshold it set alone."""

import copy

import numpy as np
import pytest

from driftguard.benchmark import recovery_eval as e6
from driftguard.common.clock import DAY_MS
from driftguard.common.config import load_config
from driftguard.common.settings import REPO_ROOT
from driftguard.recovery.controller import PROMOTE
from tests.unit.streams import day_ms, new_dns_traffic, shrink

pytestmark = pytest.mark.unit
BREAK = "2008-03-10"


@pytest.fixture(scope="module")
def evaluation():
    config = copy.deepcopy(load_config(REPO_ROOT / "configs" / "eval" / "e6.yaml").data)
    config["label_delay"] = {"min": 50, "max": 300}
    arrays = new_dns_traffic("2007-10-01", "2008-05-01", BREAK)
    return shrink(e6.Evaluation(config, [2008], arrays))


def _errors(stream, alarm, first_ms, days=7):
    """Share of normal events that alarm and of attacks missed in the days from a moment."""
    first, last = np.searchsorted(stream.event_time, [first_ms, first_ms + days * DAY_MS])
    label, alarm = stream.label[first:last], alarm[first:last]
    return alarm[label == 0].mean(), 1 - alarm[label == 1].mean()


def test_a_model_learns_from_the_newest_traffic_whatever_day_it_is_trained_on(evaluation):
    """The busiest new day must not end up only on the side that sets the threshold."""
    stream, _, seed = evaluation.start(1)
    trainer = evaluation.trainer(stream, evaluation.policy, seed)
    for day in range(3, 8):
        now_ms = day_ms(BREAK) + day * DAY_MS
        model, _ = trainer.train(now_ms)
        alarm = model.predict(stream.x) >= model.threshold
        false_alarms, missed = _errors(stream, alarm, now_ms)
        assert false_alarms < 0.10 and missed < 0.20, f"trained {day} days after the break"


@pytest.mark.parametrize("arm", ["error_triggered", "policy"])
def test_no_strategy_starts_to_serve_a_model_that_misses_most_attacks(evaluation, arm):
    stream, first, seed = evaluation.start(1)
    trainer = evaluation.trainer(stream, evaluation.policy, seed)
    host, actions = evaluation.run(arm, evaluation.policy, trainer, first)
    promoted = [a["at_ms"] for a in actions if a["kind"] == PROMOTE and a["at_ms"] > day_ms(BREAK)]
    assert promoted
    for at_ms in promoted:
        _, missed = _errors(stream, host.log.decision == 1, at_ms, days=2)
        assert missed < 0.20, f"{(at_ms - day_ms(BREAK)) // DAY_MS} days after the break"
