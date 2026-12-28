"""Integration: a rule runs over past traffic, is checked silently, decides, and ends by itself."""

import itertools
import uuid
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from driftguard.benchmark.live_break import FIRST_DAY_MS
from driftguard.common.clock import DAY_MS, MINUTE_MS, day_start
from driftguard.common.settings import get_settings
from driftguard.data.synthetic import synthetic_flows
from driftguard.recovery.strategies import DRIFT_SIGNALS
from driftguard.rules.keeper import RULE_ENDED

from .helpers import DATASET, log_rows, produce, wait_for

pytestmark = pytest.mark.integration
# events of a whole day, and of each part of the traffic after the silent day
EVENTS, PART = 2000, 500
# One input comes with the event, and the consumer computes the other one. Four of five events that
# meet both are normal traffic, so this rule is wrong too often.
RULE = {
    "conditions": [
        {"input": "flow_duration", "test": ">", "value": 5},
        {"input": "src_mean_fwd_bytes_60s", "test": ">", "value": 3},
    ],
    "decision": "attack",
}
FIRST, SECOND = "it-first", "it-second"
STORED = "SELECT count(*) FROM decisions JOIN labels USING (event_id) JOIN wanted USING (event_id)"
# how many events have met the rule, and what it has decided about them
SAID = """
SELECT CASE WHEN h.event_id IS NULL THEN 'other' ELSE 'met' END, h.decided, d.rule_decision,
count(*)
FROM decisions d JOIN wanted USING (event_id)
LEFT JOIN rule_hits h ON h.event_id = d.event_id AND h.rule = {number}
GROUP BY 1, 2, 3
"""
OTHER, SILENT, DECIDED = ("other", "", ""), ("met", "0", ""), ("met", "1", "1")
# events that only the rule calls an attack, and events of the rule that wait for a person
CHANGED = """
SELECT event_id FROM decisions JOIN wanted USING (event_id)
WHERE rule_decision = 1 AND decision = 0 ORDER BY event_id LIMIT 1
"""
WAITING = """
SELECT count(*) FROM reviews JOIN rule_hits USING (event_id) JOIN wanted USING (event_id)
WHERE decided = 1
"""


def send(n_events: int, at_ms: int, seed: int) -> list[str]:
    """
    Ordinary traffic, an event per second; returns the ids once decisions and labels are stored.

    It is drawn like the history of the first model, so its labels teach the next one nothing new.
    """
    tag = f"-{uuid.uuid4().hex[:8]}"
    frame = synthetic_flows(
        DATASET, n_events, seed=seed, start_time_ms=at_ms, step_ms=1000, id_tag=tag
    )
    produce(frame, seed=seed)
    ids = frame["event_id"].tolist()
    assert wait_for(
        lambda: int(log_rows(STORED, ids)[0][0]) == n_events, 180
    ), f"not all of the {n_events} events have a decision and a label after 3 minutes"
    return ids


@pytest.fixture(scope="module")
def played(api) -> Iterator[SimpleNamespace]:
    """
    The life of a rule, played once for all tests of this file; each looks at one side of it.

    Returns
    -------
    played : namespace
        `day_ms` is the silent day, and `last_ms` the one after it. `past` and `again` are the runs
        over the day before the silent one and over the silent one. `silent`, `asked`, and `live`
        describe the rule after its silent day and after each request to switch it on, and `ended`
        at the end. `said` counts what it said about the `events` of the parts that these name.
    """
    if get_settings().retrain_strategy == DRIFT_SIGNALS:
        pytest.skip("this stack runs the drift-signal strategy, which judges no rules")

    def get(path: str, **params: Any) -> dict[str, Any]:
        return api.get(path, params=params).raise_for_status().json()

    def post(path: str, **body: Any) -> dict[str, Any]:
        return api.post(path, json=body).raise_for_status().json()

    newest = get("/status")["newest_event_ms"]
    first_ms = FIRST_DAY_MS if newest is None else day_start(newest) + DAY_MS
    day_ms, last_ms = first_ms + DAY_MS, first_ms + 2 * DAY_MS
    send(EVENTS, first_ms + 60 * MINUTE_MS, seed=41)
    past = post("/rules/past", **RULE, days=1)
    number = post("/rules", **RULE, name="long and heavy", reviewer=FIRST)["rule"]
    here, events, said = f"/rules/{number}/versions/1", {}, {}

    def stage(name: str, ids: list[str]) -> dict[tuple[str, ...], int]:
        rows = log_rows(SAID.format(number=number), ids)
        events[name], said[name] = ids, {tuple(row[:3]): int(row[3]) for row in rows}
        return said[name]

    try:
        post(here, to="silent", reviewer=FIRST)
        stage("silent", send(EVENTS, day_ms + 60 * MINUTE_MS, seed=42))
        silent, again = get(f"/rules/{number}"), post("/rules/past", **RULE, days=1)
        # a step that comes late would count the hits of this day and end the rule at once
        assert wait_for(
            lambda: (get("/status")["judged_ms"] or 0) >= day_ms, 600, 2
        ), "the strategy has not judged the day before the silent one within 10 minutes"
        asked = post(here, to="live", share=1, reviewer=FIRST)
        live = post(here, to="live", share=1, reviewer=SECOND)
        stage("live", send(PART, day_ms + 180 * MINUTE_MS, seed=43))
        send(PART, last_ms + 60 * MINUTE_MS, seed=44)
        assert wait_for(
            lambda: get(f"/rules/{number}")["versions"][0]["state"] == "ended", 600, 2
        ), "the rule has not ended within 10 minutes after its day"
        # the consumer learns of it a moment later
        minutes = itertools.count(120, 10)
        assert wait_for(
            lambda: set(stage("ended", send(PART, last_ms + next(minutes) * MINUTE_MS, seed=45)))
            == {OTHER},
            60,
        ), f"the consumer still checks the rule a minute after its end: {said['ended']}"
        yield SimpleNamespace(
            day_ms=day_ms,
            last_ms=last_ms,
            past=past,
            again=again,
            silent=silent,
            asked=asked,
            live=live,
            ended=get(f"/rules/{number}"),
            said=said,
            events=events,
        )
    finally:
        # refused if it is over, as it should be; no other test may meet this rule
        api.post(here, json={"to": "ended", "reviewer": FIRST})


def hits_of(day: dict[str, Any]) -> int:
    """Events of a day that met the rule."""
    return day["changed"]["hits"] + day["same"]["hits"]


def test_a_rule_runs_over_past_traffic_before_it_is_written(played):
    (day,) = played.past["days"]
    assert day["day_ms"] == played.day_ms - DAY_MS and day["events"] == EVENTS
    assert day["changed"]["unknown"] == day["same"]["unknown"] == 0
    assert day["changed"]["wrong"] > hits_of(day) / 2 > 50


def test_a_silent_rule_meets_what_a_run_over_its_day_finds(played):
    """Inputs that the consumer computes are stored as the model and the rules have read them."""
    record = played.silent["versions"][0]["record"]
    days = [day for day in record["days"] if day["day_ms"] == played.day_ms]
    assert days == played.again["days"] and record["examples"] == played.again["examples"]
    assert days[0]["events"] == EVENTS
    met = hits_of(days[0])
    assert played.said["silent"] == {SILENT: met, OTHER: EVENTS - met} and met > 100


def test_a_large_share_takes_a_second_reviewer(played):
    (before,), (after,) = played.asked["versions"], played.live["versions"]
    assert (before["state"], before["share"]) == ("silent", 0)
    assert (before["asked"]["share"], before["asked"]["person"]) == (1, FIRST)
    assert "days on live traffic" in before["asked"]["reason"]
    assert (after["state"], after["share"], after["asked"]) == ("live", 1, None)
    last = played.live["changes"][-1]
    assert (last["kind"], last["person"], last["reason"]) == ("live", SECOND, f"asked by {FIRST}")


def test_a_live_rule_decides_what_it_meets_before_the_model(api, played):
    said, ids = played.said["live"], played.events["live"]
    assert set(said) == {DECIDED, OTHER} and sum(said.values()) == PART
    assert int(log_rows(WAITING, ids)[0][0]) == 0
    ((event_id,),) = log_rows(CHANGED, ids)
    outcome = api.get(f"/decisions/{event_id}").raise_for_status().json()
    assert (outcome["decision"], outcome["decided_by"]) == ("attack", "rule")
    assert outcome["model_decision"] == "normal"


def test_a_rule_that_is_wrong_too_often_ends_by_itself(api, played):
    """The strategy service judges it with the next day, and says so on the review screen."""
    end = played.ended["changes"][-1]
    assert (end["kind"], end["person"], end["event_ms"]) == ("ended", None, played.last_ms)
    assert "known hits were wrong" in end["reason"]
    taken = api.get("/actions", params={"since_ms": played.last_ms}).raise_for_status().json()
    ends = [action for action in taken["actions"] if action["kind"] == RULE_ENDED]
    assert [action["at_ms"] for action in ends] == [played.last_ms]
    assert end["reason"] in ends[0]["reason"]
