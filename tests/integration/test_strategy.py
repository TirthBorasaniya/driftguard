"""Integration: a break is repaired although services are killed, and a burst asks few questions."""

from typing import Any

import pytest

from driftguard.benchmark.live_break import NEW_FIRST_MODEL, LiveBreak, o_first_model
from driftguard.common.clock import DAY_MS
from driftguard.common.mlflow_client import CHAMPION, MlflowRegistry, model_name
from driftguard.common.settings import get_settings
from driftguard.data.registry import dataset_config
from driftguard.recovery.controller import PROMOTE, RETRAIN
from driftguard.recovery.hold import HOLD
from driftguard.recovery.parts import HELD_PART
from driftguard.recovery.questions import Questions
from driftguard.recovery.strategies import DRIFT_SIGNALS

from .helpers import DATASET, compose, log_rows, metric_value, wait_for

pytestmark = pytest.mark.integration
DAYS, BREAK_DAY, PER_DAY = 12, 4, 1500
# segments of the traffic that the break brings; nothing else uses this protocol
NEW_TRAFFIC = "udp/"


def _kill(number: int) -> None:
    """
    Kill a service on the mornings after the break.

    The strategy dies while it judges a day, asks for a training run, waits for it, or changes the
    champion; which one it is depends on timing. The consumer dies once with held traffic.
    """
    if 1 <= number <= 4:
        compose("kill", "-s", "SIGKILL", "orchestrator")
        compose("start", "orchestrator")
    if number == 2:
        compose("kill", "-s", "SIGKILL", "consumer")
        compose("start", "consumer")


@pytest.fixture(scope="module")
def played() -> tuple[LiveBreak, dict[str, Any]]:
    """
    The scenario and its report, played once for all tests of this file.

    Each test looks at one side of it, so a fault in one does not hide how the others went.
    """
    settings = get_settings()
    if settings.retrain_strategy == DRIFT_SIGNALS:
        pytest.skip("this stack runs the drift-signal strategy")
    champion = MlflowRegistry(settings.mlflow_tracking_uri).get_alias(model_name(DATASET), CHAMPION)
    assert o_first_model(champion), f"the model in service can know the break; {NEW_FIRST_MODEL}"
    scenario = LiveBreak(DATASET, days=DAYS, break_day=BREAK_DAY, per_day=PER_DAY)
    return scenario, scenario.run(_kill)


def test_the_break_is_held_reviewed_and_repaired(played):
    """
    The hold starts from a surge, or from labels if the days before the scenario had this traffic.
    """
    scenario, report = played
    first: dict[str, int] = {}
    for action in report["actions"]:
        day = (action["at_ms"] - scenario.break_ms) // DAY_MS
        o_other = action["kind"] == HOLD and not action["evidence"]["part"].startswith(NEW_TRAFFIC)
        if day > 0 and not o_other:
            first.setdefault(action["kind"], day)
    assert {HOLD, RETRAIN, PROMOTE} <= set(first), report["actions"]
    assert max(first[HOLD], first[RETRAIN]) < first[PROMOTE], report["actions"]

    corrected = f"""
    SELECT count(*) FROM reviews r JOIN decisions d USING (event_id)
    JOIN review_answers a ON a.group_id = r.group_id AND a.number = r.answer
    WHERE r.reason = '{HELD_PART}' AND d.segment LIKE '{NEW_TRAFFIC}%'
    AND r.event_time >= {scenario.break_ms} AND d.decision = 1 AND a.verdict = 0
    """
    assert int(log_rows(corrected)[0][0]) > 0, report["reviews"]

    # a share comes from about a hundred events, so three days together show the recovery
    before, after = report["false_alarms"][0], [report["false_alarms"][day] for day in (5, 6, 7)]
    assert before > 0.3 and sum(after) / 3 < before / 3, report["false_alarms"]


def test_no_hold_starts_before_the_break(played):
    """
    The quiet days are drawn like the history of the first model, so a hold has no cause in them.

    On real traffic it can happen: 1.5 holds start in 100 days without a break (E7). It costs a few
    reviews until the answers end it. Here it points to a fault in what the hold compares.
    """
    scenario, report = played
    early = [
        action
        for action in report["actions"]
        if action["kind"] == HOLD and action["at_ms"] <= scenario.break_ms
    ]
    assert not early, early


def test_nothing_is_lost_or_done_twice(played):
    scenario, report = played
    settings = get_settings()
    registry = MlflowRegistry(settings.mlflow_tracking_uri)
    # the registry, the log, and the serving router agree on the champion
    serving = report["status"]["model"]
    champion = registry.get_alias(model_name(DATASET), CHAMPION)
    assert (champion.version, champion.threshold) == (serving["version"], serving["threshold"])
    assert wait_for(
        lambda: metric_value(
            f"{settings.serving_url}/metrics",
            "driftguard_model_info",
            alias="champion",
            version=champion.version,
        )
        == 1.0,
        60,
    )

    span = f"event_time >= {scenario.start_ms} AND event_time < {scenario.end_ms}"
    # every event was decided once, and nothing was reviewed without a decision
    count = f"SELECT count(*) FROM decisions WHERE {span}"
    assert wait_for(lambda: int(log_rows(count)[0][0]) >= DAYS * PER_DAY, 120, interval_s=5)
    assert int(log_rows(count)[0][0]) == DAYS * PER_DAY
    orphans = "SELECT count(*) FROM reviews LEFT JOIN decisions d USING (event_id)"
    assert int(log_rows(f"{orphans} WHERE d.event_id IS NULL")[0][0]) == 0
    questions = f"SELECT min(event_time) / {DAY_MS} AS day FROM reviews WHERE {span}"
    per_day = log_rows(
        f"SELECT day, count(*) FROM ({questions} GROUP BY group_id, question) AS q GROUP BY 1"
    )
    most = Questions(dataset_config(DATASET)["reviews"]["groups"]).most(PER_DAY)
    assert per_day and all(int(count) <= most for _, count in per_day)
    # one training run per request, whatever died in between
    runs = registry.client.search_model_versions(f"name = '{model_name(DATASET)}'")
    asked = [v.tags["trigger_id"] for v in runs if v.tags["trigger_id"].startswith(f"{DATASET}-")]
    assert len(asked) == len(set(asked))


def test_one_answer_decides_a_burst_of_similar_attacks(played):
    """The burst follows the last day of the scenario, so this test comes last."""
    scenario, _ = played
    burst = scenario.burst()
    assert burst["waiting"] > 1000 and burst["question"] <= 4, burst
    body = {"verdict": "attack", "question": burst["question"], "reviewer": "integration"}
    answer = scenario.api.post(f"/groups/{burst['id']}/answer", json=body).raise_for_status()
    # an event of the burst that was still on its way counts as well
    assert answer.json()["decided"] >= burst["waiting"]
