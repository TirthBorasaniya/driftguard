"""Integration: a break is repaired although services are killed, and a burst asks few questions."""

import pytest

from driftguard.benchmark.live_break import LiveBreak
from driftguard.common.clock import DAY_MS
from driftguard.common.mlflow_client import CHAMPION, MlflowRegistry, model_name
from driftguard.common.settings import get_settings
from driftguard.data.registry import dataset_config
from driftguard.recovery.questions import Questions
from driftguard.recovery.strategies import DRIFT_SIGNALS

from .helpers import DATASET, compose, log_rows, metric_value, wait_for

pytestmark = pytest.mark.integration
PER_DAY = 1500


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


def test_a_break_is_held_reviewed_and_repaired_although_services_are_killed():
    settings = get_settings()
    if settings.retrain_strategy == DRIFT_SIGNALS:
        pytest.skip("this stack runs the drift-signal strategy")
    registry = MlflowRegistry(settings.mlflow_tracking_uri)
    scenario = LiveBreak(DATASET, days=12, break_day=4, per_day=PER_DAY)
    report = scenario.run(_kill)

    first: dict[str, int] = {}
    for action in report["actions"]:
        first.setdefault(action["kind"], (action["at_ms"] - scenario.break_ms) // DAY_MS)
    assert first["hold"] >= 0 and first["retrain"] <= first["promote"], report["actions"]
    # a share comes from about a hundred events, so three days together show the recovery
    before, after = report["false_alarms"][0], [report["false_alarms"][day] for day in (5, 6, 7)]
    assert before > 0.3 and sum(after) / 3 < before / 3, report["false_alarms"]
    assert sum(report["reviews"].values()) > 0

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

    since = f"event_time >= {scenario.start_ms}"
    # every event was decided once, and nothing was reviewed without a decision
    count = f"SELECT count(*) FROM decisions WHERE {since}"
    assert wait_for(lambda: int(log_rows(count)[0][0]) >= 12 * PER_DAY, 120, interval_s=5)
    assert int(log_rows(count)[0][0]) == 12 * PER_DAY
    orphans = "SELECT count(*) FROM reviews LEFT JOIN decisions d USING (event_id)"
    assert int(log_rows(f"{orphans} WHERE d.event_id IS NULL")[0][0]) == 0
    questions = f"SELECT min(event_time) / {DAY_MS} AS day FROM reviews WHERE {since}"
    per_day = log_rows(
        f"SELECT day, count(*) FROM ({questions} GROUP BY group_id, question) AS q GROUP BY 1"
    )
    most = Questions(dataset_config(DATASET)["reviews"]["groups"]).most(PER_DAY)
    assert per_day and all(int(count) <= most for _, count in per_day)
    # one training run per request, whatever died in between
    runs = registry.client.search_model_versions(f"name = '{model_name(DATASET)}'")
    asked = [v.tags["trigger_id"] for v in runs if v.tags["trigger_id"].startswith(f"{DATASET}-")]
    assert len(asked) == len(set(asked))

    # a burst of similar attacks is one group, and one answer decides all of its events that wait
    burst = scenario.burst()
    assert burst["waiting"] > 1000 and burst["question"] <= 4, burst
    body = {"verdict": "attack", "question": burst["question"], "reviewer": "integration"}
    answer = scenario.api.post(f"/groups/{burst['id']}/answer", json=body).raise_for_status()
    assert answer.json()["decided"] == burst["waiting"]
