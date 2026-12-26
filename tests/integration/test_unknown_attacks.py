"""Integration: an attack of an unknown kind waits for a person, with the reason."""

import httpx
import pytest

from driftguard.common.clock import DAY_MS, day_start
from driftguard.common.settings import get_settings
from driftguard.data.registry import dataset_config
from driftguard.data.synthetic import UNKNOWN_FAMILY, synthetic_unknown
from driftguard.recovery.parts import HELD_PART
from driftguard.recovery.questions import Questions

from .helpers import DATASET, collect_predictions, log_rows, produce_synthetic, wait_for

pytestmark = pytest.mark.integration
# questions that these events have asked, and all events of their days
ASKED = "SELECT count(DISTINCT (group_id, question)) FROM reviews JOIN wanted USING (event_id)"
SCORED = f"""
SELECT count(*) FROM decisions WHERE event_time / {DAY_MS} IN
(SELECT event_time / {DAY_MS} FROM decisions JOIN wanted USING (event_id))
"""
REASONS = """
SELECT event_id, r.reason, d.decision
FROM reviews r JOIN decisions d USING (event_id) JOIN wanted USING (event_id)
"""


def test_an_unknown_attack_waits_for_a_person():
    """Its events are near the threshold, or unusual where the detector is switched on."""
    settings, unknown = get_settings(), set()
    headers = {"Authorization": f"Bearer {settings.admin_token.get_secret_value()}"}
    with httpx.Client(base_url=settings.reviews_url, headers=headers, timeout=10) as api:

        def get(path):
            return api.get(path).raise_for_status().json()

        newest = get("/status")["newest_event_ms"] or 0

        def attack(frame):
            frame = synthetic_unknown(frame)
            unknown.update(frame.loc[frame["label_family"] == UNKNOWN_FAMILY, "event_id"])
            # a day of its own, so that no group of an earlier run goes on
            first = max(day_start(newest) + DAY_MS, int(frame["event_time"].min()))
            return frame.assign(event_time=frame["event_time"] - frame["event_time"].min() + first)

        ids, _ = produce_synthetic(3000, 0.0, rate_eps=500, seed=31, change=attack)
        predictions = collect_predictions(set(ids), timeout_s=120)
        # a hold that an earlier test has left behind sends events for its own reason
        sent = [p for p in predictions if p["review_reason"] not in (None, HELD_PART)]
        waiting = {p["event_id"]: p["review_reason"] for p in sent}
        assert unknown & set(waiting), (
            "no event of the attack waits for a person; a champion that is older than these "
            "reviews stores no limit for them, so register a new first model: docker compose run "
            "--rm bootstrap python scripts/bootstrap.py --source synthetic --o-force-champion"
        )
        # an alarm needs no review, and what finds no room for a question stays with the model
        assert all(p["decision"] == 0 for p in sent)

        ids = sorted(waiting, key=lambda event_id: event_id not in unknown)
        assert wait_for(lambda: len(log_rows(REASONS, ids)) == len(ids), 60)
        for event_id, reason, decision in log_rows(REASONS, ids):
            assert reason == waiting[event_id] and decision == "0"
        rule = Questions(dataset_config(DATASET)["reviews"]["groups"])
        asked, scored = (int(log_rows(query, ids)[0][0]) for query in (ASKED, SCORED))
        assert 0 < asked <= rule.most(scored)

        outcome = get(f"/decisions/{ids[0]}")
        assert outcome["decided_by"] == "in review" and outcome["decision"] is None
        assert outcome["review_reason"] == waiting[ids[0]]
        group = get(f"/groups/{outcome['group']}")
        assert group["waiting"] > 0 and group["reason"] == waiting[ids[0]]
        body = {"verdict": "attack", "question": group["question"], "reviewer": "test"}
        answered = api.post(f"/groups/{group['id']}/answer", json=body).raise_for_status().json()
        assert answered["decided"] == group["waiting"]
        outcome = get(f"/decisions/{ids[0]}")
        assert outcome["decision"] == "attack" and outcome["decided_by"] == "reviewer"
