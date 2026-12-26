"""Integration: an attack of an unknown kind waits for a person, with the reason."""

import httpx
import pytest

from driftguard.common.clock import DAY_MS
from driftguard.common.config import load_config
from driftguard.common.settings import get_settings
from driftguard.data.synthetic import UNKNOWN_FAMILY, synthetic_unknown
from driftguard.recovery.parts import HELD_PART

from .helpers import collect_predictions, log_rows, produce_synthetic, wait_for

pytestmark = pytest.mark.integration
CAP = load_config("configs/segment_hold.yaml")["cap"]
# two consumers, or a batch that is scored again after a crash, can go over the cap by one batch
BATCH = load_config("configs/consumer.yaml")["scoring"]["batch_size"]
PER_DAY = f"""
SELECT count(*), count(r.event_id) FROM decisions d LEFT JOIN reviews r USING (event_id)
GROUP BY d.event_time / {DAY_MS}
"""
REASONS = """
SELECT event_id, r.reason, d.decision
FROM reviews r JOIN decisions d USING (event_id) JOIN wanted USING (event_id)
"""


def test_an_unknown_attack_waits_for_a_person():
    """Its events are near the threshold, or unusual where the detector is switched on."""
    unknown = set()

    def attack(frame):
        frame = synthetic_unknown(frame)
        unknown.update(frame.loc[frame["label_family"] == UNKNOWN_FAMILY, "event_id"])
        return frame

    ids, _ = produce_synthetic(3000, 0.0, rate_eps=500, seed=31, change=attack)
    predictions = collect_predictions(set(ids), timeout_s=120)
    # a hold that an earlier test has left behind sends events for its own reason
    sent = [p for p in predictions if p["review_reason"] not in (None, HELD_PART)]
    waiting = {p["event_id"]: p["review_reason"] for p in sent}
    assert unknown & set(waiting), (
        "no event of the attack waits for a person; a champion that is older than these reviews "
        "stores no limit for them, so register a new first model: docker compose run --rm "
        "bootstrap python scripts/bootstrap.py --source synthetic --o-force-champion"
    )
    # an alarm needs no review, and the cap leaves the rest to the model
    assert all(p["decision"] == 0 for p in sent)

    ids = sorted(waiting, key=lambda event_id: event_id not in unknown)
    assert wait_for(lambda: len(log_rows(REASONS, ids)) == len(ids), 60)
    for event_id, reason, decision in log_rows(REASONS, ids):
        assert reason == waiting[event_id] and decision == "0"
    for events, reviewed in log_rows(PER_DAY):
        assert int(reviewed) <= CAP * int(events) + BATCH

    settings = get_settings()
    headers = {"Authorization": f"Bearer {settings.admin_token.get_secret_value()}"}
    with httpx.Client(base_url=settings.reviews_url, headers=headers, timeout=10) as api:
        outcome = api.get(f"/decisions/{ids[0]}").raise_for_status().json()
        assert outcome["decided_by"] == "in review" and outcome["decision"] is None
        assert outcome["review_reason"] == waiting[ids[0]]
        body = {"verdict": "attack", "reviewer": "test"}
        answered = api.post(f"/reviews/{ids[0]}", json=body).raise_for_status().json()
    assert answered["decision"] == "attack" and answered["decided_by"] == "reviewer"
