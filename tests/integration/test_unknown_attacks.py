"""Integration: an attack of an unknown kind waits for a person, with the reason."""

import httpx
import pytest

from driftguard.common.clock import DAY_MS
from driftguard.common.config import load_config
from driftguard.common.settings import get_settings
from driftguard.data.synthetic import synthetic_unknown

from .helpers import DATASET, collect_predictions, log_rows, produce_synthetic, wait_for

pytestmark = pytest.mark.integration
CAP = load_config("configs/segment_hold.yaml")["cap"]
# two consumers, or a batch that is scored again after a crash, can go over the cap by one batch
BATCH = load_config("configs/consumer.yaml")["scoring"]["batch_size"]
PER_DAY = f"""
SELECT count(*), count(r.event_id) FROM decisions d LEFT JOIN reviews r USING (event_id)
GROUP BY d.event_time / {DAY_MS}
"""
REASONS = """
SELECT r.reason, d.unusual, d.decision, count(*)
FROM reviews r JOIN decisions d USING (event_id) JOIN wanted USING (event_id) GROUP BY 1, 2, 3
"""


def test_an_unknown_attack_waits_for_a_person():
    if DATASET not in load_config("configs/novelty.yaml")["sources"]:
        pytest.skip(f"the detector is switched off for {DATASET} in configs/novelty.yaml")
    ids, _ = produce_synthetic(3000, 0.0, rate_eps=500, seed=31, change=synthetic_unknown)
    predictions = collect_predictions(set(ids), timeout_s=120)
    unusual = [p for p in predictions if p["unusual"]]
    assert unusual, (
        "the champion has no detector; register a first model that has one: docker compose run "
        "--rm bootstrap python scripts/bootstrap.py --source synthetic --o-force-champion"
    )
    waiting = {p["event_id"]: p["unusual"] for p in unusual if p["review"]}
    # an alarm needs no review, and the cap leaves the rest to the model
    assert waiting and all(p["decision"] == 0 for p in unusual if p["review"])

    ids = list(waiting)
    assert wait_for(lambda: sum(int(row[3]) for row in log_rows(REASONS, ids)) == len(ids), 60)
    for reason, stored, decision, _ in log_rows(REASONS, ids):
        assert reason == stored and decision == "0"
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
