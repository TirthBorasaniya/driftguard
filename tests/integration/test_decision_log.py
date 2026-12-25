"""Integration: scoring does not depend on the decision log, and the log catches up afterwards."""

import subprocess

import pytest

from .helpers import collect_predictions, compose, log_rows, produce_synthetic, wait_for

pytestmark = pytest.mark.integration


def _stored(event_ids) -> int:
    """How many of these events the log holds; none while the database is still starting."""
    try:
        return int(
            log_rows("SELECT count(*) FROM decisions JOIN wanted USING (event_id)", event_ids)[0][0]
        )
    except subprocess.CalledProcessError:
        return 0


def test_scoring_goes_on_while_the_database_is_down():
    compose("stop", "postgres")
    try:
        ids, _ = produce_synthetic(2000, 0.0, rate_eps=500, seed=12)
        scored = {p["event_id"] for p in collect_predictions(set(ids), timeout_s=120)}
    finally:
        compose("start", "postgres")
    assert scored == set(ids)
    assert wait_for(lambda: _stored(ids) == 2000, 240, interval_s=5)
