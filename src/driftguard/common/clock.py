"""Event-time units shared by scoring, the decision log, and the retraining strategies."""

MINUTE_MS = 60_000
DAY_MS = 24 * 60 * MINUTE_MS


def day_start(time_ms: int) -> int:
    """Start of the UTC day that holds this moment."""
    return int(time_ms) // DAY_MS * DAY_MS
