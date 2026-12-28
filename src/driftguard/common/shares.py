"""Fixed shares of the events, for what is tried on a part of the traffic first."""

import hashlib

# ============= Constants =============

HASH_SPACE = float(1 << 32)


# ============= Shares =============


def place_of(key: str) -> float:
    """
    Place of a key in [0, 1), always the same one, from its SHA-256 (never `hash()`).

    An event is in a share if its place lies below it, so a larger share holds all of a smaller one.
    """
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / HASH_SPACE
