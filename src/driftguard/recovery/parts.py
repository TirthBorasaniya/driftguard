"""Parts of the traffic (a segment within a score band), and which of their events go to review."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

# ============= Constants =============

BANDS = ("passed clearly", "passed narrowly", "alarm")
# why an event went to review: a segment hold sent it, or its score did; the unknown-attack detector
# gives its own reasons
HELD_PART, NEAR_THRESHOLD = "held part", "near the threshold"


# ============= Parts =============


def part_of(
    segment: np.ndarray, score: np.ndarray, threshold: np.ndarray | float, edges: Sequence[float]
) -> np.ndarray:
    """Part of every event: its segment times the number of bands, plus its score band."""
    band = sum((score >= edge * threshold).astype(np.int64) for edge in edges)
    return segment.astype(np.int64) * len(BANDS) + band


def part_name(part: int, segments: list[str]) -> str:
    """Readable name of a part, for example `udp/dns, passed clearly`."""
    return f"{segments[part // len(BANDS)]}, {BANDS[part % len(BANDS)]}"


# ============= Review =============


def own_reason(result: Mapping[str, Any]) -> str | None:
    """
    Why an event goes to review for itself, whatever its part is.

    Parameters
    ----------
    result : mapping
        What the serving router says about the event.

    Returns
    -------
    reason : str or None
        The reason of the unknown-attack detector, or `NEAR_THRESHOLD`. None for an event that is
        neither, and for an alarm, which somebody looks at anyway.
    """
    if result["decision"]:
        return None
    limit = result.get("review_threshold")
    near = limit is not None and result["score"] >= limit
    return result.get("unusual") or (NEAR_THRESHOLD if near else None)


def _within_cap(wanted: np.ndarray, cap: float, events: int, reviews: int) -> np.ndarray:
    """The wanted events that can be taken one by one with at most `cap` of the events so far."""
    position = np.flatnonzero(wanted)
    rank = np.arange(1, len(position) + 1)
    quota = np.maximum(np.floor(cap * (events + position + 1) + 1e-9) - reviews, 0)
    # number taken up to each wanted event: it grows by one unless the quota is used up
    taken = np.minimum(rank, rank + np.minimum.accumulate(quota - rank))
    out = np.zeros(len(wanted), dtype=bool)
    out[position[np.diff(taken, prepend=0) > 0]] = True
    return out


def select_for_review(
    part: np.ndarray,
    left: Mapping[int, int | None],
    cap: float,
    events: int = 0,
    reviews: int = 0,
    single: np.ndarray | None = None,
) -> np.ndarray:
    """
    Which events of a day go to review, in stream order.

    Parameters
    ----------
    part : np.ndarray
        Part of the next events of the day, shape (n,).
    left : mapping
        Every held part with the number of its events that may still go to review, None without a
        limit of its own.
    cap : float
        Largest share of the day's events so far that may be reviewed, at any moment.
    events, reviews : int
        Events and reviews of the day before these.
    single : np.ndarray or None
        Events with a reason of their own, see `own_reason`, boolean, shape (n,). They go to review
        whatever their part is, under the same cap and first come, first served.

    Returns
    -------
    review : np.ndarray
        Boolean mask, shape (n,). The replay passes a whole day, the scoring consumer one batch at a
        time; both give the same reviews.
    """
    if single is None:
        single = np.zeros(len(part), dtype=bool)
    held = np.isin(part, list(left))
    while True:
        review = _within_cap(held | single, cap, events, reviews)
        complete = True
        for number, limit in left.items():
            own = np.flatnonzero(review & held & (part == number))
            if limit is not None and len(own) > max(limit, 0):
                # the hold does not want events past its limit, which leaves room for others
                first_over = own[max(limit, 0)]
                held[first_over:] &= part[first_over:] != number
                complete = False
        if complete:
            return review


def sent_by_holds(
    part: np.ndarray, review: np.ndarray, left: Mapping[int, int | None]
) -> np.ndarray:
    """
    Which of these reviews a hold asked for; the others have a reason of their own.

    A hold comes first: up to its own limit, every review of a held part belongs to it.
    """
    held = np.zeros(len(part), dtype=bool)
    for number, limit in left.items():
        own = np.flatnonzero(review & (part == number))
        held[own if limit is None else own[: max(limit, 0)]] = True
    return held
