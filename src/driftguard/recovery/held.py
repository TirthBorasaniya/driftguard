"""Held parts in Redis: the strategy publishes them, the scoring consumer routes by them."""

import json
from collections.abc import Mapping, Sequence

import numpy as np

from driftguard.common.clock import DAY_MS
from driftguard.recovery.parts import part_of, select_for_review

# ============= Constants =============

HELD_KEY = "dg:hold:{dataset}"
DAY_KEY = "dg:hold:{dataset}:day:{day}"
# counters of a day are needed only while its events arrive
DAY_TTL_S = 3 * 24 * 3600


# ============= Strategy side =============


def publish_held(
    redis_client,
    dataset: str,
    step_ms: int,
    left: Mapping[int, int | None],
    cap: float,
    edges: Sequence[float],
) -> None:
    """Replace the held parts; `left` is `SegmentHold.left()` at this step."""
    held = {
        "step_ms": int(step_ms),
        "left": {str(part): limit for part, limit in left.items()},
        "cap": float(cap),
        "edges": [float(edge) for edge in edges],
    }
    redis_client.set(HELD_KEY.format(dataset=dataset), json.dumps(held))


# ============= Consumer side =============


class ReviewRouter:
    """
    Marks the events of held parts for review while they are scored.

    The counters of a day live in Redis, so a restart or a second consumer keeps the daily cap. Two
    consumers that route at the same moment can go over it by one batch.

    Parameters
    ----------
    redis_client : redis.Redis
        Client with `decode_responses=True`.
    dataset : str
        Source of the events.
    """

    def __init__(self, redis_client, dataset: str):
        self.redis = redis_client
        self.dataset = dataset

    def select(
        self,
        event_time: np.ndarray,
        segment: np.ndarray,
        score: np.ndarray,
        threshold: np.ndarray,
    ) -> np.ndarray:
        """Which of these events go to review, in stream order, shape (n,)."""
        saved = self.redis.get(HELD_KEY.format(dataset=self.dataset))
        held = json.loads(saved) if saved else None
        review = np.zeros(len(event_time), dtype=bool)
        day = event_time // DAY_MS
        for number in np.unique(day):
            own = day == number
            key = DAY_KEY.format(dataset=self.dataset, day=int(number))
            if held is None or not held["left"]:
                self._count(key, {"events": int(own.sum())})
                continue
            part = part_of(segment[own], score[own], threshold[own], held["edges"])
            review[own] = self._route(key, part, held)
        return review

    def _route(self, key: str, part: np.ndarray, held: dict) -> np.ndarray:
        """Route one day's events and count them."""
        # a new publication knows the reviews before it, so its probes are counted from zero
        field = {int(p): f"sent:{held['step_ms']}:{p}" for p in held["left"]}
        counts = self.redis.hmget(key, "events", "reviews", *field.values())
        events, reviews, *sent = (int(count or 0) for count in counts)
        left = {}
        for number, count in zip(field, sent, strict=True):
            limit = held["left"][str(number)]
            left[number] = None if limit is None else limit - count
        review = select_for_review(part, left, held["cap"], events, reviews)
        added = {name: int((review & (part == number)).sum()) for number, name in field.items()}
        self._count(key, {"events": len(part), "reviews": int(review.sum()), **added})
        return review

    def _count(self, key: str, added: dict[str, int]) -> None:
        with self.redis.pipeline(transaction=True) as pipe:
            for name, count in added.items():
                if count:
                    pipe.hincrby(key, name, count)
            pipe.expire(key, DAY_TTL_S)
            pipe.execute()
