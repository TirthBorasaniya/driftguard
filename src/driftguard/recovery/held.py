"""Routing to review: held parts that the strategy publishes in Redis, and single events."""

import json
from collections.abc import Mapping, Sequence

import numpy as np

from driftguard.common.clock import DAY_MS
from driftguard.recovery.parts import part_of, select_for_review, sent_by_holds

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
    Marks events for review while they are scored: those of held parts, and single ones that are
    unusual or near the threshold.

    Both share one daily cap. The counters of a day live in Redis, so a restart or a second consumer
    keeps it. Two consumers that route at the same moment can go over it by one batch.

    Parameters
    ----------
    redis_client : redis.Redis
        Client with `decode_responses=True`.
    dataset : str
        Source of the events.
    cap : float or None
        Largest share of a day's events that may go to review before the strategy has published its
        own value. None sends no single event to review.
    """

    def __init__(self, redis_client, dataset: str, cap: float | None = None):
        self.redis = redis_client
        self.dataset = dataset
        self.cap = cap

    def select(
        self,
        event_time: np.ndarray,
        segment: np.ndarray,
        score: np.ndarray,
        threshold: np.ndarray,
        single: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Which of these events go to review, in stream order.

        Parameters
        ----------
        event_time, segment, score, threshold : np.ndarray
            Scored events, shape (n,).
        single : np.ndarray or None
            Events with a reason of their own, see `parts.own_reason`.

        Returns
        -------
        review, held : tuple of np.ndarray
            Events that go to review, and those among them that a hold asked for.
        """
        saved = self.redis.get(HELD_KEY.format(dataset=self.dataset))
        known = {"step_ms": 0, "left": {}, "cap": self.cap, "edges": []}
        plan = json.loads(saved) if saved else known
        if single is None or self.cap is None:
            single = np.zeros(len(event_time), dtype=bool)
        review, held = np.zeros((2, len(event_time)), dtype=bool)
        day = event_time // DAY_MS
        for number in np.unique(day):
            own = day == number
            key = DAY_KEY.format(dataset=self.dataset, day=int(number))
            if not plan["left"] and not single[own].any():
                self._count(key, {"events": int(own.sum())})
                continue
            part = part_of(segment[own], score[own], threshold[own], plan["edges"])
            review[own], held[own] = self._route(key, part, plan, single[own])
        return review, held

    def _route(
        self, key: str, part: np.ndarray, plan: dict, single: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Route one day's events and count them."""
        # a new publication knows the reviews before it, so its probes are counted from zero
        field = {int(p): f"sent:{plan['step_ms']}:{p}" for p in plan["left"]}
        counts = self.redis.hmget(key, "events", "reviews", *field.values())
        events, reviews, *sent = (int(count or 0) for count in counts)
        left = {}
        for number, count in zip(field, sent, strict=True):
            limit = plan["left"][str(number)]
            left[number] = None if limit is None else limit - count
        review = select_for_review(part, left, plan["cap"], events, reviews, single)
        held = sent_by_holds(part, review, left)
        added = {name: int((held & (part == number)).sum()) for number, name in field.items()}
        self._count(key, {"events": len(part), "reviews": int(review.sum()), **added})
        return review, held

    def _count(self, key: str, added: dict[str, int]) -> None:
        with self.redis.pipeline(transaction=True) as pipe:
            for name, count in added.items():
                if count:
                    pipe.hincrby(key, name, count)
            pipe.expire(key, DAY_TTL_S)
            pipe.execute()
