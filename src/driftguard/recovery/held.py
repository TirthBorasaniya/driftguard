"""Routing to review: held parts that the strategy publishes in Redis, and single events."""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import astuple, dataclass
from hashlib import blake2b

import numpy as np

from driftguard.common.clock import DAY_MS
from driftguard.data.registry import dataset_config
from driftguard.recovery.parts import HELD_PART, part_of, select_for_review, sent_by_holds
from driftguard.recovery.questions import Day, Group, Place, Questions

# ============= Constants =============

HELD_KEY = "dg:hold:{dataset}"
DAY_KEY = "dg:hold:{dataset}:day:{day}"
GROUP_KEY = "dg:hold:{dataset}:group:{digest}"
# stands for the part of an event that no hold can ask for
NO_PART = -1
# counters of a day and running groups are needed only while their events arrive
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


@dataclass(frozen=True)
class Scored:
    """
    A batch of scored events of one source in stream order, as parallel columns.

    `reason` says why an event would go to review for itself, see `parts.own_reason`. `inputs` holds
    the model inputs in the columns `names`. Where rules have said what happens to an event, `ruled`
    is set: it then goes to review for its `reason` only, and no hold can ask for it.
    """

    event_id: list[str]
    event_time: np.ndarray
    segment: np.ndarray
    score: np.ndarray
    threshold: np.ndarray
    decision: list[int]
    model_version: list[str]
    reason: list[str | None]
    inputs: np.ndarray
    names: list[str]
    ruled: np.ndarray | None = None


@dataclass(frozen=True)
class Review:
    """Why an event waits for a person, and where."""

    reason: str
    place: Place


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

    def route(self, batch: Scored) -> list[Review | None]:
        """Why and where each event waits, None where the model decides. Each asks for itself."""
        single = np.array([reason is not None for reason in batch.reason])
        columns = batch.event_time, batch.segment, batch.score, batch.threshold
        review, held = self.select(*columns, single, batch.ruled)
        rows = zip(batch.event_id, batch.reason, review, held, strict=True)
        return [
            Review(HELD_PART if by_hold else reason, Place(event_id)) if sent else None
            for event_id, reason, sent, by_hold in rows
        ]

    def select(
        self,
        event_time: np.ndarray,
        segment: np.ndarray,
        score: np.ndarray,
        threshold: np.ndarray,
        single: np.ndarray | None = None,
        ruled: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Which of these events go to review, in stream order.

        Parameters
        ----------
        event_time, segment, score, threshold : np.ndarray
            Scored events, shape (n,).
        single : np.ndarray or None
            Events with a reason of their own, see `parts.own_reason`.
        ruled : np.ndarray or None
            Events that no hold can ask for, because rules have decided about them.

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
            if ruled is not None:
                part[ruled[own]] = NO_PART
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
            _add_counts(pipe, key, added)
            pipe.execute()


class QuestionRouter:
    """
    The same for a source whose near-identical events form groups; its cap counts questions.

    The running groups and the counters of a day live in Redis. A batch is routed in an optimistic
    transaction: if another consumer changes the day or one of these groups meanwhile, the batch is
    routed again. So a group is opened once, and the day never has more questions than it may.

    Parameters
    ----------
    redis_client : redis.Redis
        Client with `decode_responses=True`.
    dataset : str
        Source of the events.
    questions : Questions
        Rule of the source.
    o_single : bool
        Whether events with a reason of their own go to review, as well as those of held parts.
    """

    def __init__(self, redis_client, dataset: str, questions: Questions, o_single: bool = True):
        self.redis = redis_client
        self.dataset = dataset
        self.questions = questions
        self.o_single = o_single

    def route(self, batch: Scored) -> list[Review | None]:
        """Why and where each event waits, None where the model decides."""
        saved = self.redis.get(HELD_KEY.format(dataset=self.dataset))
        plan = json.loads(saved) if saved else {"step_ms": 0, "left": {}, "edges": []}
        part = part_of(batch.segment, batch.score, batch.threshold, plan["edges"])
        if batch.ruled is not None:
            part[batch.ruled] = NO_PART
        part = part.tolist()
        out: list[Review | None] = [None] * len(batch.event_id)
        day = batch.event_time // DAY_MS
        for number in np.unique(day):
            own = np.flatnonzero(day == number).tolist()
            for i, review in self._route_day(int(number), own, part, batch, plan):
                out[i] = review
        return out

    def _alike(self, batch: Scored) -> list[str]:
        """What near-identical events share besides their reason, as text."""
        columns = [batch.names.index(name) for name in self.questions.columns]
        sizes = self.questions.ranges(batch.inputs[:, columns]).tolist()
        rows = zip(batch.model_version, batch.segment.tolist(), batch.decision, sizes, strict=True)
        return ["|".join(map(str, (*shared, *ranges))) for *shared, ranges in rows]

    def _route_day(
        self, number: int, own: list[int], part: list[int], batch: Scored, plan: dict
    ) -> list[tuple[int, Review]]:
        """Route the events of one day; returns those that wait, with their positions."""
        day_key = DAY_KEY.format(dataset=self.dataset, day=number)
        # a new publication knows the reviews before it, so its probes are counted from zero
        field = {int(p): f"sent:{plan['step_ms']}:{p}" for p in plan["left"]}
        possible = {}
        for i in own:
            single = batch.reason[i] if self.o_single else None
            reasons = [HELD_PART if part[i] in field else None, single]
            if any(reasons):
                possible[i] = [reason for reason in reasons if reason is not None]
        if not possible:
            with self.redis.pipeline(transaction=True) as pipe:
                _add_counts(pipe, day_key, {"events": len(own)})
                pipe.execute()
            return []
        alike = self._alike(batch)
        names = {
            (reason, alike[i]): self._group_key(reason, alike[i])
            for i, reasons in possible.items()
            for reason in reasons
        }

        def attempt(pipe) -> list[tuple[int, Review]]:
            """Read what Redis knows, place the events, and queue what has changed."""
            counts = pipe.hmget(day_key, "events", "questions", *field.values())
            events, asked, *sent = (int(count or 0) for count in counts)
            stored = zip(names, pipe.mget(list(names.values())), strict=True)
            groups = {key: Group(*json.loads(text)) for key, text in stored if text}
            day, by_hold = Day(events, asked), Counter(dict(zip(field, sent, strict=True)))
            waits = []
            for position, i in enumerate(own, 1):
                if i not in possible:
                    continue
                # a hold comes first, up to its own limit
                limit = plan["left"].get(str(part[i]), 0)
                o_hold = limit is None or by_hold[part[i]] < limit
                reason = possible[i][0 if o_hold else -1]
                if reason == HELD_PART and not o_hold:
                    continue
                key, at_ms = (reason, alike[i]), int(batch.event_time[i])
                place = self.questions.place(
                    key, batch.event_id[i], at_ms, events + position, day, groups
                )
                if place is not None:
                    by_hold[part[i]] += int(o_hold)
                    waits.append((i, Review(reason, place)))
            pipe.multi()
            held = {name: by_hold[p] - n for (p, name), n in zip(field.items(), sent, strict=True)}
            added = {"events": len(own), "questions": day.questions - asked, **held}
            _add_counts(pipe, day_key, added)
            for key, group in groups.items():
                pipe.set(names[key], json.dumps(astuple(group)), ex=DAY_TTL_S)
            return waits

        return self.redis.transaction(attempt, day_key, *names.values(), value_from_callable=True)

    def _group_key(self, reason: str, alike: str) -> str:
        digest = blake2b(f"{reason}|{alike}".encode(), digest_size=16).hexdigest()
        return GROUP_KEY.format(dataset=self.dataset, digest=digest)


def _add_counts(pipe, key: str, added: dict[str, int]) -> None:
    """Queue the increments of a day's counters."""
    for name, count in added.items():
        if count:
            pipe.hincrby(key, name, count)
    pipe.expire(key, DAY_TTL_S)


def _questions(dataset: str) -> Questions | None:
    """The rule of a source that groups near-identical events, None for the others."""
    groups = dataset_config(dataset)["reviews"].get("groups")
    return None if groups is None else Questions(groups)


def review_router(redis_client, dataset: str, cap: float | None) -> ReviewRouter | QuestionRouter:
    """
    The router of a source: with questions where its config groups near-identical events.

    `cap` is the cap of `ReviewRouter`; None sends only the events of held parts to review.
    """
    questions = _questions(dataset)
    if questions is None:
        return ReviewRouter(redis_client, dataset, cap)
    return QuestionRouter(redis_client, dataset, questions, o_single=cap is not None)


def day_so_far(redis_client, dataset: str, day: int, cap: float) -> tuple[int, int]:
    """
    Questions that were asked on a day, and for how many more it has room by now.

    `cap` is the cap of `ReviewRouter`, for a source in which every event asks for itself.
    """
    counts = redis_client.hgetall(DAY_KEY.format(dataset=dataset, day=day))
    events, questions = int(counts.get("events", 0)), _questions(dataset)
    if questions is None:
        asked, most = int(counts.get("reviews", 0)), int(cap * events + 1e-9)
    else:
        asked, most = int(counts.get("questions", 0)), questions.most(events)
    return asked, max(most - asked, 0)
