"""Replay a segment hold over the decisions of a finished run, day by day."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from driftguard.benchmark.replay import ReplayHost
from driftguard.common.clock import DAY_MS
from driftguard.recovery.hold import HOLD, RELEASE, SURGE, HoldEvent, SegmentHold, Shift
from driftguard.recovery.parts import part_of

# ============= Constants =============

NEAREST_THRESHOLD = "nearest_threshold"
REVIEWER_SEED = 5
NOTHING = np.zeros(0, dtype=np.int64)


# ============= Inputs =============


@dataclass(frozen=True)
class Day:
    """
    One served day as the hold sees it.

    Attributes
    ----------
    now_ms : int
        Start of the day.
    first, last : int
        Stream positions of its events.
    part, wrong : np.ndarray
        Part of every event, and True where the model's decision is wrong. `wrong` reaches the hold
        only for events that were reviewed.
    counts : np.ndarray
        Events per part.
    labelled : tuple of np.ndarray
        Event time, part, wrong, and weight of the sampled decisions whose label arrived since the
        day before.
    reference : np.ndarray or None
        Events per day and part before the day, when another model or threshold serves from it.
    """

    now_ms: int
    first: int
    last: int
    part: np.ndarray
    wrong: np.ndarray
    counts: np.ndarray
    labelled: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    reference: np.ndarray | None


def _reference(host: ReplayHost, number: int, config: dict[str, Any], n_parts: int) -> np.ndarray:
    """Events per day and part in the days before a deployment, scored by the deployed model."""
    stream, deployment = host.stream, host.deployments[number]
    start = deployment.at_ms - int(config["reference_days"]) * DAY_MS
    first, last = np.searchsorted(stream.event_time, [start, deployment.at_ms])
    score = deployment.model.predict(stream.x[first:last])
    part = part_of(stream.segment[first:last], score, deployment.threshold, config["band_edges"])
    day = (stream.event_time[first:last] - start) // DAY_MS
    days, index = np.unique(day, return_inverse=True)
    counts = np.bincount(index * n_parts + part, minlength=len(days) * n_parts)
    return counts.reshape(len(days), n_parts)


def hold_days(host: ReplayHost, config: dict[str, Any]) -> list[Day]:
    """
    Everything a hold needs from a finished replay, one entry per served day.

    A hold does not change the model, the threshold, or the time of a retraining, so replaying it
    afterwards gives the same result as running it beside the policy. The labelled rows are the
    ones that the policy read.
    """
    stream, log = host.stream, host.log
    n_parts = SegmentHold(config, len(stream.segments)).n_parts
    starts = np.array([deployment.at_ms for deployment in host.deployments])
    wrong = log.decision != stream.label
    part = np.zeros(len(stream.label), dtype=np.int64)
    days, first, before_ms = [], stream.start, stream.start_ms
    while first < len(stream.label):
        now_ms = int(stream.event_time[first]) // DAY_MS * DAY_MS
        last = int(np.searchsorted(stream.event_time, now_ms + DAY_MS))
        # a rollback and a new model can be deployed at the same moment; the later one serves
        number = int(np.searchsorted(starts, now_ms, side="right")) - 1
        threshold = host.deployments[number].threshold
        part[first:last] = part_of(
            stream.segment[first:last], log.score[first:last], threshold, config["band_edges"]
        )
        rows = host.read(before_ms, now_ms)
        days.append(
            Day(
                now_ms=now_ms,
                first=first,
                last=last,
                part=part[first:last],
                wrong=wrong[first:last],
                counts=np.bincount(part[first:last], minlength=n_parts),
                labelled=(
                    rows.event_time,
                    part[rows.keys],
                    wrong[rows.keys].astype(int),
                    rows.weight,
                ),
                reference=(
                    _reference(host, number, config, n_parts) if starts[number] == now_ms else None
                ),
            )
        )
        first, before_ms = last, now_ms
    return days


# ============= Replay =============


@dataclass(frozen=True)
class HoldRun:
    """
    What a hold did.

    Attributes
    ----------
    review : np.ndarray
        True for every stream position that went to review.
    mistaken : np.ndarray
        True where the reviewer of an event gave the wrong label.
    without_labels : np.ndarray
        True for the reviewed events of holds that a surge started, not labelled decisions.
    events : list of HoldEvent
        Starts, confirmations, and releases.
    shifts : list of tuple
        Time and content of every explanation without labels.
    held : list of Held
        Every hold with its result, also those that were still open at the end.
    """

    review: np.ndarray
    mistaken: np.ndarray
    without_labels: np.ndarray
    events: list[HoldEvent]
    shifts: list[tuple[int, Shift]]
    held: list["Held"]


@dataclass(frozen=True)
class Reviewers:
    """Share of wrong answers, and days until an answer is known."""

    error_rate: float = 0.0
    days: int = 1


@dataclass(frozen=True)
class Held:
    """Result of one hold: how many reviewers answered, and how many disagreed with the model."""

    since_ms: int
    part: int
    reviews: int
    wrong: int

    def o_useful(self, error_rate: float) -> bool:
        """True when more than `error_rate` of the reviews found a wrong decision."""
        return self.wrong > error_rate * self.reviews


def replay_hold(
    days: list[Day],
    config: dict[str, Any],
    n_segments: int,
    n_events: int,
    reviewers: Reviewers = Reviewers(),  # noqa: B008 - immutable
) -> HoldRun:
    """
    Run a hold over the days.

    Parameters
    ----------
    days : list of Day
        See `hold_days`.
    config : dict
        `configs/segment_hold.yaml` content.
    n_segments : int
        Number of segments of the source.
    n_events : int
        Length of the stream, for the review mask.
    reviewers : Reviewers
        How often answers are wrong and how long they take. The final decision on a reviewed event
        is the reviewer's, so a wrong answer is a wrong decision.
    """
    hold = SegmentHold(config, n_segments)
    review, without_labels = np.zeros(n_events, dtype=bool), np.zeros(n_events, dtype=bool)
    # drawn once per event, so that every setting meets the same reviewers
    mistaken = np.random.default_rng(REVIEWER_SEED).random(n_events) < reviewers.error_rate
    answers: list[tuple[int, np.ndarray, np.ndarray]] = []
    shifts = []
    for before, day in zip([None, *days], days, strict=False):
        if day.reference is not None:
            # answers about another model say nothing about this one
            hold.reset(day.now_ms, day.reference)
            answers = []
        elif before is not None:
            sent = review[before.first : before.last]
            disagrees = before.wrong[sent] ^ mistaken[before.first : before.last][sent]
            answers.append((before.now_ms + reviewers.days * DAY_MS, before.part[sent], disagrees))
            known = [answer for answer in answers if answer[0] <= day.now_ms]
            answers = [answer for answer in answers if answer[0] > day.now_ms]
            verdicts = (
                np.concatenate([part for _, part, _ in known] or [NOTHING]),
                np.concatenate([wrong for _, _, wrong in known] or [NOTHING]),
            )
            shift = hold.step(day.now_ms, before.counts, verdicts, day.labelled)
            if shift is not None:
                shifts.append((day.now_ms, shift))
        if hold.holds:
            sent = hold.route(day.part)
            review[day.first : day.last] = sent
            surged = [part for part, held in hold.holds.items() if held.reason == SURGE]
            without_labels[day.first : day.last] = sent & np.isin(day.part, surged)
    return HoldRun(review, review & mistaken, without_labels, hold.events, shifts, _results(hold))


def _results(hold: SegmentHold) -> list[Held]:
    """Every hold of a run in the order of its start."""
    started: dict[int, int] = {}
    held = []
    for event in hold.events:
        if event.kind == HOLD:
            started[event.part] = event.at_ms
        elif event.kind == RELEASE:
            counts = event.evidence["reviews"], event.evidence["wrong"]
            held.append(Held(started.pop(event.part), event.part, *counts))
    held += [Held(h.since_ms, h.part, len(h.wrong), sum(h.wrong)) for h in hold.holds.values()]
    return sorted(held, key=lambda item: item.since_ms)


# ============= Benefit =============


def review_days(days: list[Day], run: HoldRun) -> np.ndarray:
    """
    Per day: events, wrong decisions that reviews avoided, reviews, and all wrong decisions.

    A reviewer who is wrong about an event that the model decided rightly adds a wrong decision,
    which counts against the reviews.
    """
    rows = []
    for day in days:
        reviewed = run.review[day.first : day.last]
        mistaken = run.mistaken[day.first : day.last]
        avoided = (reviewed & day.wrong & ~mistaken).sum() - (mistaken & ~day.wrong).sum()
        rows.append((day.last - day.first, avoided, reviewed.sum(), day.wrong.sum()))
    return np.array(rows, dtype=np.float64)


def by_route(days: list[Day], run: HoldRun, first_ms: int = 0) -> dict[str, dict[str, int]]:
    """
    Reviews and the wrong decisions they avoided, by what started the hold.

    Parameters
    ----------
    days : list of Day
        See `hold_days`.
    run : HoldRun
        Result of `replay_hold` with reviewers who are always right.
    first_ms : int
        Days before this moment are left out.

    Returns
    -------
    routes : dict
        `without_labels` and `labels`, each with `reviews` and `avoided`.
    """
    out = {name: {"reviews": 0, "avoided": 0} for name in ("without_labels", "labels")}
    for day in days:
        if day.now_ms < first_ms:
            continue
        surged = run.without_labels[day.first : day.last]
        for name, sent in (
            ("without_labels", surged),
            ("labels", run.review[day.first : day.last] & ~surged),
        ):
            out[name]["reviews"] += int(sent.sum())
            out[name]["avoided"] += int((sent & day.wrong).sum())
    return out


def nearest_threshold_days(host: ReplayHost, days: list[Day], share: float) -> np.ndarray:
    """
    The same for a review of the least certain events, spread evenly over all days.

    Every day the given share of its events goes to review, those whose score is closest to the
    threshold in log-odds. This is the usual way to spend reviews without knowing about a break. It
    sees the whole day before it picks, which a live system could not.
    """
    starts = np.array([deployment.at_ms for deployment in host.deployments])
    rows, seen, spent = [], 0, 0
    for day in days:
        size = day.last - day.first
        seen += size
        count = int(share * seen) - spent
        spent += count
        number = int(np.searchsorted(starts, day.now_ms, side="right")) - 1
        distance = np.abs(
            _log_odds(host.log.score[day.first : day.last])
            - _log_odds(host.deployments[number].threshold)
        )
        picked = np.argsort(distance, kind="stable")[:count]
        rows.append((size, day.wrong[picked].sum(), len(picked), day.wrong.sum()))
    return np.array(rows, dtype=np.float64)


def sweep(
    host: ReplayHost,
    days: list[Day],
    hold_config: dict[str, Any],
    breaks: dict[str, Any],
    first_ms: int = 0,
    end_ms: int = np.iinfo(np.int64).max,
) -> dict[str, np.ndarray]:
    """
    `review_days` of every variant of the hold and of the baseline, for the days in a period.

    Parameters
    ----------
    host : ReplayHost
        Finished run.
    days : list of Day
        See `hold_days`; the hold always runs over all of them.
    hold_config : dict
        `configs/segment_hold.yaml` content.
    breaks : dict
        `configs/eval/e7.yaml` content: review caps, and reviewers to try.
    first_ms, end_ms : int
        Period to report.

    Returns
    -------
    sweep : dict
        One entry per cap (its value as text), per kind of reviewers, and `NEAREST_THRESHOLD`, which
        spends as many reviews in the period as the hold does at its own cap.
    """
    inside = np.array([first_ms <= day.now_ms < end_ms for day in days])
    size = len(host.stream.segments), len(host.stream.label)
    out = {}
    for cap in breaks["caps"]:
        run = replay_hold(days, {**hold_config, "cap": cap}, *size)
        out[str(cap)] = review_days(days, run)[inside]
    for name, reviewers in breaks["sensitivity"]["reviewers"].items():
        run = replay_hold(days, hold_config, *size, Reviewers(**reviewers))
        out[name] = review_days(days, run)[inside]
    events, _, reviews, _ = out[str(hold_config["cap"])].sum(axis=0)
    period = [day for day, o_in in zip(days, inside, strict=True) if o_in]
    out[NEAREST_THRESHOLD] = nearest_threshold_days(host, period, reviews / events)
    return out


def _log_odds(score: np.ndarray | float) -> np.ndarray:
    clipped = np.clip(score, 1e-9, 1 - 1e-9)
    return np.log(clipped / (1 - clipped))


def benefit(units: np.ndarray, reviews_per_error: float, draws: np.ndarray) -> dict[str, Any]:
    """
    Totals and the net benefit per 1,000 events, with a 95% interval.

    The net benefit counts the wrong decisions that reviews avoided and takes off the reviews at
    `reviews_per_error` reviews per wrong decision.

    Parameters
    ----------
    units : np.ndarray
        Row of `review_days` for each independent unit (a day or a scenario), shape (units, 4).
    reviews_per_error : float
        Reviews that cost as much as one wrong decision.
    draws : np.ndarray
        How often each unit appears in every resample, shape (resamples, units).
    """
    events, avoided, reviews, errors = units.sum(axis=0)
    resampled = draws @ units
    net = net_per_thousand(resampled, reviews_per_error)
    low, high = np.percentile(net, [2.5, 97.5])
    return {
        "events": float(events),
        "errors": float(errors),
        "errors_avoided": float(avoided),
        "reviews": float(reviews),
        "review_share": float(reviews / events),
        "review_yield": float(avoided / reviews) if reviews else None,
        "net_per_1000_events": float(net_per_thousand(units.sum(axis=0), reviews_per_error)),
        "low": float(low),
        "high": float(high),
    }


def net_per_thousand(totals: np.ndarray, reviews_per_error: float) -> np.ndarray:
    """Net benefit per 1,000 events from rows of `review_days` on the last axis."""
    return 1000 * (totals[..., 1] - totals[..., 2] / reviews_per_error) / totals[..., 0]


def benefits(
    sources: dict[str, tuple[dict[str, np.ndarray], np.ndarray]], breaks: dict[str, Any]
) -> dict[str, Any]:
    """
    Net benefit of every variant of the hold on each source, and whether the hold still helps.

    Parameters
    ----------
    sources : dict
        Per source: the units of every variant (see `sweep`), and the resampling draws.
    breaks : dict
        `configs/eval/e7.yaml` content: the price of a wrong decision, and other prices to try.

    Returns
    -------
    benefits : dict
        `variants`: variant to source to `benefit` at the main price. `still_helps`: kind of
        reviewers to price to the benefit per source and `helps`, which is True when the interval
        lies above zero on every source.
    """
    names = next(iter(sources.values()))[0]
    sensitivity = breaks["sensitivity"]

    def of(name: str, price: float) -> dict[str, dict[str, Any]]:
        return {
            source: benefit(units[name], price, draws) for source, (units, draws) in sources.items()
        }

    still_helps: dict[str, dict[str, Any]] = {}
    for reviewers in sensitivity["reviewers"]:
        still_helps[reviewers] = {}
        for price in sensitivity["reviews_per_error"]:
            by_source = of(reviewers, float(price))
            still_helps[reviewers][str(price)] = {
                **by_source,
                "helps": all(item["low"] > 0 for item in by_source.values()),
            }
    main = float(breaks["reviews_per_error"])
    variants = {name: of(name, main) for name in names if name not in sensitivity["reviewers"]}
    return {"variants": variants, "still_helps": still_helps}
