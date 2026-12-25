"""What happens around a break: errors, review load, named causes, and the first useful action."""

from typing import Any

import numpy as np

from driftguard.benchmark.holds import HoldRun
from driftguard.benchmark.replay import ReplayHost
from driftguard.common.clock import DAY_MS
from driftguard.recovery.controller import RECALIBRATE, RETRAIN
from driftguard.recovery.hold import HOLD, LABELS
from driftguard.recovery.parts import BANDS
from driftguard.recovery.quality import NORMAL

# ============= Constants =============

FOREVER = np.iinfo(np.int64).max


# ============= Errors =============


def errors_after(
    host: ReplayHost, at_ms: int, days: float, review: np.ndarray | None = None
) -> dict[str, float | int | None]:
    """
    Wrong decisions and review load in the days after a moment, as far as they were served.

    A reviewed event counts as right, because a person decides it, and as load. `review` replaces
    the host's own review mask.

    Returns
    -------
    errors : dict
        `false_alarms`, `missed`, and `reviews` as counts, their rates among normal events,
        attacks, and all events, and the number of events and of served days.
    """
    stream = host.stream
    start_ms = max(at_ms, stream.start_ms)
    end_ms = min(at_ms + days * DAY_MS, stream.event_time[-1] + 1)
    first, last = np.searchsorted(stream.event_time, [start_ms, end_ms])
    normal = stream.label[first:last] == NORMAL
    wrong = host.log.decision[first:last] == normal
    reviewed = (host.review if review is None else review)[first:last]
    wrong = wrong & ~reviewed
    counts = {
        "false_alarms": (int((wrong & normal).sum()), int(normal.sum())),
        "missed": (int((wrong & ~normal).sum()), int((~normal).sum())),
        "reviews": (int(reviewed.sum()), int(last - first)),
    }
    out: dict[str, float | int | None] = {name: part for name, (part, _) in counts.items()}
    out |= {f"{name}_rate": part / n if n else None for name, (part, n) in counts.items()}
    return {**out, "events": int(last - first), "days": max(end_ms - start_ms, 0) / DAY_MS}


# ============= First useful action =============


def useful_deployments(
    host: ReplayHost, days: int, fewer_errors: float, since_ms: int = 0, until_ms: int = FOREVER
) -> list[int]:
    """
    Times of the deployments from `since_ms` to `until_ms` that helped.

    A new model or threshold helped when, over the next `days` days or until the next one, it made
    at least `fewer_errors` fewer wrong decisions than the replaced one would have made.
    """
    stream, times = host.stream, []
    deployments = host.deployments
    ends = [later.at_ms for later in deployments[2:]] + [FOREVER]
    for before, after, end in zip(deployments, deployments[1:], ends, strict=False):
        if not since_ms <= after.at_ms < until_ms:
            continue
        span = [after.at_ms, min(after.at_ms + days * DAY_MS, end)]
        first, last = np.searchsorted(stream.event_time, span)
        if last <= first:
            continue
        attack = stream.label[first:last] != NORMAL
        kept = (before.model.predict(stream.x[first:last]) >= before.threshold) != attack
        made = (host.log.decision[first:last] == 1) != attack
        if made.sum() <= (1 - fewer_errors) * kept.sum() and kept.any():
            times.append(after.at_ms)
    return times


def useful_holds(run: HoldRun, error_rate: float) -> list[int]:
    """Start of every hold in which more than `error_rate` of the reviews found a wrong decision."""
    return [held.since_ms for held in run.held if held.o_useful(error_rate)]


def days_until(times: list[int], at_ms: int, end_ms: int) -> float | None:
    """Days from a moment to the first of these times before `end_ms`; None without one."""
    later = [time for time in times if at_ms <= time < end_ms]
    return (min(later) - at_ms) / DAY_MS if later else None


# ============= Named causes =============


def named_without_labels(run: HoldRun, segments: list[str], blame: float) -> list[tuple[int, str]]:
    """Time and segment of every clear explanation of the traffic mix."""
    return [(at, segments[s.cause]) for at, s in run.shifts if s.blame >= blame]


def named_by_policy(actions: list[dict[str, Any]]) -> list[tuple[int, str]]:
    """Time and segment that the policy blamed whenever it acted on a confirmed excursion."""
    named = []
    for action in actions:
        if action["kind"] in (RECALIBRATE, RETRAIN):
            explained = action["evidence"]["explanation"]
            past = max(
                action["evidence"]["past_limits"], key=lambda name: explained[name].get("change", 0)
            )
            segments = explained[past].get("segments", [])
            if segments:
                named.append((action["at_ms"], segments[0]["segment"]))
    return named


def named_by_holds(run: HoldRun, segments: list[str]) -> list[tuple[int, str]]:
    """Time and segment of every hold that labelled evidence started."""
    return [
        (event.at_ms, segments[event.part // len(BANDS)])
        for event in run.events
        if event.kind == HOLD and event.reason == LABELS
    ]
