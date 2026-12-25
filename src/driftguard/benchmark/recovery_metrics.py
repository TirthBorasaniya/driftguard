"""E6 metrics: monthly ranking quality, recovery after a break, and paired bootstrap intervals."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from driftguard.benchmark.replay import ReplayHost, Stream
from driftguard.recovery.model import DAY_MS
from driftguard.recovery.quality import NORMAL, recall_at_budget

# ============= Constants =============

# score cut points per class, and around the false-alarm budget, when resampling
LEVELS, BUDGET_LEVELS = 400, 200
# monthly values that arms are compared on: two of the ranking, two of the served decisions
COMPARED = ("roc_auc", "recall_at_budget", "false_alarm_rate", "recall")


# ============= Events by serving model =============


def split_by_model(host: ReplayHost, first: int, last: int, min_rows: int) -> list[np.ndarray]:
    """
    Positions first..last grouped by the model that served them.

    Scores of different models are not comparable, so quality is measured within each group and then
    averaged. A group with fewer than `min_rows` events of a class is left out: at a 1% budget its
    recall would rest on no false alarm at all.
    """
    served, label = host.log.model[first:last], host.stream.label[first:last]
    groups = [first + np.flatnonzero(served == model) for model in np.unique(served)]
    return [
        keys for keys in groups if min(np.bincount(label[keys - first], minlength=2)) >= min_rows
    ]


def quality(
    host: ReplayHost, first: int, last: int, budget: float, min_rows: int
) -> dict[str, Any]:
    """
    Quality of the served scores and decisions at positions first..last.

    Returns
    -------
    quality : dict
        Counts, attack share, ROC-AUC (groups weighted by pairs), recall at the budget with the
        threshold set on the same events and AUPRC (weighted by attacks), the false alarms, their
        rate, and the recall of the served decisions, the reviews, and the share of events left
        out. A reviewed event is neither a false alarm nor missed. Ranking values are None when
        every group is too small.
    """
    label, log = host.stream.label, host.log
    normal = label[first:last] == NORMAL
    review = host.review[first:last]
    # what happens in the end: a reviewed event is decided rightly by a person
    decision = np.where(review, ~normal, log.decision[first:last] == 1)
    groups = split_by_model(host, first, last, min_rows)
    out = {
        "normal": int(normal.sum()),
        "attack": int((~normal).sum()),
        "attack_share": float((~normal).mean()) if last > first else None,
        "models": len(np.unique(log.model[first:last])),
        "left_out": 1.0 - sum(len(keys) for keys in groups) / max(last - first, 1),
        "false_alarms": int(decision[normal].sum()),
        "reviews": int(review.sum()),
        "false_alarm_rate": float(decision[normal].mean()) if normal.any() else None,
        "recall": float(decision[~normal].mean()) if (~normal).any() else None,
        "roc_auc": None,
        "recall_at_budget": None,
        "auprc": None,
    }
    if groups:
        attacks = np.array([int(label[keys].sum()) for keys in groups])
        pairs = attacks * np.array([len(keys) for keys in groups] - attacks)
        scored = [(label[keys], log.score[keys]) for keys in groups]
        auc = [roc_auc_score(y, s) for y, s in scored]
        out["roc_auc"] = float(np.average(auc, weights=pairs))
        recall = [recall_at_budget(y, s, budget) for y, s in scored]
        out["recall_at_budget"] = float(np.average(recall, weights=attacks))
        auprc = [average_precision_score(y, s) for y, s in scored]
        out["auprc"] = float(np.average(auprc, weights=attacks))
    return out


def months(stream: Stream, years: list[int]) -> list[tuple[str, int, int]]:
    """Name and position range of every month of these years that has served events."""
    out = []
    first_month = np.datetime64(f"{min(years)}-01", "M")
    for month in first_month + np.arange(12 * (max(years) - min(years) + 1)):
        bounds = np.array([month, month + 1]).astype("datetime64[ms]").astype(np.int64)
        first, last = np.searchsorted(stream.event_time, bounds)
        if last > max(first, stream.start):
            out.append((str(month), int(max(first, stream.start)), int(last)))
    return out


# ============= Bootstrap =============


def day_draws(
    n_days: int, block_days: int, n_resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """
    How often each day appears in every resample, float32, shape (n_resamples, n_days).

    Days are drawn in circular blocks of consecutive days, because attack campaigns span days.
    """
    n_blocks = -(-n_days // block_days)
    starts = rng.integers(0, n_days, size=(n_resamples, n_blocks, 1))
    picked = ((starts + np.arange(block_days)) % n_days).reshape(n_resamples, -1)[:, :n_days]
    row = np.arange(n_resamples)[:, None] * n_days
    counts = np.bincount((row + picked).ravel(), minlength=n_resamples * n_days)
    return counts.reshape(n_resamples, n_days).astype(np.float32)


def resampled_quality(
    label: np.ndarray, score: np.ndarray, day: np.ndarray, draws: np.ndarray, budget: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Ranking counts of one model's events for every resample of days.

    Scores are grouped into levels at quantiles of each class, with extra levels around the budget,
    so a resample is a weighted sum of daily histograms.

    Returns
    -------
    wins, pairs, caught, attacks : np.ndarray
        Attack-normal pairs ranked correctly (ties count half), all pairs, attacks above the
        budget threshold, and all attacks, shape (n_resamples,) each.
    """
    normal, attack = score[label == NORMAL], score[label != NORMAL]
    share = np.linspace(0, 1, LEVELS + 1)
    tail = 1 - np.linspace(0, min(4 * budget, 1), BUDGET_LEVELS + 1)
    cuts = [
        np.quantile(values, at, method="higher")
        for values, at in ((normal, share), (attack, share), (normal, tail))
    ]
    levels = np.unique(np.concatenate(cuts))
    cell = day * len(levels) + np.searchsorted(levels, score)
    size = draws.shape[1] * len(levels)
    n_by_level, m_by_level = (
        draws
        @ np.bincount(cell[own], minlength=size)
        .reshape(draws.shape[1], len(levels))
        .astype(np.float32)
        for own in (label == NORMAL, label != NORMAL)
    )
    n, m = n_by_level.sum(axis=1), m_by_level.sum(axis=1)
    at_or_above = np.cumsum(n_by_level[:, ::-1], axis=1)[:, ::-1]
    wins = (m_by_level * (n[:, None] - at_or_above + 0.5 * n_by_level)).sum(axis=1)
    # an attack is caught when it lies above the highest level whose normal rows break the budget
    allowed = np.floor(budget * n + 1e-6)[:, None]
    caught = np.where(at_or_above <= allowed, m_by_level, 0.0).sum(axis=1)
    return wins, n * m, caught, m


# ============= Results of one run =============


@dataclass
class ArmRun:
    """Metrics of one arm with one seed over one period."""

    arm: str
    seed: int
    months: list[dict[str, Any]]
    # resampled monthly values by name: one row per resample, one column per month
    draws: dict[str, np.ndarray] = field(repr=False)
    model_changes: int = 0
    threshold_resets: int = 0
    trainings: int = 0
    labels_used: int = 0
    # what happened around each break, by its date
    breaks: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def false_alarms(self) -> int:
        """Normal events that raised an alarm."""
        return sum(month["false_alarms"] for month in self.months)

    @property
    def reviews(self) -> int:
        """Events that went to review."""
        return sum(month["reviews"] for month in self.months)

    def mean(self, name: str) -> float:
        """Mean of a monthly value over the months that have it."""
        return float(np.mean([m[name] for m in self.months if m[name] is not None]))

    def below(self, name: str, target: float) -> int:
        """Months whose value is below the target."""
        return sum(m[name] is not None and m[name] < target for m in self.months)


def measure(
    host: ReplayHost, arm: str, seed: int, years: list[int], budget: float, metrics: dict[str, Any]
) -> ArmRun:
    """
    Metrics of a finished replay over some of its years.

    Parameters
    ----------
    host : ReplayHost
        Host after the replay.
    arm, seed : str, int
        Identify the run.
    years : list of int
        Period to measure.
    budget : float
        False-alarm budget.
    metrics : dict
        `metrics` block of the evaluation config.
    """
    stream, log = host.stream, host.log
    boot, min_rows = metrics["bootstrap"], int(metrics["min_rows_per_class"])
    rows: list[dict[str, Any]] = []
    values: dict[str, list[np.ndarray]] = {name: [] for name in COMPARED}
    spans = months(stream, years)
    for name, first, last in spans:
        rows.append({"month": name, **quality(host, first, last, budget, min_rows)})
        days, day = np.unique(stream.event_time[first:last] // DAY_MS, return_inverse=True)
        # the draws depend on the month alone, so every arm and seed sees the same days
        rng = np.random.default_rng([int(boot["seed"]), int(days[0])])
        draws = day_draws(len(days), int(boot["block_days"]), int(boot["resamples"]), rng)
        ranked = np.zeros((4, len(draws)))
        for keys in split_by_model(host, first, last, min_rows):
            ranked += resampled_quality(
                stream.label[keys], log.score[keys], day[keys - first], draws, budget
            )
        attack = stream.label[first:last] != NORMAL
        alarm = np.where(host.review[first:last], attack, log.decision[first:last] == 1)
        served = [
            draws @ np.bincount(day[own], minlength=len(days))
            for own in (~attack & alarm, ~attack, attack & alarm, attack)
        ]
        with np.errstate(invalid="ignore"):
            for name, (part, whole) in zip(
                COMPARED, (ranked[:2], ranked[2:], served[:2], served[2:]), strict=True
            ):
                values[name].append(part / whole)
    start_ms = int(stream.event_time[spans[0][1]]) // DAY_MS * DAY_MS
    end_ms = int(stream.event_time[spans[-1][2] - 1])
    changes = [
        old.version != new.version
        for old, new in zip(host.deployments, host.deployments[1:], strict=False)
        if start_ms <= new.at_ms <= end_ms
    ]
    return ArmRun(
        arm=arm,
        seed=seed,
        months=rows,
        draws={name: np.column_stack(columns) for name, columns in values.items()},
        model_changes=sum(changes),
        threshold_resets=len(changes) - sum(changes),
        trainings=sum(start_ms <= at <= end_ms for at in host.trained_at),
        labels_used=int(host.used[spans[0][1] : spans[-1][2]].sum()),
    )


# ============= Breaks =============


def break_day(stream: Stream, month: str, before_days: int, after_days: int) -> int:
    """
    First day of a month on which normal traffic has clearly changed its mix, in epoch ms.

    For each day, the segment shares of normal events in the next `after_days` days are compared
    with those of the `before_days` days before it (total variation distance). The break is the
    first day whose distance reaches half of the month's largest. Days without normal events on one
    side are skipped. No model is involved, so the day is the same for every arm.
    """
    start = np.datetime64(month, "M")
    days = np.arange(start.astype("datetime64[D]"), (start + 1).astype("datetime64[D]"))
    days = days.astype("datetime64[ms]").astype(np.int64)
    distances = []
    for day in days:
        edges = day + np.array([-before_days, 0, after_days]) * DAY_MS
        bounds = np.searchsorted(stream.event_time, edges)
        before, after = (
            stream.segment[first:last][stream.label[first:last] == NORMAL]
            for first, last in zip(bounds, bounds[1:], strict=False)
        )
        if not len(before) or not len(after):
            distances.append(0.0)
            continue
        size = len(stream.segments)
        change = np.bincount(after, minlength=size) / len(after)
        change -= np.bincount(before, minlength=size) / len(before)
        distances.append(np.abs(change).sum() / 2)
    return int(days[np.argmax(np.array(distances) >= max(distances) / 2)])


def recovery_days(
    host: ReplayHost, break_ms: int, target: float, budget: float, metrics: dict[str, Any]
) -> int | None:
    """
    Days from a break until ROC-AUC over the next `window_days` days is at the target again.

    Zero means that quality never fell below it; None that it did not return within the horizon.
    """
    times, recovery = host.stream.event_time, metrics["recovery"]
    for days in range(int(recovery["horizon_days"])):
        start = break_ms + days * DAY_MS
        end = start + int(recovery["window_days"]) * DAY_MS
        first, last = np.searchsorted(times, [start, end])
        value = quality(host, first, last, budget, int(metrics["min_rows_per_class"]))["roc_auc"]
        if value is not None and value >= target:
            return days
    return None


# ============= Comparison =============


def compare(
    ours: list[ArmRun], theirs: list[ArmRun], name: str, seed: int, margin: float | None = None
) -> dict[str, Any]:
    """
    Difference of the mean monthly quality between two arms, with a 95% interval.

    The interval resamples blocks of days within each month, the same days for both arms, and the
    seeds. Months are fixed: the result describes this stream.

    Parameters
    ----------
    ours, theirs : list of ArmRun
        Runs of both arms with the same seeds in the same order.
    name : str
        One of `COMPARED`.
    seed : int
        Seed of the seed resampling.
    margin : float or None
        Loss that still counts as a tie. None for a rate of the served decisions, which is only
        higher or lower: whether that is good depends on the other rate.

    Returns
    -------
    comparison : dict
        Difference, interval, margin, and verdict. With a margin: `better` or `worse` when the
        interval lies above or below zero (`worse, within margin` when the loss stays above minus
        the margin), `tie` when it includes zero and stays above minus the margin, else `unclear`.
        Without one: `higher`, `lower`, or `no clear difference`.
    """
    by_seed = np.stack(
        [
            np.nanmean(a.draws[name] - b.draws[name], axis=1)
            for a, b in zip(ours, theirs, strict=True)
        ]
    )
    n_seeds, n_resamples = by_seed.shape
    picked = np.random.default_rng(seed).integers(0, n_seeds, size=(n_seeds, n_resamples))
    low, high = np.percentile(by_seed[picked, np.arange(n_resamples)].mean(axis=0), [2.5, 97.5])
    if margin is None:
        verdict = "higher" if low > 0 else "lower" if high < 0 else "no clear difference"
    elif low > 0:
        verdict = "better"
    elif high < 0:
        verdict = "worse, within margin" if low > -margin else "worse"
    else:
        verdict = "tie" if low > -margin else "unclear"
    pairs = [
        (x[name], y[name])
        for a, b in zip(ours, theirs, strict=True)
        for x, y in zip(a.months, b.months, strict=True)
        if x[name] is not None and y[name] is not None
    ]
    return {
        "difference": float(np.mean([x - y for x, y in pairs])),
        "low": float(low),
        "high": float(high),
        "margin": margin,
        "verdict": verdict,
    }
