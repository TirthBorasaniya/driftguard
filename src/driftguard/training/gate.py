"""Promotion gates on shadow traffic: paired bootstrap of PR-AUC, or of ranking and decisions."""

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import average_precision_score

# ============= Vectorized PR-AUC =============


def average_precision_rows(labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """
    Average precision for every row of a resample matrix, with tie handling, in NumPy.

    Matches `sklearn.metrics.average_precision_score`: rows are sorted by descending score,
    tied scores form one threshold, and AP = sum over thresholds of (R_k - R_{k-1}) * P_k.

    Parameters
    ----------
    labels : np.ndarray
        Binary labels, shape (n_resamples, n).
    scores : np.ndarray
        Scores, shape (n_resamples, n).

    Returns
    -------
    ap : np.ndarray
        Shape (n_resamples,); NaN for rows without positives.
    """
    order = np.argsort(-scores, axis=1, kind="stable")
    sorted_scores = np.take_along_axis(scores, order, axis=1)
    sorted_labels = np.take_along_axis(labels, order, axis=1).astype(np.float64)
    tp = np.cumsum(sorted_labels, axis=1)
    rank = np.arange(1, scores.shape[1] + 1, dtype=np.float64)
    precision = tp / rank
    # last position of each group of tied scores is where a threshold takes effect
    is_end = np.ones_like(sorted_scores, dtype=bool)
    is_end[:, :-1] = sorted_scores[:, :-1] != sorted_scores[:, 1:]
    tp_at_ends = np.where(is_end, tp, 0.0)
    previous_end_tp = np.zeros_like(tp)
    previous_end_tp[:, 1:] = np.maximum.accumulate(tp_at_ends, axis=1)[:, :-1]
    n_pos = tp[:, -1]
    with np.errstate(invalid="ignore", divide="ignore"):
        contribution = np.where(is_end, (tp - previous_end_tp) * precision, 0.0)
        ap = contribution.sum(axis=1) / n_pos
    return np.where(n_pos > 0, ap, np.nan)


# ============= Bootstrap gate =============


@dataclass
class GateDecision:
    """Outcome of the shadow gate with its evidence."""

    decision: str
    delta_pr_auc: float
    ci_low: float
    ci_high: float
    champion_pr_auc: float
    challenger_pr_auc: float
    n_events: int
    n_positive: int
    n_resamples: int
    n_valid_resamples: int
    margin: float

    def as_dict(self) -> dict:
        """Plain dict for logs and results."""
        return asdict(self)


def paired_bootstrap_delta(
    labels: np.ndarray,
    champion: np.ndarray,
    challenger: np.ndarray,
    n_resamples: int,
    seed: int,
    chunk: int = 250,
) -> np.ndarray:
    """
    Paired bootstrap of `pr_auc(challenger) - pr_auc(champion)`.

    Each resample draws event indices with replacement once and evaluates both models on the
    same indices. Work is done in chunks of resamples to bound memory.

    Parameters
    ----------
    labels : np.ndarray
        Binary labels of the shadow events.
    champion : np.ndarray
        Champion scores.
    challenger : np.ndarray
        Challenger scores.
    n_resamples : int
        Number of bootstrap resamples.
    seed : int
        Random seed.
    chunk : int
        Resamples evaluated per vectorized block.

    Returns
    -------
    deltas : np.ndarray
        Shape (n_resamples,); NaN where a resample has no positives.
    """
    labels, champion, challenger = (np.asarray(a) for a in (labels, champion, challenger))
    rng = np.random.default_rng(seed)
    n = len(labels)
    deltas = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, chunk):
        size = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(size, n))
        y = labels[idx]
        deltas[start : start + size] = average_precision_rows(
            y, challenger[idx]
        ) - average_precision_rows(y, champion[idx])
    return deltas


def shadow_gate(
    labels: np.ndarray,
    champion: np.ndarray,
    challenger: np.ndarray,
    margin: float = 0.01,
    n_resamples: int = 1000,
    seed: int = 7,
) -> GateDecision:
    """
    Decide promote-to-canary or decline on the shadow-scored, labeled events.

    Promote if `delta_pr_auc >= margin` and the 95% bootstrap interval's lower bound is above 0;
    otherwise decline.

    Parameters
    ----------
    labels : np.ndarray
        Binary labels of the shadow events.
    champion : np.ndarray
        Champion scores.
    challenger : np.ndarray
        Challenger scores.
    margin : float
        Minimum PR-AUC improvement to promote.
    n_resamples : int
        Number of bootstrap resamples.
    seed : int
        Random seed.

    Returns
    -------
    decision : GateDecision
        The decision with its PR-AUC difference, interval, and counts.
    """
    labels = np.asarray(labels).astype(int)
    if labels.sum() == 0:
        raise ValueError("shadow events contain no positives; the gate cannot compare PR-AUC")
    champ_ap = float(average_precision_rows(labels[None, :], np.asarray(champion)[None, :])[0])
    chal_ap = float(average_precision_rows(labels[None, :], np.asarray(challenger)[None, :])[0])
    delta = chal_ap - champ_ap
    deltas = paired_bootstrap_delta(labels, champion, challenger, n_resamples, seed)
    valid = deltas[~np.isnan(deltas)]
    low, high = (float(v) for v in np.percentile(valid, [2.5, 97.5]))
    decision = "promote" if delta >= margin and low > 0.0 else "decline"
    return GateDecision(
        decision,
        delta,
        low,
        high,
        champ_ap,
        chal_ap,
        len(labels),
        int(labels.sum()),
        n_resamples,
        len(valid),
        margin,
    )


# ============= Trial gate =============


@dataclass(frozen=True)
class Served:
    """
    What both models decide at the thresholds they serve with, for the events of a trial.

    `attack_share` is the share of attacks among all labelled events of the trial. The events that
    are compared are sampled per class, so their own mix says nothing about it.
    """

    old_alarm: np.ndarray
    new_alarm: np.ndarray
    attack_share: float


@dataclass
class TrialGate:
    """
    Comparison of two models on their ranking and on their decisions.

    The ranking is measured by ROC-AUC and by recall at a fixed false-alarm budget, whose threshold
    is set on the same events. The decisions are the ones at the thresholds that the models serve
    with. Their errors are weighed in two ways: per event, which is what an operator sees, and per
    class, which keeps the rarer class from being ignored. `verdict` is `better` when the new model
    gains on one measure and loses on none, `worse` when it loses on one, and `unclear` otherwise.
    PR-AUC is reported next to the attack share and never used.
    """

    verdict: str
    reason: str
    old_roc_auc: float
    new_roc_auc: float
    roc_auc_low: float
    roc_auc_high: float
    old_recall: float
    new_recall: float
    recall_low: float
    recall_high: float
    budget: float
    n_normal: int
    n_attack: int
    attack_share: float
    old_pr_auc: float
    new_pr_auc: float
    # share of normal events that alarm and of attacks that are missed, each model at its threshold
    old_false_alarms: float | None = None
    new_false_alarms: float | None = None
    old_missed: float | None = None
    new_missed: float | None = None
    # change of the share of wrong decisions, per event and as the mean over both classes
    per_event_low: float | None = None
    per_event_high: float | None = None
    per_class_low: float | None = None
    per_class_high: float | None = None

    def as_dict(self) -> dict:
        """Plain dict for logs and results."""
        return asdict(self)


def _resampled(
    normal: np.ndarray,
    attack: np.ndarray,
    w_normal: np.ndarray,
    w_attack: np.ndarray,
    budget: float,
) -> tuple[np.ndarray, np.ndarray]:
    """ROC-AUC and recall at the budget for every row of resampling weights."""
    wins = (attack[:, None] > normal[None, :]) + 0.5 * (attack[:, None] == normal[None, :])
    n, m = len(normal), len(attack)
    auc = ((w_attack @ wins.astype(np.float32)) * w_normal).sum(axis=1) / (n * m)
    order = np.argsort(-normal, kind="stable")
    alarms = np.cumsum(w_normal[:, order], axis=1)
    # the first normal score that would break the budget; an alarm must score above it
    limit = normal[order][np.argmax(alarms > np.floor(budget * n + 1e-9), axis=1)]
    recall = (w_attack * (attack[None, :] > limit[:, None])).sum(axis=1) / m
    return auc, recall


def _served_change(
    served: Served, is_attack: np.ndarray, w_normal: np.ndarray, w_attack: np.ndarray
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Error rates of both models, and the change per event and per class for every resample."""
    rates: dict[str, float] = {}
    change = []
    for name, own, weights in (
        ("false_alarms", ~is_attack, w_normal),
        ("missed", is_attack, w_attack),
    ):
        old, new = (
            (np.asarray(alarm, dtype=bool)[own] == (name == "false_alarms")).astype(np.float32)
            for alarm in (served.old_alarm, served.new_alarm)
        )
        rates |= {f"old_{name}": float(old.mean()), f"new_{name}": float(new.mean())}
        change.append((weights @ (new - old)) / len(old))
    false_alarms, missed = change
    per_event = (1 - served.attack_share) * false_alarms + served.attack_share * missed
    return rates, per_event, (false_alarms + missed) / 2


def trial_gate(
    labels: np.ndarray,
    old: np.ndarray,
    new: np.ndarray,
    budget: float = 0.01,
    n_resamples: int = 1000,
    seed: int = 7,
    confidence: float = 0.95,
    served: Served | None = None,
) -> TrialGate:
    """
    Compare a candidate with the serving model on the same events.

    A gain or a loss means that the interval of the paired difference lies above or below zero.
    A ranking alone cannot tell whether the stored threshold of the candidate fits: a model can
    rank well and still miss most attacks at the threshold it would serve with (DECISIONS D-037).

    Parameters
    ----------
    labels : np.ndarray
        Binary labels of the events; both classes must be present.
    old, new : np.ndarray
        Scores of the serving model and of the candidate on the same events.
    budget : float
        False-alarm budget of the ranking measure; each model's threshold for it is set on the
        normal rows of these events.
    n_resamples, seed : int
        Paired bootstrap, resampled within each class.
    confidence : float
        Coverage of the intervals.
    served : Served or None
        Decisions at the thresholds in use; None compares the ranking only.

    Returns
    -------
    gate : TrialGate
    """
    labels = np.asarray(labels).astype(int)
    old, new = np.asarray(old, dtype=np.float64), np.asarray(new, dtype=np.float64)
    is_attack = labels == 1
    n, m = int((~is_attack).sum()), int(is_attack.sum())
    if not n or not m:
        raise ValueError("the trial gate needs normal and attack rows")
    rng = np.random.default_rng(seed)
    # the first row holds the observed sample, the others are resamples
    w_normal = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), n_resamples)])
    w_attack = np.vstack([np.ones(m), rng.multinomial(m, np.full(m, 1 / m), n_resamples)])
    weights = w_normal.astype(np.float32), w_attack.astype(np.float32)
    old_auc, old_recall = _resampled(old[~is_attack], old[is_attack], *weights, budget)
    new_auc, new_recall = _resampled(new[~is_attack], new[is_attack], *weights, budget)
    tails = [50 * (1 - confidence), 50 * (1 + confidence)]

    def interval(change: np.ndarray) -> tuple[float, float]:
        low, high = np.percentile(change[1:], tails)
        return float(low), float(high)

    roc_auc, recall = interval(new_auc - old_auc), interval(new_recall - old_recall)
    # gain (interval above zero) and loss (below) of each measure
    gains = {"ROC-AUC": roc_auc[0] > 0.0, "recall": recall[0] > 0.0}
    losses = {"ROC-AUC": roc_auc[1] < 0.0, "recall": recall[1] < 0.0}
    decisions: dict[str, float] = {}
    if served is not None:
        rates, *changes = _served_change(served, is_attack, *weights)
        per_event, per_class = (interval(change) for change in changes)
        decisions = {
            **rates,
            "per_event_low": per_event[0],
            "per_event_high": per_event[1],
            "per_class_low": per_class[0],
            "per_class_high": per_class[1],
        }
        losses["wrong decisions"] = per_event[0] > 0.0 or per_class[0] > 0.0
        gains["wrong decisions"] = per_event[1] < 0.0 or per_class[1] < 0.0
    better, worse = ([name for name, o_so in side.items() if o_so] for side in (gains, losses))
    if worse:
        verdict, reason = "worse", f"worse on {' and '.join(worse)}"
    elif better:
        verdict, reason = "better", f"better on {' and '.join(better)}"
    else:
        verdict, reason = "unclear", "no measured difference"
    return TrialGate(
        verdict=verdict,
        reason=reason,
        old_roc_auc=float(old_auc[0]),
        new_roc_auc=float(new_auc[0]),
        roc_auc_low=roc_auc[0],
        roc_auc_high=roc_auc[1],
        old_recall=float(old_recall[0]),
        new_recall=float(new_recall[0]),
        recall_low=recall[0],
        recall_high=recall[1],
        budget=budget,
        n_normal=n,
        n_attack=m,
        attack_share=served.attack_share if served else m / (n + m),
        old_pr_auc=float(average_precision_score(labels, old)),
        new_pr_auc=float(average_precision_score(labels, new)),
        **decisions,
    )
