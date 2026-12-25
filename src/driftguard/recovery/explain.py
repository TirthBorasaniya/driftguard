"""Explain a change in an error rate by segment, split into a changed mix and a worse model."""

from typing import Any

import numpy as np

from driftguard.recovery.quality import ErrorTable

# ============= Constants =============

TOP_SEGMENTS = 5


# ============= Decomposition =============


def explain_change(
    before: ErrorTable, after: ErrorTable, names: list[str], top: int = TOP_SEGMENTS
) -> dict[str, Any]:
    """
    Attribute the change of one class's error rate to segments.

    The rate is `sum(share * segment rate)`, so its change splits exactly into two parts per
    segment. `mix` is the change of the segment's share at its average error rate; `model` is the
    change of its error rate at its average share. A segment without rows on one side takes its
    rate from the other side, which makes its whole effect a change of mix.

    Parameters
    ----------
    before, after : ErrorTable
        Errors of the same class in a healthy window and in the current one.
    names : list of str
        Segment names.
    top : int
        Segments listed, largest absolute effect first.

    Returns
    -------
    explanation : dict
        Rates before and after, their difference, its `mix` and `model` totals, and the top
        segments with shares, rates, and effects. Empty when a side has no rows.
    """
    n_before, n_after = before.rows.sum(), after.rows.sum()
    if not n_before or not n_after:
        return {}
    share_0, share_1 = before.rows / n_before, after.rows / n_after
    with np.errstate(invalid="ignore", divide="ignore"):
        rate_0, rate_1 = before.errors / before.rows, after.errors / after.rows
    rate_0 = np.where(before.rows > 0, rate_0, rate_1)
    rate_1 = np.where(after.rows > 0, rate_1, rate_0)
    present = (before.rows > 0) | (after.rows > 0)
    rate_0, rate_1 = np.where(present, rate_0, 0.0), np.where(present, rate_1, 0.0)
    mix = (share_1 - share_0) * (rate_0 + rate_1) / 2
    model = (rate_1 - rate_0) * (share_0 + share_1) / 2
    effect = mix + model
    order = [i for i in np.argsort(-np.abs(effect), kind="stable")[:top] if effect[i] != 0.0]
    return {
        "rate_before": before.rate.value,
        "rate_after": after.rate.value,
        "change": after.rate.value - before.rate.value,
        "from_mix": float(mix.sum()),
        "from_model": float(model.sum()),
        "segments": [
            {
                "segment": names[i],
                "effect": float(effect[i]),
                "share_before": float(share_0[i]),
                "share_after": float(share_1[i]),
                "rate_before": float(rate_0[i]),
                "rate_after": float(rate_1[i]),
            }
            for i in order
        ],
    }


def describe(explanation: dict[str, Any], what: str) -> str:
    """One sentence for a person, for example about `false alarms`."""
    if not explanation or not explanation["segments"]:
        return f"no segment explains the change in {what}"
    first = explanation["segments"][0]
    points = 100 * explanation["change"]
    return (
        f"{what} went from {explanation['rate_before']:.1%} to {explanation['rate_after']:.1%}; "
        f"{first['segment']} accounts for {100 * first['effect']:.0f} of {points:.0f} points "
        f"(share {first['share_before']:.0%} to {first['share_after']:.0%}, "
        f"rate {first['rate_before']:.0%} to {first['rate_after']:.0%})"
    )
