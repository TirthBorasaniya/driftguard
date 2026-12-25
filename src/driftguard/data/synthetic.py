"""Synthetic flows with the dataset schema, for CI integration tests and short runs only."""

import numpy as np
import pandas as pd

from driftguard.common.clock import DAY_MS
from driftguard.data.ids import make_event_ids
from driftguard.data.registry import feature_names, feature_specs
from driftguard.data.schemas import DATASETS_WITH_IPS

# ============= Constants =============

SYNTHETIC_FILE = "synthetic.csv"
# what a break brings: normal traffic of this protocol (UDP), which nothing had before
NEW_PROTOCOL = 17.0


# ============= Generation =============


def _within_limits(values: np.ndarray, dataset: str) -> np.ndarray:
    """Values cut at the physical limits of their feature; the consumer refuses anything outside."""
    specs = feature_specs(dataset)
    low = [-np.inf if spec.get("min") is None else spec["min"] for spec in specs]
    high = [np.inf if spec.get("max") is None else spec["max"] for spec in specs]
    return np.clip(values, low, high)


def synthetic_flows(
    dataset: str,
    n_events: int,
    attack_rate: float = 0.05,
    seed: int = 42,
    start_time_ms: int = 1_499_083_200_000,
    step_ms: int = 5,
    id_tag: str = "",
) -> pd.DataFrame:
    """
    Generate synthetic flows that follow the dataset's flow schema.

    Benign features are log-normal; attack rows are shifted so a model can separate them. The
    output is never used for reported results; it exists so integration tests run without the
    real datasets.

    Parameters
    ----------
    dataset : str
        Dataset whose feature list and schema to mimic.
    n_events : int
        Number of rows.
    attack_rate : float
        Fraction of rows labeled 1.
    seed : int
        Random seed.
    start_time_ms : int
        Event time of the first row.
    step_ms : int
        Event-time spacing between rows.
    id_tag : str
        Extra namespace for event ids so repeated test runs do not collide on idempotency keys.

    Returns
    -------
    frame : pd.DataFrame
        Columns matching the adapter output: identifiers, `event_time`, IPs (when the dataset
        carries them), features (float32), `label`, `label_family`.
    """
    rng = np.random.default_rng(seed)
    names = feature_names(dataset)
    labels = (rng.random(n_events) < attack_rate).astype("int8")
    values = rng.lognormal(mean=1.0, sigma=1.0, size=(n_events, len(names)))
    values[labels == 1] *= rng.uniform(2.0, 4.0, size=(int(labels.sum()), 1))
    frame = pd.DataFrame(_within_limits(values, dataset).astype("float32"), columns=names)
    row_index = np.arange(n_events, dtype=np.int64)
    meta = pd.DataFrame(
        {
            "event_id": make_event_ids(f"{dataset}-synthetic{id_tag}", SYNTHETIC_FILE, row_index),
            "dataset": dataset,
            "source_file": SYNTHETIC_FILE,
            "row_index": row_index,
            "event_time": start_time_ms + row_index * step_ms,
            "label": labels,
            "label_family": np.where(labels == 1, "synthetic_attack", "BENIGN"),
        }
    )
    if dataset in DATASETS_WITH_IPS:
        hosts = rng.integers(0, 256, size=(n_events, 2))
        meta["src_ip"] = [f"10.0.{a}.{b}" for a, b in hosts]
        meta["dst_ip"] = [f"10.1.{b}.{a}" for a, b in hosts]
    return pd.concat([meta, frame], axis=1)


def synthetic_break(
    dataset: str,
    n_days: int,
    break_day: int,
    per_day: int,
    start_day_ms: int,
    attack_rate: float = 0.3,
    new_share: float = 0.6,
    seed: int = 42,
    id_tag: str = "",
) -> pd.DataFrame:
    """
    Days of synthetic flows with one break, for the demo and the tests of the live stack.

    From `break_day` on, part of the normal traffic arrives over a protocol that did not occur
    before and otherwise looks like the attacks. The model in service alarms on it; a model that has
    learned from it can tell it apart by the protocol. Never used for reported results.

    Parameters
    ----------
    dataset : str
        Dataset with a `protocol` feature.
    n_days, break_day : int
        Length of the stream, and the first day with the new traffic.
    per_day : int
        Events per day, evenly spaced.
    start_day_ms : int
        Start of the first day.
    attack_rate : float
        Share of attacks.
    new_share : float
        Share of the normal events that change with the break.
    seed, id_tag
        See `synthetic_flows`.

    Returns
    -------
    frame : pd.DataFrame
        Same columns as `synthetic_flows`.
    """
    frame = synthetic_flows(
        dataset,
        n_days * per_day,
        attack_rate,
        seed,
        start_time_ms=start_day_ms,
        step_ms=DAY_MS // per_day,
        id_tag=id_tag,
    )
    rng = np.random.default_rng(seed + 1)
    after = frame["event_time"] >= start_day_ms + break_day * DAY_MS
    new = (after & (frame["label"] == 0)).to_numpy() & (rng.random(len(frame)) < new_share)
    names = feature_names(dataset)
    scale = rng.uniform(2.0, 4.0, size=(int(new.sum()), 1))
    scaled = _within_limits(frame.loc[new, names].to_numpy() * scale, dataset)
    frame.loc[new, names] = scaled.astype("float32")
    frame.loc[new, "protocol"] = np.float32(NEW_PROTOCOL)
    return frame
