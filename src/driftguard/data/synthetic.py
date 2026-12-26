"""Synthetic flows with the dataset schema, for CI integration tests and short runs only."""

import numpy as np
import pandas as pd

from driftguard.common.clock import DAY_MS
from driftguard.data.ids import make_event_ids
from driftguard.data.registry import dataset_config, feature_names, feature_specs
from driftguard.data.schemas import DATASETS_WITH_IPS
from driftguard.recovery.questions import Questions

# ============= Constants =============

SYNTHETIC_FILE = "synthetic.csv"
# what a break brings: normal traffic of this protocol (UDP), which nothing had before
NEW_PROTOCOL = 17.0
# what marks an attack that no classifier has seen: pauses within a flow, in microseconds
PAUSES = [f"{state}_{value}" for state in ("idle", "active") for value in ("mean", "std", "max")]
LONG_PAUSE = 1e7
UNKNOWN_FAMILY = "synthetic_unknown"
# the values of an attack are two to four times as high as normal ones; at this strength it looks
# like normal traffic again
WEAKEST = 0.25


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


def synthetic_strengths(
    event: pd.Series,
    strengths: np.ndarray,
    start_ms: int,
    step_ms: int,
    id_tag: str = "",
    o_unknown: bool = False,
) -> pd.DataFrame:
    """
    One attack at several strengths, from another host each time.

    For the demo and for tests, never for reported results.

    Parameters
    ----------
    event : pd.Series
        Row of `synthetic_flows` for a dataset that carries addresses and has a rule for groups.
    strengths : np.ndarray
        Factors from `WEAKEST` to 1 for all values of the event but its protocol and its port, shape
        (n,), n at most 256.
    start_ms, step_ms : int
        Event time of the first flow, and the time between two of them.
    id_tag : str
        See `synthetic_flows`.
    o_unknown : bool
        Turn the event into an attack of the kind of `synthetic_unknown`. Its pauses grow from usual
        ones at `WEAKEST` to `LONG_PAUSE` at 1.

    Returns
    -------
    frame : pd.DataFrame
        Same columns as `synthetic_flows`, one row per strength. Sizes are whole numbers.
    """
    dataset = event["dataset"]
    frame = pd.DataFrame([event] * len(strengths)).reset_index(drop=True)
    row_index = np.arange(len(strengths), dtype=np.int64)
    source = f"{dataset}-strengths{id_tag}"
    frame["event_id"] = make_event_ids(source, SYNTHETIC_FILE, row_index)
    frame["row_index"], frame["event_time"] = row_index, start_ms + row_index * step_ms
    frame["src_ip"] = [f"10.3.0.{i}" for i in row_index]
    names = [name for name in feature_names(dataset) if name not in ("protocol", "dst_port")]
    strengths = np.asarray(strengths)[:, None]
    frame[names] = (frame[names].to_numpy(np.float64) * strengths).astype("float32")
    if o_unknown:
        share = (strengths - WEAKEST) / (1 - WEAKEST)
        pauses = frame[PAUSES].to_numpy(np.float64) ** (1 - share) * LONG_PAUSE**share
        frame[PAUSES], frame["label_family"] = pauses.astype("float32"), UNKNOWN_FAMILY
    sizes = Questions(dataset_config(dataset)["reviews"]["groups"]).columns
    frame[sizes] = np.ceil(frame[sizes])
    return frame


def synthetic_burst(
    event: pd.Series, n_events: int, start_ms: int, step_ms: int, id_tag: str = "", seed: int = 0
) -> pd.DataFrame:
    """
    One attack again and again, from another host each time and to the same one.

    The sizes are whole numbers that vary by a few percent, but never so much that a copy is no
    longer near-identical to the event by the rule of its dataset. For the demo and for tests, never
    for reported results.

    Parameters
    ----------
    event : pd.Series
        Row of `synthetic_flows` for a dataset that carries addresses and has a rule for groups.
    n_events : int
        Number of copies, at most 65,536.
    start_ms, step_ms : int
        Event time of the first copy, and the time between two of them.
    id_tag, seed
        See `synthetic_flows`.

    Returns
    -------
    frame : pd.DataFrame
        Same columns as `synthetic_flows`.
    """
    frame = pd.DataFrame([event] * n_events).reset_index(drop=True)
    row_index = np.arange(n_events, dtype=np.int64)
    source = f"{event['dataset']}-burst{id_tag}"
    frame["event_id"] = make_event_ids(source, SYNTHETIC_FILE, row_index)
    frame["row_index"], frame["event_time"] = row_index, start_ms + row_index * step_ms
    frame["src_ip"] = [f"10.2.{i // 256}.{i % 256}" for i in range(n_events)]
    rule = Questions(dataset_config(event["dataset"])["reviews"]["groups"])
    sizes = frame[rule.columns].to_numpy(np.float64)
    varied = np.rint(sizes * np.random.default_rng(seed).uniform(0.95, 1.05, sizes.shape))
    alike = np.where(rule.ranges(varied) == rule.ranges(sizes), varied, sizes)
    frame[rule.columns] = alike.astype("float32")
    return frame


def synthetic_unknown(frame: pd.DataFrame, share: float = 0.3, seed: int = 0) -> pd.DataFrame:
    """
    The same flows with an attack of an unknown kind in their second half.

    Its events have pauses far longer than any normal flow and nothing in common with the attacks of
    `synthetic_flows`. For tests of the unknown-attack detector, never for reported results.

    Parameters
    ----------
    frame : pd.DataFrame
        Output of `synthetic_flows` for a dataset with flow pauses.
    share : float
        Share of the events of the second half that belong to the attack.
    seed : int
        Random seed.

    Returns
    -------
    frame : pd.DataFrame
        A copy in which these events have `label` 1 and `label_family` UNKNOWN_FAMILY.
    """
    chosen = np.random.default_rng(seed).random(len(frame)) < share
    chosen[: len(frame) // 2] = False
    changed = frame.copy()
    changed.loc[chosen, PAUSES] = np.float32(LONG_PAUSE)
    changed.loc[chosen, ["label", "label_family"]] = 1, UNKNOWN_FAMILY
    return changed
