"""Behavioral features of a whole dataset: a replay through Redis, or exact counts without it."""

import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from driftguard.common.config import load_config
from driftguard.common.settings import get_settings
from driftguard.streamfeatures.hll import bucket_of
from driftguard.streamfeatures.keys import HostKeyer
from driftguard.streamfeatures.windows import BEHAVIOR_FEATURES, StreamFeatureComputer

# ============= Order =============


def _stream_order(frame: pd.DataFrame) -> np.ndarray:
    """Positions in the order in which the consumer handles the events: by time, then by id."""
    return np.lexsort((frame["event_id"].astype(str).to_numpy(), frame["event_time"].to_numpy()))


def _with_features(frame: pd.DataFrame, values: np.ndarray) -> pd.DataFrame:
    """The frame with the behavioral features as additional columns."""
    enriched = frame.copy()
    for j, name in enumerate(BEHAVIOR_FEATURES):
        enriched[name] = values[:, j]
    return enriched


# ============= Replay =============


def replay_features(
    frame: pd.DataFrame, computer: StreamFeatureComputer, batch_size: int
) -> pd.DataFrame:
    """
    Compute behavioral features for a frame in event-time order with consumer-sized batches.

    Parameters
    ----------
    frame : pd.DataFrame
        Adapter rows with `event_id`, `event_time`, `src_ip`, `dst_ip`, and source fields.
    computer : StreamFeatureComputer
        Computer with fresh state.
    batch_size : int
        Rows per batch (the consumer's poll size).

    Returns
    -------
    enriched : pd.DataFrame
        The input rows (original order) with BEHAVIOR_FEATURES columns (float32) added.
    """
    order = _stream_order(frame)
    needed = [
        "event_id",
        "event_time",
        "src_ip",
        "dst_ip",
        computer.port_field,
        computer.bytes_field,
        computer.syn_field,
    ]
    records = frame.iloc[order][needed].to_dict("records")
    values = np.empty((len(frame), len(BEHAVIOR_FEATURES)), dtype=np.float32)
    for start in range(0, len(records), batch_size):
        batch = computer.compute(records[start : start + batch_size])
        values[order[start : start + len(batch)]] = [
            [row[name] for name in BEHAVIOR_FEATURES] for row in batch
        ]
    return _with_features(frame, values)


def redis_replay_features(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Replay against Redis under a private key prefix, then delete that state.

    Uses the same computer as the consumer. Features do not depend on batch boundaries, so the
    replayed values equal the served ones for an in-order stream.

    Parameters
    ----------
    frame : pd.DataFrame
        Adapter rows with ids, event time, IPs, and source fields.

    Returns
    -------
    enriched : pd.DataFrame
        The rows with the behavioral feature columns added.
    """
    from redis import Redis

    settings = get_settings()
    config = dict(load_config(settings.config_path("stream_features.yaml")).data)
    config["key_prefix"] = f"{config['key_prefix']}replay:{uuid.uuid4().hex}:"
    redis_client = Redis.from_url(settings.redis_url, decode_responses=True)
    computer = StreamFeatureComputer(
        redis_client, HostKeyer(settings.ip_hash_salt.get_secret_value()), config
    )
    try:
        return replay_features(frame, computer, int(config["replay_batch_size"]))
    finally:
        cursor = 0
        while True:
            cursor, keys = redis_client.scan(
                cursor=cursor, match=f"{config['key_prefix']}*", count=10_000
            )
            if keys:
                redis_client.delete(*keys)
            if cursor == 0:
                break


# ============= Without Redis =============


@dataclass(slots=True)
class _Bucket:
    """Flows of one source within one bucket of event time."""

    number: int
    ports: Counter = field(default_factory=Counter)
    hosts: Counter = field(default_factory=Counter)
    flows: int = 0
    fwd_bytes: float = 0.0
    syn: int = 0


@dataclass(slots=True)
class _Source:
    """Flows of one source within the windows that end at its newest one."""

    short: deque = field(default_factory=deque)
    long: deque = field(default_factory=deque)
    buckets: deque = field(default_factory=deque)
    total: _Bucket = field(default_factory=lambda: _Bucket(-1))

    def add(self, number: int, oldest: int, port: int, host: str, fwd: float, syn: int) -> None:
        """Count a flow in bucket `number` and drop the buckets before `oldest`."""
        while self.buckets and self.buckets[0].number < oldest:
            self._drop(self.buckets.popleft())
        if not self.buckets or self.buckets[-1].number != number:
            self.buckets.append(_Bucket(number))
        for part in (self.buckets[-1], self.total):
            part.ports[port] += 1
            part.hosts[host] += 1
            part.flows += 1
            part.fwd_bytes += fwd
            part.syn += syn

    def _drop(self, bucket: _Bucket) -> None:
        total = self.total
        for seen, gone in ((total.ports, bucket.ports), (total.hosts, bucket.hosts)):
            for key, count in gone.items():
                seen[key] -= count
                if not seen[key]:
                    del seen[key]
        total.flows -= bucket.flows
        total.fwd_bytes -= bucket.fwd_bytes
        total.syn -= bucket.syn


def _count(times: deque, now_ms: int, window_ms: int) -> int:
    """Add a moment and count those in (now - window, now]."""
    times.append(now_ms)
    while times[0] <= now_ms - window_ms:
        times.popleft()
    return len(times)


def exact_features(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """
    The features of `StreamFeatureComputer` without Redis, for evaluations.

    Windows, buckets, and the order of the events are the same. Unique ports and hosts are counted;
    Redis estimates them with a standard error of 0.81%.

    Parameters
    ----------
    frame : pd.DataFrame
        Adapter rows with `event_id`, `event_time`, `src_ip`, `dst_ip`, and the source fields.
    config : dict
        `configs/stream_features.yaml` content.

    Returns
    -------
    enriched : pd.DataFrame
        The input rows (original order) with BEHAVIOR_FEATURES columns (float32) added.
    """
    order, fields = _stream_order(frame), config["source_fields"]
    short_ms, long_ms = (int(config[f"{name}_window_s"]) * 1000 for name in ("short", "long"))
    bucket_s = int(config["bucket_s"])
    n_buckets = long_ms // (bucket_s * 1000)
    rows = zip(
        frame["event_time"].to_numpy(np.int64)[order].tolist(),
        frame["src_ip"].astype(str).to_numpy()[order].tolist(),
        frame["dst_ip"].astype(str).to_numpy()[order].tolist(),
        frame[fields["dst_port"]].to_numpy(np.int64)[order].tolist(),
        frame[fields["fwd_bytes"]].to_numpy(np.float64)[order].tolist(),
        (frame[fields["syn_count"]].to_numpy()[order] > 0).astype(int).tolist(),
        strict=True,
    )
    sources: dict[str, _Source] = {}
    targets: dict[str, deque] = {}
    values = np.empty((len(frame), len(BEHAVIOR_FEATURES)), dtype=np.float32)
    for position, (now_ms, src, dst, port, fwd, syn) in zip(order, rows, strict=True):
        source, number = sources.setdefault(src, _Source()), bucket_of(now_ms, bucket_s)
        source.add(number, number - n_buckets + 1, port, dst, fwd, syn)
        total = source.total
        values[position] = (
            _count(source.short, now_ms, short_ms),
            _count(source.long, now_ms, long_ms),
            _count(targets.setdefault(dst, deque()), now_ms, short_ms),
            len(total.ports),
            len(total.hosts),
            total.fwd_bytes / total.flows,
            total.syn / total.flows,
        )
    return _with_features(frame, values)
