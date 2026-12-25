"""A small Kyoto-like stream and matching settings for the replay tests."""

import copy

import numpy as np

from driftguard.benchmark import recovery_eval as e6
from driftguard.common.clock import DAY_MS
from driftguard.data.kyoto import EventArrays
from driftguard.data.registry import dataset_config, feature_names

FEATURES = feature_names("kyoto")
TREES = {
    "n_estimators": 15,
    "num_leaves": 7,
    "min_child_samples": 5,
    "learning_rate": 0.2,
    "verbose": -1,
    "n_jobs": 1,
    "deterministic": True,
    "force_col_wise": True,
}


def day_ms(date):
    return int(np.datetime64(date, "ms").astype(np.int64))


def kyoto_like(first, last, per_day=240, break_date=None, seed=0):
    """
    A small Kyoto-like stream; from `break_date` on, mail stops and DNS looks like old attacks.
    """
    rng = np.random.default_rng(seed)
    days = np.arange(day_ms(first), day_ms(last), DAY_MS)
    n = len(days) * per_day
    time = np.sort(np.repeat(days, per_day) + rng.integers(0, DAY_MS, n))
    label = (rng.random(n) < 0.35).astype(np.int8)
    x = np.zeros((n, len(FEATURES)), dtype=np.float32)
    vocabulary = dataset_config("kyoto")["vocabularies"]
    x[:, FEATURES.index("protocol")] = vocabulary["protocol"].index("tcp")
    service = np.where(label == 1, "ssh", "smtp").astype(object)
    level = rng.normal(size=n) + 3 * label
    if break_date is not None:
        new = (time >= day_ms(break_date)) & (label == 0)
        service[new] = "dns"
        x[new, FEATURES.index("protocol")] = vocabulary["protocol"].index("udp")
        level[new] += 4
        x[time >= day_ms(break_date), FEATURES.index("same_srv_rate")] = 0.5
    codes = {name: i for i, name in enumerate(vocabulary["service"])}
    # the service is noisy, so that it does not give the label away
    noise = rng.random(n) < 0.2
    service[noise] = "other"
    x[:, FEATURES.index("service")] = [codes[name] for name in service]
    x[:, FEATURES.index("count")] = level
    x[:, FEATURES.index("dst_host_count")] = rng.normal(size=n)
    x[:, FEATURES.index("src_bytes_bin")] = np.where(service == "dns", 1 + label, 0)
    return EventArrays(FEATURES, x, label, time)


def new_dns_traffic(first, last, break_date, per_day=240, seed=0):
    """
    A stream that breaks as the real one did in August 2014.

    Until `break_date` DNS traffic is always an attack. Then normal DNS traffic appears that differs
    from these attacks in one feature. The second day is the busiest and brings a variety that
    differs in another feature, so a model knows it only if it learned from that day.
    """
    base = kyoto_like(first, last, per_day, seed=seed)
    rng = np.random.default_rng(seed + 1)
    vocabulary = dataset_config("kyoto")["vocabularies"]
    x, attack = base.x.copy(), base.label == 1
    moved = attack & (rng.random(len(attack)) < 0.8)
    x[moved, FEATURES.index("protocol")] = vocabulary["protocol"].index("udp")
    x[moved, FEATURES.index("service")] = vocabulary["service"].index("dns")
    days = np.arange(day_ms(break_date), day_ms(last), DAY_MS)
    count = np.where(np.arange(len(days)) == 1, 3 * per_day, per_day // 2)
    added = x[rng.choice(np.flatnonzero(moved), count.sum())]
    second = np.repeat(np.arange(len(days)) == 1, count)
    added[~second, FEATURES.index("dst_bytes_bin")] = 1
    added[second, FEATURES.index("duration_bin")] = 1
    time = np.repeat(days, count) + rng.integers(0, DAY_MS, count.sum())
    joined = [np.concatenate(pair) for pair in ((base.event_time, time), (x, added))]
    label = np.concatenate([base.label, np.zeros(len(time), np.int8)])
    order = np.argsort(joined[0], kind="stable")
    return EventArrays(FEATURES, joined[1][order], label[order], joined[0][order])


def shrink(evaluation):
    """Fit the configs to a stream of a few hundred events per day, whatever the tuning chose."""
    evaluation.live = copy.deepcopy(evaluation.live)
    evaluation.live["model"]["lightgbm"] = TREES
    evaluation.live["drift_policy"] |= {"month_close_after_events": 50, "min_labeled": 100}
    evaluation.live["drift_policy"] |= {"debounce_windows": 1, "cooldown_windows": 0}
    evaluation.live["rollout"] |= {"shadow_min_labeled": 300, "bootstrap_resamples": 100}
    evaluation.policy = e6.with_setting(
        evaluation.policy,
        {
            "limits": {"false_alarm_rate": 0.03, "recall_drop": 0.10},
            "wait": {"confirm_days": 3},
            "training": {"window_days": 90},
            "window": {"min_rows_per_class": 60},
            "gate": {"min_rows_per_class": 60, "resamples": 300},
        },
    )
    evaluation.hold = e6.with_setting(
        evaluation.hold, {"surge": {"factor": 5, "min_share": 0.02}, "evidence": {"blame": 0.7}}
    )
    return evaluation
