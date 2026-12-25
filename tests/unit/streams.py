"""A small Kyoto-like stream and matching settings for the replay tests."""

import copy

import numpy as np

from driftguard.benchmark import recovery_eval as e6
from driftguard.data.kyoto import EventArrays
from driftguard.data.registry import dataset_config, feature_names
from driftguard.recovery.model import DAY_MS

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
