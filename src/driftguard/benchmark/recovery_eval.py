"""E6: the recovery policy against fixed schedules and the live policy on Kyoto 2006+."""

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import product
from typing import Any

import numpy as np

from driftguard.benchmark.arms import (
    DriftTriggeredArm,
    MonthlyArm,
    ScheduledArm,
    StaticArm,
)
from driftguard.benchmark.break_metrics import (
    days_until,
    errors_after,
    useful_deployments,
    useful_holds,
)
from driftguard.benchmark.holds import benefits, hold_days, replay_hold, sweep
from driftguard.benchmark.recovery_metrics import (
    COMPARED,
    ArmRun,
    break_day,
    compare,
    day_draws,
    measure,
    recovery_days,
)
from driftguard.benchmark.replay import ReplayHost, Stream, Trainer, replay
from driftguard.common.clock import DAY_MS
from driftguard.common.config import load_config
from driftguard.common.logging import get_logger
from driftguard.common.settings import REPO_ROOT
from driftguard.data.kyoto import EventArrays, load_arrays
from driftguard.data.registry import dataset_config
from driftguard.recovery.controller import Action, ErrorTriggered, RecoveryController
from driftguard.recovery.model import Model
from driftguard.recovery.segments import Segmenter

# ============= Constants =============

logger = get_logger("benchmark.e6")
RANKING = ("roc_auc", "recall_at_budget")
MONTHLY_VALUES = (*RANKING, "false_alarm_rate", "recall", "auprc", "attack_share", "left_out")
RUN_COUNTS = (
    "model_changes",
    "threshold_resets",
    "trainings",
    "labels_used",
    "false_alarms",
    "reviews",
)
# arms that share the windows, labels, trials, and rollback of the recovery policy
KEEPERS = {
    "monthly_gated": partial(ScheduledArm, months=1),
    "quarterly": partial(ScheduledArm, months=3),
    "error_triggered": ErrorTriggered,
    "policy": RecoveryController,
    # the segment hold is replayed on the finished run, because it never changes the strategy
    "policy_hold": RecoveryController,
    "error_triggered_hold": ErrorTriggered,
}


# ============= Settings =============


def grid(blocks: dict[str, dict[str, list]]) -> list[dict[str, dict]]:
    """Every combination of a grid's values, keeping its block structure, first value first."""
    names = [(block, name) for block, values in blocks.items() for name in values]
    settings = []
    for combination in product(*(blocks[block][name] for block, name in names)):
        setting: dict[str, dict] = {}
        for (block, name), value in zip(names, combination, strict=True):
            setting.setdefault(block, {})[name] = value
        settings.append(setting)
    return settings


def with_setting(policy: dict[str, Any], setting: dict[str, dict]) -> dict[str, Any]:
    """The policy config with the values of one setting."""
    return {**policy, **{block: {**policy[block], **values} for block, values in setting.items()}}


# ============= Runs =============


class Evaluation:
    """
    Runs arms on one stretch of the stream.

    Parameters
    ----------
    config : dict
        `configs/eval/e6.yaml` content.
    years : list of int
        Years to serve; the history years are always loaded before them.
    arrays : EventArrays or None
        Events to use instead of the Kyoto cache (tests).
    threads : int or None
        LightGBM threads per run instead of the configured number; the results do not depend on it.
    """

    def __init__(
        self,
        config: dict[str, Any],
        years: list[int],
        arrays: EventArrays | None = None,
        threads: int | None = None,
    ):
        self.config = config
        self.policy = load_config(REPO_ROOT / config["policy_config"]).data
        self.hold = load_config(REPO_ROOT / config["hold_config"]).data
        self.live = {
            name: load_config(REPO_ROOT / path).data
            for name, path in config["live_configs"].items()
        }
        if threads is not None:
            self.live["model"]["lightgbm"] = {**self.live["model"]["lightgbm"], "n_jobs": threads}
        self.arrays = arrays or load_arrays([*config["history_years"], *years])
        self.segmenter = Segmenter.from_config(
            dataset_config(config["dataset"]).data, self.arrays.features
        )
        self.start_ms = int(np.datetime64(f"{years[0]}-01-01", "ms").astype(np.int64))

    def stream(self, seed: int) -> Stream:
        """The stream with the label delays of one seed."""
        delay = self.config["label_delay"]
        return Stream.build(self.arrays, self.segmenter, self.start_ms, delay, seed)

    def start(self, seed: int) -> tuple[Stream, Model, int]:
        """One seed's stream and the model that serves first in every arm but the live one."""
        stream = self.stream(seed)
        return stream, self.trainer(stream, self.policy, seed).first(), seed

    def trainer(self, stream: Stream, policy: dict[str, Any], seed: int) -> Trainer:
        """The training recipe of a policy config on one stream."""
        lightgbm = self.live["model"]["lightgbm"]
        budget = float(policy["false_alarm_budget"])
        return Trainer(stream, policy["training"], budget, lightgbm, seed)

    def run(
        self, arm: str, policy: dict[str, Any], trainer: Trainer, first: Model
    ) -> tuple[ReplayHost, list[dict[str, Any]]]:
        """
        Replay the whole stream with one arm.

        Returns
        -------
        host : ReplayHost
            Decisions, deployments, and labels read.
        actions : list of dict
            What an arm with the rules of the policy did and why; empty for the other arms.
        """
        # the live monitor reads every label; the arms with the rules of the policy read a sample
        limit = int(policy["window"]["max_rows_per_class_per_day"]) if arm in KEEPERS else None
        host = ReplayHost(trainer.stream, trainer, limit, trainer.seed)
        actions: list[Action] = []
        act: Callable[[int], Any]
        if arm in KEEPERS:
            keeper = KEEPERS[arm](policy, host, first, trainer.stream.start_ms)
            act, actions = keeper.step, keeper.actions
        elif arm == "drift_triggered":
            act = DriftTriggeredArm(host, self.config["dataset"], self.live, trainer.seed).act
        else:
            act = {"static": StaticArm, "monthly": MonthlyArm}[arm](host, first).act
        replay(host, act)
        if arm.endswith("_hold"):
            days = hold_days(host, self.hold)
            n_segments, n_events = len(host.stream.segments), len(host.stream.label)
            host.holds = replay_hold(days, self.hold, n_segments, n_events)
            host.review = host.holds.review
        logger.info("e6_run", arm=arm, seed=trainer.seed, deployments=len(host.deployments))
        return host, [vars(action) for action in actions]

    def around_break(self, host: ReplayHost, at_ms: int, target: float) -> dict[str, Any]:
        """
        What happened after a break: days until ROC-AUC is back at the target, days until the first
        useful action, and the errors and reviews of the first days.
        """
        metrics, budget = self.config["metrics"], float(self.policy["false_alarm_budget"])
        after, useful = metrics["after_break"], metrics["after_break"]["useful"]
        horizon_ms = at_ms + int(metrics["recovery"]["horizon_days"]) * DAY_MS
        actions = useful_deployments(
            host, int(useful["days"]), float(useful["fewer_errors"]), at_ms, horizon_ms
        )
        if host.holds is not None:
            actions += useful_holds(host.holds, float(self.hold["evidence"]["error_rate"]))
        return {
            "recovery_days": recovery_days(host, at_ms, target, budget, metrics),
            "first_useful_action": days_until(actions, at_ms, horizon_ms),
            **errors_after(host, at_ms, int(after["days"])),
        }

    def hold_sweep(
        self, host: ReplayHost, years: list[int], breaks: dict[str, Any]
    ) -> dict[str, np.ndarray]:
        """Reviews and what they avoided per day of some years, for every variant of the hold."""
        first_ms, end_ms = (
            int(np.datetime64(f"{year}-01-01", "ms").astype(np.int64))
            for year in (min(years), max(years) + 1)
        )
        return sweep(host, hold_days(host, self.hold), self.hold, breaks, first_ms, end_ms)

    def measure(self, host: ReplayHost, arm: str, seed: int, years: list[int]) -> ArmRun:
        """Metrics of a finished replay over some of its years."""
        budget = float(self.policy["false_alarm_budget"])
        return measure(host, arm, seed, years, budget, self.config["metrics"])

    def run_grid(
        self,
        arm: str,
        settings: list[dict[str, dict]],
        starts: list[tuple[Stream, Model, int]],
        years: list[int],
        workers: int,
    ) -> list[list[ArmRun]]:
        """Runs of one arm for every setting, one per start (see `start`)."""

        def one(item: tuple[dict[str, dict], tuple[Stream, Model, int]]) -> ArmRun:
            setting, (stream, first, seed) = item
            policy = with_setting(self.policy, setting)
            host, _ = self.run(arm, policy, self.trainer(stream, policy, seed), first)
            return self.measure(host, arm, seed, years)

        runs = in_threads(one, product(settings, starts), workers)
        return [runs[i : i + len(starts)] for i in range(0, len(runs), len(starts))]


def in_threads(work: Callable[[Any], Any], items: Iterable[Any], workers: int) -> list[Any]:
    """Results of `work` for every item in order; training and scoring release the interpreter."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(work, items))


# ============= Summaries =============


def summarize(runs: list[ArmRun], targets: dict[str, float] | None = None) -> dict[str, Any]:
    """Averages of one arm's runs over its seeds; the range over seeds for the model changes."""
    out = {name: float(np.mean([run.mean(name) for run in runs])) for name in MONTHLY_VALUES}
    out |= {name: float(np.mean([getattr(run, name) for run in runs])) for name in RUN_COUNTS}
    changes = [run.model_changes for run in runs]
    out["model_changes_range"] = [min(changes), max(changes)]
    if targets:
        out["months_below_target"] = {
            name: float(np.mean([run.below(name, target) for run in runs]))
            for name, target in targets.items()
        }
    return out


def monthly_series(runs: list[ArmRun], length: int = len("2008-01")) -> list[dict[str, Any]]:
    """Averages over seeds for each month, or for each year when `length` keeps only the year."""
    parts: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        for month in run.months:
            parts.setdefault(month["month"][:length], []).append(month)
    series = []
    for period, rows in parts.items():
        known = {name: [r[name] for r in rows if r[name] is not None] for name in MONTHLY_VALUES}
        means = {name: float(np.mean(v)) if v else None for name, v in known.items()}
        series.append({"period": period, **means})
    return series


# ============= Stages =============


def final(
    config: dict[str, Any],
    breaks: dict[str, Any],
    tuning: dict[str, Any],
    workers: int,
    arrays: EventArrays | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """
    Replay every arm over the whole stream with the frozen settings and report both periods.

    Parameters
    ----------
    config, breaks : dict
        `configs/eval/e6.yaml` and `configs/eval/e7.yaml` content.
    tuning : dict
        `metrics` block of the committed tuning result.
    workers : int
        Runs that share the machine.
    arrays : EventArrays or None
        Events to use instead of the Kyoto cache (tests).
    threads : int or None
        LightGBM threads per run.

    Returns
    -------
    metrics : dict
        Per period: a summary per arm, series per month and year, the configured comparisons, and
        what happened around each break. The actions of the policy and the segment holds with the
        first seed, and every grid setting on the report years.
    """
    periods = {name: config[name] for name in ("tuning", "report")}
    years = [year for period in periods.values() for year in period["years"]]
    evaluation = Evaluation(config, years, arrays, threads)
    policy = evaluation.policy
    budget, metrics = float(policy["false_alarm_budget"]), config["metrics"]
    targets = tuning["targets"]

    def one_seed(seed: int) -> dict[str, Any]:
        """Every arm on one seed's stream, measured over both periods."""
        stream, first, _ = evaluation.start(seed)
        trainer = evaluation.trainer(stream, policy, seed)
        out: dict[str, Any] = {name: {} for name in periods}
        for arm in config["arms"]:
            host, actions = evaluation.run(arm, policy, trainer, first)
            if arm == "policy":
                out["actions"] = actions
            if arm == "policy_hold":
                out["holds"] = [vars(event) for event in host.holds.events]
                out["sweeps"] = {
                    name: evaluation.hold_sweep(host, period["years"], breaks)
                    for name, period in periods.items()
                }
            for name, period in periods.items():
                run = evaluation.measure(host, arm, seed, period["years"])
                for month in period["breaks"]:
                    at_ms = break_day(stream, month, **metrics["break_mix"])
                    day = str(np.datetime64(at_ms, "ms").astype("datetime64[D]"))
                    run.breaks[day] = evaluation.around_break(host, at_ms, targets["roc_auc"])
                out[name][arm] = run
        return out

    seeds = config["seeds"]["final"]
    by_seed = in_threads(one_seed, seeds, workers)
    result: dict[str, Any] = {
        "seeds": seeds,
        "settings": tuning["chosen"],
        "targets": targets,
        "budget": budget,
        "periods": {},
    }
    for name, period in periods.items():
        runs = {arm: [out[name][arm] for out in by_seed] for arm in config["arms"]}
        result["periods"][name] = {
            "years": period["years"],
            "arms": {arm: summarize(runs[arm], targets) for arm in runs},
            "per_year": {arm: monthly_series(runs[arm], length=len("2008")) for arm in runs},
            "per_month": {arm: monthly_series(runs[arm]) for arm in runs},
            "breaks": {arm: [run.breaks for run in runs[arm]] for arm in runs},
            "hold": _hold_benefit([out["sweeps"][name] for out in by_seed], breaks),
            "against": {
                reference: {
                    arm: {
                        value: compare(
                            runs[arm],
                            runs[reference],
                            value,
                            int(metrics["bootstrap"]["seed"]),
                            config["margins"].get(value),
                        )
                        for value in COMPARED
                    }
                    for arm in arms
                }
                for reference, arms in config["comparisons"].items()
            },
        }
    result["actions"] = by_seed[0].get("actions", [])
    result["holds"] = by_seed[0].get("holds", [])
    result["sensitivity"] = sensitivity(evaluation, targets, workers)
    return result


def _hold_benefit(sweeps: list[dict[str, np.ndarray]], breaks: dict[str, Any]) -> dict[str, Any]:
    """Net benefit of every variant of the hold; seeds are averaged, blocks of days resampled."""
    boot = breaks["bootstrap"]
    names = list(sweeps[0])
    draws = day_draws(
        len(sweeps[0][names[0]]),
        int(boot["block_days"]),
        int(boot["resamples"]),
        np.random.default_rng(int(boot["seed"])),
    )
    units = {name: np.mean([one[name] for one in sweeps], axis=0) for name in names}
    return benefits({"real_years": (units, draws)}, breaks)


def sensitivity(
    evaluation: Evaluation, targets: dict[str, float], workers: int
) -> dict[str, list[dict[str, Any]]]:
    """
    Every grid setting on the report years: recipes with the monthly arm, rules with the policy.

    The error-triggered arm takes only the limits of the policy, so it runs once per limit.
    """
    config, years = evaluation.config, evaluation.config["report"]["years"]
    starts = in_threads(evaluation.start, config["seeds"]["sensitivity"], workers)
    rules = config["grid"]["policy"]
    out = {}
    for arm, blocks in (
        ("monthly", config["grid"]["recipe"]),
        ("policy", rules),
        ("error_triggered", {"limits": rules["limits"]}),
    ):
        settings = grid(blocks)
        runs = evaluation.run_grid(arm, settings, starts, years, workers)
        out[arm] = [
            {"setting": g, **summarize(r, targets)} for g, r in zip(settings, runs, strict=True)
        ]
    return out


# ============= Guard =============


def check_tuned(
    result: dict[str, Any] | None,
    tracked: bool,
    digests: dict[str, str],
    tuned: dict[str, dict[str, Any]] | None = None,
) -> None:
    """
    Refuse to build on a result that does not belong to the current configs.

    Parameters
    ----------
    result : dict or None
        Results document of the tuning or of the injected breaks.
    tracked : bool
        True when git tracks that document.
    digests : dict
        SHA-256 of every evaluation config now, by its name.
    tuned : dict or None
        Name of a tuned config in the result to the content of its file now.

    Raises
    ------
    ValueError
        If the result is missing, not in git, or from other evaluation configs, or if a config file
        differs from the config in the result.
    """
    if result is None or not tracked:
        raise ValueError("run the tuning and the injected breaks, and commit their results, first")
    if result["metrics"]["configs"] != digests:
        raise ValueError("an evaluation config changed after the tuning; tune again")
    for name, config in (tuned or {}).items():
        if result["metrics"][name] != config:
            raise ValueError(f"{name} is not the tuned one: {result['metrics'][name]}")
