"""E6: the recovery policy against fixed schedules and the live policy on Kyoto 2006+."""

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import product
from typing import Any

import numpy as np

from driftguard.benchmark.arms import (
    DriftTriggeredArm,
    ErrorTriggeredArm,
    MonthlyArm,
    ScheduledArm,
    StaticArm,
)
from driftguard.benchmark.recovery_metrics import (
    COMPARED,
    ArmRun,
    break_day,
    compare,
    measure,
    recovery_days,
)
from driftguard.benchmark.replay import ReplayHost, Stream, Trainer, replay
from driftguard.common.config import load_config
from driftguard.common.logging import get_logger
from driftguard.common.settings import REPO_ROOT
from driftguard.data.kyoto import EventArrays, load_arrays
from driftguard.data.registry import dataset_config
from driftguard.recovery.controller import Action, RecoveryController
from driftguard.recovery.model import Model
from driftguard.recovery.segments import Segmenter

# ============= Constants =============

logger = get_logger("benchmark.e6")
RANKING = ("roc_auc", "recall_at_budget")
MONTHLY_VALUES = (*RANKING, "false_alarm_rate", "recall", "auprc", "attack_share", "left_out")
RUN_COUNTS = ("model_changes", "threshold_resets", "trainings", "labels_used", "false_alarms")
# arms that share the windows, labels, trials, and rollback of the recovery policy
KEEPERS = {
    "monthly_gated": partial(ScheduledArm, months=1),
    "quarterly": partial(ScheduledArm, months=3),
    "error_triggered": ErrorTriggeredArm,
    "policy": RecoveryController,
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


def choose_recipe(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The row with the highest mean monthly ROC-AUC of the monthly arm; the first one on ties."""
    return max(rows, key=lambda row: row["roc_auc"])


def choose_policy(rows: list[dict[str, Any]], monthly: float, tolerance: float) -> dict[str, Any]:
    """
    The row with the fewest model changes among those within `tolerance` of monthly retraining.

    Ties go to the higher ROC-AUC. When no row is that close, the highest ROC-AUC wins.
    """
    close = [row for row in rows if row["roc_auc"] >= monthly - tolerance]
    if not close:
        return max(rows, key=lambda row: row["roc_auc"])
    return min(close, key=lambda row: (row["model_changes"], -row["roc_auc"]))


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
    """

    def __init__(self, config: dict[str, Any], years: list[int], arrays: EventArrays | None = None):
        self.config = config
        self.policy = load_config(REPO_ROOT / config["policy_config"]).data
        self.live = {
            name: load_config(REPO_ROOT / path).data
            for name, path in config["live_configs"].items()
        }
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
        logger.info("e6_run", arm=arm, seed=trainer.seed, deployments=len(host.deployments))
        return host, [vars(action) for action in actions]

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


def tune(config: dict[str, Any], workers: int, arrays: EventArrays | None = None) -> dict[str, Any]:
    """
    Choose the training recipe and the policy settings on the tuning years, and fix the targets.

    The recipe is chosen for the monthly arm, so that the baseline is as strong as the grid allows.
    Events after the tuning years are not loaded.

    Parameters
    ----------
    config : dict
        `configs/eval/e6.yaml` content.
    workers : int
        Runs that share the machine.
    arrays : EventArrays or None
        Events to use instead of the Kyoto cache (tests).

    Returns
    -------
    metrics : dict
        Every setting with its result, the chosen ones, the complete policy config that follows from
        them, and the monthly targets.
    """
    years = config["tuning"]["years"]
    evaluation = Evaluation(config, years, arrays)
    seeds = config["seeds"]["tuning"]
    starts = in_threads(evaluation.start, seeds, workers)

    settings = grid(config["grid"]["recipe"])
    monthly = evaluation.run_grid("monthly", settings, starts, years, workers)
    recipes = [{"setting": g, **summarize(r)} for g, r in zip(settings, monthly, strict=True)]
    recipe = choose_recipe(recipes)
    months = [month for run in monthly[recipes.index(recipe)] for month in run.months]
    targets = {
        name: float(np.median([m[name] for m in months if m[name] is not None]))
        - float(config["targets"][name])
        for name in RANKING
    }

    settings = [{**recipe["setting"], **rule} for rule in grid(config["grid"]["policy"])]
    policy = evaluation.run_grid("policy", settings, starts, years, workers)
    rules = [{"setting": g, **summarize(r, targets)} for g, r in zip(settings, policy, strict=True)]
    tolerance = float(config["selection"]["roc_auc_tolerance"])
    chosen = choose_policy(rules, recipe["roc_auc"], tolerance)["setting"]
    return {
        "years": years,
        "seeds": seeds,
        "recipes": recipes,
        "policies": rules,
        "chosen": chosen,
        "policy_config": with_setting(evaluation.policy, chosen),
        "targets": targets,
    }


def final(
    config: dict[str, Any],
    tuning: dict[str, Any],
    workers: int,
    arrays: EventArrays | None = None,
) -> dict[str, Any]:
    """
    Replay every arm over the whole stream with the frozen settings and report both periods.

    Parameters
    ----------
    config : dict
        `configs/eval/e6.yaml` content.
    tuning : dict
        `metrics` block of the committed tuning result.
    workers : int
        Runs that share the machine.
    arrays : EventArrays or None
        Events to use instead of the Kyoto cache (tests).

    Returns
    -------
    metrics : dict
        Per period: a summary per arm, series per month and year, the configured comparisons, and
        recovery times. The actions of the policy with the first seed, and every grid setting on
        the report years.
    """
    periods = {name: config[name] for name in ("tuning", "report")}
    years = [year for period in periods.values() for year in period["years"]]
    evaluation = Evaluation(config, years, arrays)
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
            for name, period in periods.items():
                run = evaluation.measure(host, arm, seed, period["years"])
                for month in period["breaks"]:
                    at_ms = break_day(stream, month, **metrics["break_mix"])
                    run.recovery_days[str(np.datetime64(at_ms, "ms").astype("datetime64[D]"))] = (
                        recovery_days(host, at_ms, targets["roc_auc"], budget, metrics)
                    )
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
            "recovery_days": {arm: [run.recovery_days for run in runs[arm]] for arm in runs},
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
    result["sensitivity"] = sensitivity(evaluation, targets, workers)
    return result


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


def check_frozen(
    config_sha256: str,
    policy: dict[str, Any],
    tuning_doc: dict[str, Any] | None,
    dirty: bool,
    tracked: bool,
) -> None:
    """
    Refuse the final stage unless everything it depends on is committed.

    Raises
    ------
    ValueError
        If the tuning result is missing, not in git, or from another evaluation config, if the
        policy config is not the tuned one, or if tracked files have uncommitted changes.
    """
    if tuning_doc is None or not tracked:
        raise ValueError("run and commit the tuning stage first")
    if tuning_doc["config_sha256"] != config_sha256:
        raise ValueError("the evaluation config changed after tuning; run the tuning stage again")
    if tuning_doc["metrics"]["policy_config"] != policy:
        chosen = tuning_doc["metrics"]["chosen"]
        raise ValueError(f"the policy config must be the tuned one, with only {chosen} changed")
    if dirty:
        raise ValueError("commit every change before the final stage")
