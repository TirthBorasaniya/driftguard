"""Choice of the training recipe, the recovery policy, and the segment hold on early data only."""

from typing import Any

import numpy as np

from driftguard.benchmark.break_eval import (
    BreakEvaluation,
    Finished,
    Scene,
    reaction,
    summarize_reactions,
)
from driftguard.benchmark.break_metrics import named_without_labels
from driftguard.benchmark.holds import net_per_thousand, review_days
from driftguard.benchmark.recovery_eval import (
    RANKING,
    grid,
    in_threads,
    summarize,
    with_setting,
)
from driftguard.benchmark.recovery_metrics import ArmRun, compare
from driftguard.data.kyoto import EventArrays

# ============= Choices =============


def choose_recipe(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The row with the highest mean monthly ROC-AUC of the monthly arm; the first one on ties."""
    return max(rows, key=lambda row: row["roc_auc"])


def choose_policy(rows: list[dict[str, Any]], most_quiet_actions: float) -> tuple[dict, str]:
    """
    The policy setting that acts fastest on harmful breaks without acting more on quiet days.

    Parameters
    ----------
    rows : list of dict
        One per setting: `eligible` (it meets the success criteria on the real years) and, for the
        eligible ones, `on_breaks` from `summarize_reactions`.
    most_quiet_actions : float
        Actions per 100 quiet days that the previous choice takes on the same scenarios.

    Returns
    -------
    row, reason : tuple
        The choice and the rule that led to it. Without an eligible setting the highest ROC-AUC is
        taken, and when every eligible one is less quiet, the quietest.
    """
    eligible = [row for row in rows if row["eligible"]]
    if not eligible:
        return max(rows, key=lambda row: row["roc_auc"]), "no setting met the success criteria"
    quiet_actions = [row["on_breaks"]["quiet_actions_per_100_days"] for row in eligible]
    quiet = [
        row
        for row, actions in zip(eligible, quiet_actions, strict=True)
        if actions <= most_quiet_actions + 1e-9
    ]
    if not quiet:
        return eligible[int(np.argmin(quiet_actions))], "every setting acts more on quiet days"

    def speed(row: dict[str, Any]) -> tuple[float, float]:
        wait = row["on_breaks"]["mean_days_to_useful_action"]
        return (np.inf if wait is None else wait), row["model_changes"]

    return min(quiet, key=speed), "fastest on harmful breaks, not more active on quiet days"


def choose_hold(rows: list[dict[str, Any]], tolerance: float) -> dict[str, Any]:
    """The quietest row within `tolerance` of the highest benefit; ties go to more benefit."""
    best = max(row["benefit"] for row in rows)
    close = [row for row in rows if row["benefit"] >= best - tolerance * abs(best)]
    return min(close, key=lambda row: (row["quiet_alarms_per_100_days"], -row["benefit"]))


# ============= Steps =============


def meets_criteria(
    policy: list[ArmRun], monthly: list[ArmRun], config: dict[str, Any]
) -> dict[str, Any]:
    """Whether a policy ties with monthly retraining on quality with few enough model changes."""
    seed = int(config["metrics"]["bootstrap"]["seed"])
    against = {
        value: compare(policy, monthly, value, seed, float(config["margins"][value]))
        for value in RANKING
    }
    changes = [float(np.mean([run.model_changes for run in runs])) for runs in (policy, monthly)]
    return {
        "against_monthly": against,
        "eligible": all(item["low"] > -item["margin"] for item in against.values())
        and changes[0] <= float(config["max_model_changes"]) * changes[1],
    }


def react(
    evaluation: BreakEvaluation, policies: list[dict[str, Any]], workers: int
) -> list[dict[str, Any]]:
    """How every policy reacts on the tuning scenarios (see `summarize_reactions`)."""
    breaks = evaluation.breaks

    def one(scene: Scene) -> list[dict[str, Any]]:
        return [reaction(evaluation.run(scene, policy), scene, breaks) for policy in policies]

    by_scene = evaluation.over(breaks["tuning"], one, workers)
    days = int(breaks["break_days"])
    return [summarize_reactions(list(rows), days) for rows in zip(*by_scene, strict=True)]


def tune_hold(
    evaluation: BreakEvaluation, policy: dict[str, Any], seeds: list[int], workers: int
) -> tuple[list[dict[str, Any]], dict[str, dict]]:
    """
    Choose the hold's settings on the tuning scenarios and the real tuning years.

    The net benefit per 1,000 events is summed over both sources. Many settings do about equally
    well, so among those within `benefit_tolerance` of the highest the quietest one is chosen.
    """
    breaks = evaluation.breaks
    settings = grid(breaks["grid"])
    holds = [with_setting(evaluation.hold_config, setting) for setting in settings]
    cost = float(breaks["reviews_per_error"])

    def totals(finished: Finished, quiet_until: int) -> np.ndarray:
        """Per setting: row of `review_days`, and causes named without labels on quiet days."""
        rows = []
        for hold in holds:
            run = finished.hold(hold)
            blame = float(hold["evidence"]["blame"])
            named = named_without_labels(run, finished.host.stream.segments, blame)
            alarms = sum(at_ms < quiet_until for at_ms, _ in named)
            rows.append([*review_days(finished.days, run).sum(axis=0), alarms])
        return np.array(rows)

    def on_scene(scene: Scene) -> tuple[np.ndarray, float]:
        return totals(evaluation.run(scene, policy), scene.quiet_until), scene.quiet_days

    by_scene = evaluation.over(breaks["tuning"], on_scene, workers)
    injected = np.sum([rows for rows, _ in by_scene], axis=0)
    quiet_days = sum(days for _, days in by_scene)
    real = np.sum(
        in_threads(lambda seed: totals(evaluation.real_years(policy, seed), 0), seeds, workers),
        axis=0,
    )
    rows = []
    for i, setting in enumerate(settings):
        row: dict[str, Any] = {
            "setting": setting,
            "quiet_alarms_per_100_days": float(100 * injected[i, 4] / quiet_days),
        }
        for name, total in (("injected", injected[i]), ("real_years", real[i])):
            row[name] = {
                "net_per_1000_events": float(net_per_thousand(total, cost)),
                "review_share": float(total[2] / total[0]),
                "review_yield": float(total[1] / total[2]) if total[2] else None,
            }
        row["benefit"] = sum(row[n]["net_per_1000_events"] for n in ("injected", "real_years"))
        rows.append(row)
    return rows, choose_hold(rows, float(breaks["selection"]["benefit_tolerance"]))["setting"]


# ============= Stage =============


def tune(
    config: dict[str, Any],
    breaks: dict[str, Any],
    workers: int,
    arrays: EventArrays | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """
    Choose every setting on the tuning years and the tuning scenarios, and fix the targets.

    1. The recipe with which monthly retraining does best, so that the baseline is as strong as the
       grid allows.
    2. The policy settings that meet the success criteria on the real years; of these the one that
       acts fastest on harmful breaks without acting more on quiet days than the previous choice.
    3. The settings of the segment hold beside that policy.

    Events after the tuning years are not loaded.

    Parameters
    ----------
    config, breaks : dict
        `configs/eval/e6.yaml` and `configs/eval/e7.yaml` content.
    workers : int
        Runs that share the machine.
    arrays : EventArrays or None
        Events to use instead of the Kyoto cache (tests).
    threads : int or None
        LightGBM threads per run; the results do not depend on it.

    Returns
    -------
    metrics : dict
        Every setting with its result, the chosen ones, the complete configs that follow from them,
        and the monthly targets.
    """
    years, seeds = config["tuning"]["years"], config["seeds"]["tuning"]
    evaluation = BreakEvaluation(config, breaks, arrays, threads)
    recovery = evaluation.recovery
    starts = in_threads(recovery.start, seeds, workers)

    settings = grid(config["grid"]["recipe"])
    by_recipe = recovery.run_grid("monthly", settings, starts, years, workers)
    recipes = [{"setting": g, **summarize(r)} for g, r in zip(settings, by_recipe, strict=True)]
    recipe = choose_recipe(recipes)
    monthly = by_recipe[recipes.index(recipe)]
    months = [month for run in monthly for month in run.months]
    targets = {
        name: float(np.median([m[name] for m in months if m[name] is not None]))
        - float(config["targets"][name])
        for name in RANKING
    }

    settings = [{**recipe["setting"], **rule} for rule in grid(config["grid"]["policy"])]
    by_rule = recovery.run_grid("policy", settings, starts, years, workers)
    rules = [
        {"setting": g, **summarize(r, targets), **meets_criteria(r, monthly, config)}
        for g, r in zip(settings, by_rule, strict=True)
    ]
    tried = [row for row in rules if row["eligible"]]
    policies = [
        with_setting(recovery.policy, setting)
        for setting in [breaks["previous_policy"], *(row["setting"] for row in tried)]
    ]
    previous, *reactions = react(evaluation, policies, workers)
    for row, summary in zip(tried, reactions, strict=True):
        row["on_breaks"] = summary
    chosen, reason = choose_policy(rules, previous["quiet_actions_per_100_days"])
    policy = with_setting(recovery.policy, chosen["setting"])

    holds, chosen_hold = tune_hold(evaluation, policy, seeds, workers)
    return {
        "years": years,
        "seeds": seeds,
        "tuning_scenarios": breaks["tuning"]["kinds"],
        "recipes": recipes,
        "policies": rules,
        "previous": {"setting": breaks["previous_policy"], "on_breaks": previous},
        "chosen": chosen["setting"],
        "rule": reason,
        "policy_config": policy,
        "targets": targets,
        "holds": holds,
        "chosen_hold": chosen_hold,
        "hold_config": with_setting(evaluation.hold_config, chosen_hold),
    }
