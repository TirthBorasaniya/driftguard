"""E8: the default strategy on unused injected breaks, and a diagnostic replay of seen years."""

from typing import Any

import numpy as np

from driftguard.benchmark.break_eval import (
    KINDS,
    BreakEvaluation,
    Finished,
    Scene,
    first_cause,
    reaction,
    summarize_reactions,
)
from driftguard.benchmark.break_metrics import (
    errors_after,
    named_by_holds,
    named_by_policy,
    named_without_labels,
)
from driftguard.benchmark.holds import HoldRun, benefits, by_route, hold_days, sweep
from driftguard.benchmark.recovery_eval import (
    Evaluation,
    in_threads,
    monthly_series,
    summarize,
    with_setting,
)
from driftguard.benchmark.recovery_metrics import COMPARED, compare, day_draws
from driftguard.data.kyoto import EventArrays
from driftguard.recovery.quality import Rate
from driftguard.recovery.strategies import ERROR_TRIGGERED, RECOVERY

# ============= Constants =============

# strategy to the arm of E6 that runs it
ARMS = {ERROR_TRIGGERED: "error_triggered", RECOVERY: "policy"}
ALONE, WITH_HOLD = "alone", "with_hold"


# ============= One scenario =============


def outcome(
    finished: Finished, scene: Scene, breaks: dict[str, Any], run: HoldRun | None
) -> dict[str, Any]:
    """Wrong decisions in the days after the break, and how fast the arm reacted."""
    days = int(breaks["break_days"])
    review = None if run is None else run.review
    after = errors_after(finished.host, scene.injected.at_ms, days, review)
    return {
        "after": [after[name] for name in ("events", "false_alarms", "missed", "reviews")],
        "reaction": reaction(finished, scene, breaks, run),
    }


def measure_scene(
    evaluation: BreakEvaluation,
    scene: Scene,
    arms: dict[str, tuple[str, dict[str, Any]]],
) -> dict[str, Any]:
    """
    Every arm on one scenario, alone and with the segment hold beside it.

    Parameters
    ----------
    evaluation : BreakEvaluation
        Runs the arms and holds the hold's config.
    scene : Scene
        One scenario with its first model.
    arms : dict
        Name to (arm of E6, policy config). The first one is the default, for which the causes, the
        benefit of the hold, and its variants are reported too.
    """
    breaks, hold_config = evaluation.breaks, evaluation.hold_config
    injected, days = scene.injected, int(breaks["break_days"])
    row: dict[str, Any] = {
        "kind": injected.kind,
        "segment": injected.segment,
        "quiet_days": scene.quiet_days,
        "arms": {},
    }
    default = next(iter(arms))
    for name, (arm, policy) in arms.items():
        finished = evaluation.run(scene, policy, arm)
        host, run = finished.host, finished.hold(hold_config)
        versions = [d.version for d in host.deployments]
        row["arms"][name] = {
            ALONE: outcome(finished, scene, breaks, None),
            WITH_HOLD: outcome(finished, scene, breaks, run),
            "trainings": len(host.trained_at),
            "model_changes": sum(a != b for a, b in zip(versions, versions[1:], strict=False)),
            "labels_used": int(host.used.sum()),
        }
        if name != default:
            continue
        segments, blame = host.stream.segments, float(hold_config["evidence"]["blame"])
        named = {
            "without_labels": named_without_labels(run, segments, blame),
            "with_labels": named_by_holds(run, segments) + named_by_policy(finished.actions),
        }
        named["first"] = [item for items in named.values() for item in items]
        row["causes"] = {n: first_cause(items, injected, days) for n, items in named.items()}
        row["routes"] = by_route(finished.days, run)
        daily = sweep(host, finished.days, hold_config, breaks)
        row["totals"] = {variant: rows.sum(axis=0) for variant, rows in daily.items()}
    return row


# ============= Summaries =============


def per_thousand(units: np.ndarray) -> np.ndarray:
    """Wrong decisions per 1,000 events from rows of (events, false alarms, missed, reviews)."""
    return 1000 * (units[..., 1] + units[..., 2]) / np.maximum(units[..., 0], 1)


def summarize_after(units: np.ndarray, draws: np.ndarray) -> dict[str, float]:
    """Errors and reviews in the days after the breaks, with an interval over scenarios."""
    events, false_alarms, missed, reviews = units.sum(axis=0)
    low, high = np.percentile(per_thousand(draws @ units), [2.5, 97.5])
    return {
        "events": float(events),
        "false_alarms": float(false_alarms),
        "missed": float(missed),
        "reviews": float(reviews),
        "wrong_per_1000_events": float(per_thousand(units.sum(axis=0))),
        "low": float(low),
        "high": float(high),
    }


def difference(ours: np.ndarray, theirs: np.ndarray, draws: np.ndarray) -> dict[str, Any]:
    """
    Difference of the wrong decisions per 1,000 events between two arms on the same scenarios.

    `verdict` is `fewer` or `more` when the 95% interval of the paired difference excludes zero,
    otherwise `no clear difference`.
    """
    change = per_thousand(draws @ ours) - per_thousand(draws @ theirs)
    low, high = (float(value) for value in np.percentile(change, [2.5, 97.5]))
    verdict = "fewer" if high < 0 else "more" if low > 0 else "no clear difference"
    value = float(per_thousand(ours.sum(axis=0)) - per_thousand(theirs.sum(axis=0)))
    return {"difference": value, "low": low, "high": high, "verdict": verdict}


def named_rightly(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """How often the first cause named after a break was the changed segment, by source."""
    out = {}
    for source in rows[0]["causes"]:
        right = [row["causes"][source][0] == row["segment"] for row in rows]
        delays = [
            row["causes"][source][1] for row, o_right in zip(rows, right, strict=True) if o_right
        ]
        out[source] = {
            **Rate(sum(right), len(right)).as_dict(),
            "median_days": float(np.median(delays)) if delays else None,
        }
    return out


def add_routes(routes: list[dict[str, dict[str, int]]]) -> dict[str, dict[str, float]]:
    """Totals of `by_route` over runs, with the share of all reviews and of all errors avoided."""
    total = {
        name: {
            value: sum(route[name][value] for route in routes) for value in ("reviews", "avoided")
        }
        for name in routes[0]
    }
    whole = {value: sum(item[value] for item in total.values()) for value in ("reviews", "avoided")}
    return {
        name: {
            **item,
            "share_of_reviews": item["reviews"] / max(whole["reviews"], 1),
            "share_of_avoided": item["avoided"] / max(whole["avoided"], 1),
        }
        for name, item in total.items()
    }


# ============= Stages =============


def arm_configs(e8: dict[str, Any], policy: dict[str, Any]) -> dict[str, tuple[str, dict]]:
    """The arms of the test: the arm of E6 that runs each one, and its policy config."""
    return {
        name: (
            ARMS[changes["strategy"]],
            with_setting(policy, {k: v for k, v in changes.items() if k != "strategy"}),
        )
        for name, changes in e8["arms"].items()
    }


def run_test(
    config: dict[str, Any],
    breaks: dict[str, Any],
    e8: dict[str, Any],
    workers: int,
    arrays: EventArrays | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """
    Compare the default strategy with the recovery strategy and with itself before the fix.

    Parameters
    ----------
    config, breaks, e8 : dict
        `configs/eval/e6.yaml`, `e7.yaml`, and `e8.yaml` content.
    workers : int
        Runs that share the machine.
    arrays : EventArrays or None
        Events to use instead of the Kyoto cache (tests).
    threads : int or None
        LightGBM threads per run.

    Returns
    -------
    metrics : dict
        Per group of breaks: errors after the break for every arm, alone and with the hold, and the
        differences from the default. Per arm: reactions and costs. For the default: named causes,
        the benefit of the hold with its variants, and what each way to start a hold contributed.
    """
    evaluation = BreakEvaluation(config, breaks, arrays, threads)
    arms = arm_configs(e8, evaluation.recovery.policy)
    default, *others = arms
    rows = evaluation.over(
        e8["test"], lambda scene: measure_scene(evaluation, scene, arms), workers
    )
    boot, days = breaks["bootstrap"], int(breaks["break_days"])
    rng = np.random.default_rng(int(boot["seed"]))

    def units(group: list[dict], arm: str, how: str) -> np.ndarray:
        return np.array([row["arms"][arm][how]["after"] for row in group], dtype=np.float64)

    broken = [row for row in rows if row["kind"] != "none"]
    groups = {"all": broken} | {kind: [r for r in broken if r["kind"] == kind] for kind in KINDS}
    after = {}
    for name, group in groups.items():
        if not group:
            continue
        draws = day_draws(len(group), 1, int(boot["resamples"]), rng)
        ours = units(group, default, WITH_HOLD)
        after[name] = {
            "scenarios": len(group),
            "arms": {
                arm: {
                    how: summarize_after(units(group, arm, how), draws)
                    for how in (ALONE, WITH_HOLD)
                }
                for arm in arms
            },
            "hold_alone": difference(ours, units(group, default, ALONE), draws),
            "against": {
                arm: {
                    # each comparison changes one thing: both sides without, or both with the hold
                    ALONE: difference(
                        units(group, default, ALONE), units(group, arm, ALONE), draws
                    ),
                    WITH_HOLD: difference(ours, units(group, arm, WITH_HOLD), draws),
                }
                for arm in others
            },
        }
    draws = day_draws(len(rows), 1, int(boot["resamples"]), rng)
    names = list(rows[0]["totals"])
    totals = {name: np.array([row["totals"][name] for row in rows]) for name in names}
    worth = benefits({"injected": (totals, draws)}, breaks)
    main = worth["variants"][str(evaluation.hold_config["cap"])]["injected"]
    return {
        "years": breaks["years"],
        "test_scenarios": e8["test"]["kinds"],
        "first_seed": e8["test"]["first_seed"],
        "default": default,
        "arm_settings": e8["arms"],
        "policy_config": evaluation.recovery.policy,
        "hold_config": evaluation.hold_config,
        "break_days": days,
        "events_per_scenario": main["events"] / len(rows),
        "after_break": after,
        "reactions": {
            arm: {
                how: summarize_reactions([row["arms"][arm][how]["reaction"] for row in rows], days)
                for how in (ALONE, WITH_HOLD)
            }
            for arm in arms
        },
        "costs": {
            arm: {
                value: float(np.mean([row["arms"][arm][value] for row in rows]))
                for value in ("trainings", "model_changes", "labels_used")
            }
            for arm in arms
        },
        "causes": named_rightly(broken),
        "routes": add_routes([row["routes"] for row in rows]),
        **worth,
        "hold_helps": main["low"] > 0,
    }


def run_diagnostic(
    config: dict[str, Any],
    breaks: dict[str, Any],
    e8: dict[str, Any],
    targets: dict[str, float],
    workers: int,
    arrays: EventArrays | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """
    Replay the stream with the fixed strategies and report years that had been seen.

    The stream starts where E6 started, so the numbers compare with `results/e6_recovery.json`. They
    describe what the changes do on data that suggested them, which is not evidence that they work.

    Parameters
    ----------
    config, breaks, e8 : dict
        `configs/eval/e6.yaml`, `e7.yaml`, and `e8.yaml` content.
    targets : dict
        Monthly targets of the tuning result.
    workers, arrays, threads
        See `run_test`.

    Returns
    -------
    metrics : dict
        A summary per arm, differences from the default, what happened after each break, and the
        benefit of the hold beside the default.
    """
    plan = e8["diagnostic"]
    years = [*config["tuning"]["years"], *plan["years"]]
    evaluation = Evaluation(config, years, arrays, threads)
    at_ms = [int(np.datetime64(day, "ms").astype(np.int64)) for day in plan["breaks"]]
    first_ms = int(np.datetime64(f"{min(plan['years'])}-01-01", "ms").astype(np.int64))
    held = "error_triggered_hold"

    def one_seed(seed: int) -> dict[str, Any]:
        """Every arm on one seed's stream; models trained on the same day are shared."""
        stream, first, _ = evaluation.start(seed)
        trainer = evaluation.trainer(stream, evaluation.policy, seed)
        out: dict[str, Any] = {"runs": {}}
        for arm in plan["arms"]:
            host, _ = evaluation.run(arm, evaluation.policy, trainer, first)
            run = evaluation.measure(host, arm, seed, plan["years"])
            run.breaks = {
                day: evaluation.around_break(host, moment, targets["roc_auc"])
                for day, moment in zip(plan["breaks"], at_ms, strict=True)
            }
            out["runs"][arm] = run
            if arm == held:
                out["routes"] = by_route(hold_days(host, evaluation.hold), host.holds, first_ms)
                out["sweep"] = evaluation.hold_sweep(host, plan["years"], breaks)
        return out

    seeds = plan["seeds"]
    results = in_threads(one_seed, seeds, workers)
    runs = {arm: [result["runs"][arm] for result in results] for arm in plan["arms"]}
    boot = breaks["bootstrap"]
    sweeps = [result["sweep"] for result in results]
    units = {name: np.mean([one[name] for one in sweeps], axis=0) for name in sweeps[0]}
    draws = day_draws(
        len(next(iter(units.values()))),
        int(boot["block_days"]),
        int(boot["resamples"]),
        np.random.default_rng(int(boot["seed"])),
    )
    seed = int(config["metrics"]["bootstrap"]["seed"])
    return {
        "years": plan["years"],
        "seeds": seeds,
        "budget": float(evaluation.policy["false_alarm_budget"]),
        "arms": {arm: summarize(runs[arm], targets) for arm in runs},
        "per_year": {arm: monthly_series(runs[arm], length=len("2008")) for arm in runs},
        "against": {
            reference: {
                value: compare(
                    runs["error_triggered"],
                    runs[reference],
                    value,
                    seed,
                    config["margins"].get(value),
                )
                for value in COMPARED
            }
            for reference in ("monthly", "policy")
        },
        "breaks": {arm: [run.breaks for run in runs[arm]] for arm in runs},
        "hold": benefits({"real_years": (units, draws)}, breaks),
        "routes": add_routes([result["routes"] for result in results]),
    }
