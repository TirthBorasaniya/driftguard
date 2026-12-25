"""E7: the recovery policy and the segment hold on injected breaks."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np

from driftguard.benchmark.break_metrics import (
    days_until,
    errors_after,
    named_by_holds,
    named_by_policy,
    named_without_labels,
    useful_deployments,
    useful_holds,
)
from driftguard.benchmark.holds import Day, HoldRun, benefits, hold_days, replay_hold, sweep
from driftguard.benchmark.injected_breaks import Break, ScenarioMaker
from driftguard.benchmark.recovery_eval import Evaluation, in_threads, with_setting
from driftguard.benchmark.recovery_metrics import day_draws
from driftguard.benchmark.replay import ReplayHost, Stream, Trainer
from driftguard.common.clock import DAY_MS
from driftguard.common.config import load_config
from driftguard.common.settings import REPO_ROOT
from driftguard.data.kyoto import EventArrays
from driftguard.recovery.controller import RECALIBRATE, RETRAIN
from driftguard.recovery.model import Model
from driftguard.recovery.quality import ATTACK, Rate

# ============= Constants =============

KINDS = ("remove", "add", "shift")
# who names a cause: the explanation without labels, a hold that labels started, the policy when it
# resets the threshold or retrains, and whichever of them comes first
SOURCES = ("without_labels", "hold", "policy", "first")


# ============= Runs =============


@dataclass(frozen=True)
class Scene:
    """
    One scenario, ready for any policy.

    `o_harmful` is True when the break raises the errors of the first model, left alone. It does not
    depend on the policy, so every policy is judged on the same breaks.
    """

    stream: Stream
    first: Model
    seed: int
    injected: Break
    o_harmful: bool
    # policies with the same recipe share the models that were trained on the same day
    trainers: dict[str, Trainer] = field(default_factory=dict, repr=False)

    @property
    def quiet_until(self) -> int:
        """End of the time without an injected break."""
        none = self.injected.kind == "none"
        return int(self.stream.event_time[-1]) if none else self.injected.at_ms

    @property
    def quiet_days(self) -> float:
        """Served days without an injected break."""
        return (self.quiet_until - self.stream.start_ms) / DAY_MS

    @property
    def o_hidden_attacks(self) -> bool:
        """True when attacks start to look like normal traffic."""
        return self.injected.kind == "shift" and self.injected.looks_like == "normal"


@dataclass
class Finished:
    """A finished run of the policy, on which a segment hold can be replayed."""

    host: ReplayHost
    actions: list[dict[str, Any]]
    hold_config: dict[str, Any]

    @cached_property
    def days(self) -> list[Day]:
        """What the hold sees; bands and reference days are the same for every setting."""
        return hold_days(self.host, self.hold_config)

    def hold(self, config: dict[str, Any]) -> HoldRun:
        """The segment hold with one setting."""
        stream = self.host.stream
        return replay_hold(self.days, config, len(stream.segments), len(stream.label))


class BreakEvaluation:
    """
    Runs policies on injected breaks and on the real tuning years.

    Parameters
    ----------
    config : dict
        `configs/eval/e6.yaml` content.
    breaks : dict
        `configs/eval/e7.yaml` content.
    arrays : EventArrays or None
        Events to use instead of the Kyoto cache (tests).
    threads : int or None
        LightGBM threads per run; the results do not depend on it.
    """

    def __init__(
        self,
        config: dict[str, Any],
        breaks: dict[str, Any],
        arrays: EventArrays | None = None,
        threads: int | None = None,
    ):
        self.breaks = breaks
        self.recovery = Evaluation(config, breaks["years"], arrays, threads)
        self.hold_config = load_config(REPO_ROOT / config["hold_config"]).data
        first, end = (
            int(np.datetime64(f"{year}-01-01", "ms").astype(np.int64))
            for year in (min(breaks["years"]), max(breaks["years"]) + 1)
        )
        self.maker = ScenarioMaker(
            self.recovery.arrays, self.recovery.segmenter, first, end, breaks["scenarios"]
        )

    def scene(self, kind: str, seed: int) -> Scene:
        """One scenario with its first model."""
        made = self.maker.make(kind, seed)
        recovery = self.recovery
        delay = recovery.config["label_delay"]
        stream = Stream.build(made.arrays, recovery.segmenter, made.start_ms, delay, seed)
        first = recovery.trainer(stream, recovery.policy, seed).first()
        return Scene(
            stream, first, seed, made.injected, self._harmful(stream, first, made.injected)
        )

    def _harmful(self, stream: Stream, first: Model, injected: Break) -> bool:
        if injected.kind == "none":
            return False
        served = slice(stream.start, None)
        alarm = first.predict(stream.x[served]) >= first.threshold
        wrong = alarm != (stream.label[served] == ATTACK)
        time, days = stream.event_time[served], int(self.breaks["break_days"])
        after = (time >= injected.at_ms) & (time < injected.at_ms + days * DAY_MS)
        rate = wrong[after].mean()
        before = wrong[time < injected.at_ms].mean()
        return bool(rate > 0 and rate >= float(self.breaks["harmful_ratio"]) * before)

    def run(self, scene: Scene, policy: dict[str, Any], arm: str = "policy") -> Finished:
        """One strategy (an arm of E6) with one policy config on one scenario."""
        recipe = str(policy["training"])
        if recipe not in scene.trainers:
            scene.trainers[recipe] = self.recovery.trainer(scene.stream, policy, scene.seed)
        host, actions = self.recovery.run(arm, policy, scene.trainers[recipe], scene.first)
        return Finished(host, actions, self.hold_config)

    def real_years(self, policy: dict[str, Any], seed: int) -> Finished:
        """One policy on the real years."""
        stream, first, _ = self.recovery.start(seed)
        trainer = self.recovery.trainer(stream, policy, seed)
        host, actions = self.recovery.run("policy", policy, trainer, first)
        return Finished(host, actions, self.hold_config)

    def over(self, plan: dict[str, Any], work: Callable[[Scene], Any], workers: int) -> list:
        """`work` on every scenario of a plan, in order; one scenario per worker is in memory."""
        kinds = [kind for kind, count in plan["kinds"].items() for _ in range(count)]
        seeds = range(int(plan["first_seed"]), int(plan["first_seed"]) + len(kinds))
        items = list(zip(kinds, seeds, strict=True))
        return in_threads(lambda item: work(self.scene(*item)), items, workers)


# ============= Reaction of a policy =============


def reaction(
    finished: Finished, scene: Scene, breaks: dict[str, Any], run: HoldRun | None = None
) -> dict[str, Any]:
    """
    How fast a policy acted after a break, and how often it acted on quiet days.

    Parameters
    ----------
    finished : Finished
        Run of the policy.
    scene : Scene
        Its scenario.
    breaks : dict
        `configs/eval/e7.yaml` content.
    run : HoldRun or None
        A segment hold beside the policy, whose holds count as actions too.

    Returns
    -------
    reaction : dict
        Days to the first threshold reset, retraining, or hold, and to the first useful action
        (None without one), and the threshold resets and retrainings on quiet days.
    """
    useful, at_ms = breaks["useful"], scene.injected.at_ms
    end_ms = at_ms + int(breaks["break_days"]) * DAY_MS
    acts = [a["at_ms"] for a in finished.actions if a["kind"] in (RECALIBRATE, RETRAIN)]
    helped = useful_deployments(
        finished.host, int(useful["days"]), float(useful["fewer_errors"]), at_ms, end_ms
    )
    quiet = sum(time < scene.quiet_until for time in acts)
    if run is not None:
        acts = acts + [held.since_ms for held in run.held]
        helped = helped + useful_holds(run, float(finished.hold_config["evidence"]["error_rate"]))
    return {
        "first_action": days_until(acts, at_ms, end_ms),
        "first_useful_action": days_until(helped, at_ms, end_ms),
        "quiet_actions": quiet,
        "quiet_days": scene.quiet_days,
        "kind": scene.injected.kind,
        "harmful": scene.o_harmful,
        "hidden_attacks": scene.o_hidden_attacks,
    }


def summarize_reactions(rows: list[dict[str, Any]], days: int) -> dict[str, Any]:
    """
    Speed on harmful breaks, missed reactions to hidden attacks, and actions on quiet days.

    A break without a useful action counts with all `days` in the mean time.
    """
    harmful = [row for row in rows if row["harmful"]]
    hidden = [row for row in rows if row["hidden_attacks"]]
    waits = [row["first_useful_action"] for row in harmful]
    return {
        "harmful_breaks": len(harmful),
        "mean_days_to_useful_action": (
            float(np.mean([days if wait is None else wait for wait in waits])) if waits else None
        ),
        "no_useful_action": _missing(harmful, "first_useful_action"),
        "hidden_attacks": {
            name: {
                "no_action": _missing(group, "first_action"),
                "no_useful_action": _missing(group, "first_useful_action"),
            }
            for name, group in (
                ("all", hidden),
                ("harmful", [row for row in hidden if row["harmful"]]),
            )
        },
        "quiet_actions_per_100_days": 100
        * sum(row["quiet_actions"] for row in rows)
        / sum(row["quiet_days"] for row in rows),
    }


def _missing(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    """Share of the rows without a value, with its interval."""
    return _share(sum(row[name] is None for row in rows), len(rows))


def _share(part: int, whole: int) -> dict[str, Any]:
    return Rate(part, whole).as_dict() if whole else {"value": None, "n": 0}


# ============= Test =============


def first_cause(
    named: list[tuple[int, str]], injected: Break, days: int
) -> tuple[str | None, float | None]:
    """Segment and delay in days of the first cause that was named after a break."""
    after = [item for item in named if 0 <= item[0] - injected.at_ms < days * DAY_MS]
    if not after:
        return None, None
    at_ms, segment = min(after)
    return segment, (at_ms - injected.at_ms) / DAY_MS


def report(
    finished: Finished, scene: Scene, hold_config: dict[str, Any], breaks: dict[str, Any]
) -> dict[str, Any]:
    """Everything that the test needs from one scenario, with and without the segment hold."""
    host, injected = finished.host, scene.injected
    segments, days = host.stream.segments, int(breaks["break_days"])
    evidence = hold_config["evidence"]
    run = finished.hold(hold_config)
    causes = {
        "without_labels": named_without_labels(run, segments, float(evidence["blame"])),
        "hold": named_by_holds(run, segments),
        "policy": named_by_policy(finished.actions),
    }
    useless = [held for held in run.held if not held.o_useful(float(evidence["error_rate"]))]
    counted = {name: [at_ms for at_ms, _ in causes[name]] for name in ("without_labels", "policy")}
    counted["holds"] = [held.since_ms for held in run.held]
    counted["useless_holds"] = [held.since_ms for held in useless]
    causes["first"] = [item for named in causes.values() for item in named]
    daily = sweep(host, finished.days, hold_config, breaks)
    return {
        "kind": injected.kind,
        "segment": injected.segment,
        "harmful": scene.o_harmful,
        "causes": {name: first_cause(named, injected, days) for name, named in causes.items()},
        "quiet_days": scene.quiet_days,
        "quiet_alarms": {
            name: sum(at_ms < scene.quiet_until for at_ms in times)
            for name, times in counted.items()
        },
        "before": errors_after(host, injected.at_ms - days * DAY_MS, days),
        "policy": errors_after(host, injected.at_ms, days),
        "policy_hold": errors_after(host, injected.at_ms, days, run.review),
        "reactions": {
            "policy": reaction(finished, scene, breaks),
            "policy_hold": reaction(finished, scene, breaks, run),
        },
        "totals": {name: rows.sum(axis=0) for name, rows in daily.items()},
    }


def _median(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "low_quartile": None, "high_quartile": None}
    low, middle, high = np.percentile(values, [25, 50, 75])
    return {"median": float(middle), "low_quartile": float(low), "high_quartile": float(high)}


def summarize_causes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    How often the first cause named after a break was right, by source, with its delay.

    `harm_not_named` counts the harmful breaks for which no cause was named.
    """
    out = {}
    for source in SOURCES:
        named = [(row["causes"][source], row["segment"]) for row in rows]
        right = [delay for (segment, delay), truth in named if segment == truth]
        out[source] = {
            "right": _share(len(right), len(rows)),
            "wrong": sum(s is not None and s != truth for (s, _), truth in named),
            "nothing_named": sum(segment is None for (segment, _), _ in named),
            "harm_not_named": sum(
                row["harmful"] and row["causes"][source][0] is None for row in rows
            ),
            "delay_days": _median(right),
        }
    return out


def summarize_errors(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Errors and reviews per day around a break, and the time to the first useful action."""
    out: dict[str, Any] = {}
    for name in ("before", "policy", "policy_hold"):
        days = sum(row[name]["days"] for row in rows)
        out[name] = {
            f"{value}_per_day": float(sum(row[name][value] for row in rows) / days)
            for value in ("false_alarms", "missed", "reviews")
        }
    for name in ("policy", "policy_hold"):
        times = [row["reactions"][name]["first_useful_action"] for row in rows]
        acted = [time for time in times if time is not None]
        out[name]["first_useful_action"] = {
            **_median(acted),
            "acted": _share(len(acted), len(rows)),
        }
    return out


def run_e7(
    config: dict[str, Any],
    breaks: dict[str, Any],
    tuning: dict[str, Any],
    workers: int,
    arrays: EventArrays | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """
    Test the tuned policy with and without the tuned segment hold on new scenarios.

    Parameters
    ----------
    config, breaks : dict
        `configs/eval/e6.yaml` and `configs/eval/e7.yaml` content.
    tuning : dict
        `metrics` block of the tuning result.
    workers : int
        Runs that share the machine.
    arrays : EventArrays or None
        Events to use instead of the Kyoto cache (tests).
    threads : int or None
        LightGBM threads per run.

    Returns
    -------
    metrics : dict
        On the test scenarios: named causes, false alarms, delays, errors, and how fast the policy,
        the policy with a hold, and the previous choice act. The net benefit of the hold there and
        on the real tuning years, and whether it still helps with worse reviewers or other prices.
    """
    evaluation = BreakEvaluation(config, breaks, arrays, threads)
    policy, hold_config = tuning["policy_config"], tuning["hold_config"]
    previous = with_setting(policy, breaks["previous_policy"])

    def one(scene: Scene) -> dict[str, Any]:
        row = report(evaluation.run(scene, policy), scene, hold_config, breaks)
        row["reactions"]["previous"] = reaction(evaluation.run(scene, previous), scene, breaks)
        return row

    reports = evaluation.over(breaks["test"], one, workers)
    broken = [row for row in reports if row["kind"] != "none"]
    groups = {"all": broken} | {kind: [r for r in broken if r["kind"] == kind] for kind in KINDS}
    groups = {name: group for name, group in groups.items() if group}
    quiet, days = sum(row["quiet_days"] for row in reports), int(breaks["break_days"])

    seeds = config["seeds"]["tuning"]
    real = in_threads(lambda seed: evaluation.real_years(policy, seed), seeds, workers)
    sweeps = [sweep(run.host, run.days, hold_config, breaks) for run in real]
    boot = breaks["bootstrap"]
    rng = np.random.default_rng(int(boot["seed"]))
    by_scenario = day_draws(len(reports), 1, int(boot["resamples"]), rng)
    # every seed serves the same days, so the days are drawn once and the seeds are averaged
    by_day = day_draws(len(real[0].days), int(boot["block_days"]), int(boot["resamples"]), rng)
    names = list(sweeps[0])
    worth = benefits(
        {
            "injected": (
                {name: np.array([row["totals"][name] for row in reports]) for name in names},
                by_scenario,
            ),
            "real_years": (
                {name: np.mean([one[name] for one in sweeps], axis=0) for name in names},
                by_day,
            ),
        },
        breaks,
    )
    main = worth["variants"][str(hold_config["cap"])]
    return {
        "years": breaks["years"],
        "test_scenarios": breaks["test"]["kinds"],
        "policy_setting": tuning["chosen"],
        "hold_setting": tuning["chosen_hold"],
        "policy_config": policy,
        "hold_config": hold_config,
        "previous_policy": breaks["previous_policy"],
        "reviews_per_error": breaks["reviews_per_error"],
        "causes": {name: summarize_causes(group) for name, group in groups.items()},
        "false_alarms_per_100_days": {
            name: 100 * sum(row["quiet_alarms"][name] for row in reports) / quiet
            for name in reports[0]["quiet_alarms"]
        },
        "quiet_days": quiet,
        "break_days": days,
        "harmful": {name: sum(row["harmful"] for row in group) for name, group in groups.items()},
        "after_break": {name: summarize_errors(group) for name, group in groups.items()},
        "reactions": {
            name: summarize_reactions([row["reactions"][name] for row in reports], days)
            for name in ("previous", "policy", "policy_hold")
        },
        **worth,
        "hold_helps": all(item["low"] > 0 for item in main.values()),
    }
