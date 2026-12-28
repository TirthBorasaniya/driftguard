"""E11: the default strategy on edits of a wiki that nobody had looked at."""

from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np

from driftguard.benchmark.holds import benefit, benefits, by_route, hold_days
from driftguard.benchmark.recovery_eval import (
    Evaluation,
    in_threads,
    monthly_series,
    summarize,
)
from driftguard.benchmark.recovery_metrics import COMPARED, ArmRun, compare, day_draws, measure
from driftguard.benchmark.replay import ReplayHost, Stream, Trainer
from driftguard.benchmark.revert_risk import Sample
from driftguard.benchmark.strategy_eval import add_routes
from driftguard.benchmark.unknown_attacks import in_order
from driftguard.common.clock import DAY_MS
from driftguard.common.config import load_config
from driftguard.common.settings import REPO_ROOT
from driftguard.data.registry import dataset_config
from driftguard.data.wikipedia import BOT, PERSON, EditArrays, load_edits
from driftguard.recovery.model import held_out
from driftguard.recovery.quality import ATTACK, NORMAL, budget_threshold
from driftguard.recovery.questions import Questions

# ============= Constants =============

REHEARSAL, TEST = "rehearsal", "test"
# whose reverts count as attacks in a measure; edits that the others reverted are left out of it
VIEWS = {"people": BOT, "bots": PERSON}
RANKING = ("roc_auc", "recall_at_budget")
PASSED, FAILED, NOT_DECIDED = "passed", "failed", "not decided"


# ============= Stages =============


def _ms(day: Any) -> int:
    return int(np.datetime64(str(day), "ms").astype(np.int64))


@dataclass(frozen=True)
class Stage:
    """A period of the edits: the first model learns before `first_ms`, and the rest is served."""

    name: str
    history_ms: int
    first_ms: int
    end_ms: int
    until_ms: int

    @classmethod
    def of(cls, config: dict[str, Any], name: str) -> "Stage":
        """Read a stage of `configs/eval/e11.yaml`."""
        plan = config["stages"][name]
        return cls(name, *(_ms(plan[key]) for key in ("history", "first", "end", "read_until")))

    @property
    def years(self) -> list[int]:
        """Years with served days."""
        first, last = (
            int(str(np.datetime64(at, "ms"))[:4]) for at in (self.first_ms, self.end_ms - 1)
        )
        return list(range(first, last + 1))

    def load(self) -> tuple[EditArrays, dict[str, Any]]:
        """The edits of this stage, and how many revisions were left out and why."""
        return load_edits(self.history_ms, self.end_ms, self.until_ms)


class EditEvaluation(Evaluation):
    """Runs the arms of E6 on edits, whose labels arrive when they really did."""

    def __init__(
        self, config: dict[str, Any], stage: Stage, edits: EditArrays, threads: int | None = None
    ):
        super().__init__(config, stage.years, edits, threads)
        self.stage = stage
        self.start_ms = stage.first_ms

    def stream(self, seed: int) -> Stream:
        """The same stream for every seed."""
        edits = self.arrays
        return Stream(
            x=edits.x,
            label=edits.label,
            event_time=edits.event_time,
            segment=self.segmenter.codes(edits.x),
            label_time=edits.label_time,
            segments=self.segmenter.names,
            start=int(np.searchsorted(edits.event_time, self.start_ms)),
        )


# ============= Whose reverts count =============


def without(host: ReplayHost, dropped: np.ndarray) -> SimpleNamespace:
    """
    A finished run as if some events had not been there, for `measure`.

    The models, their decisions, and the labels that they learned from stay as they were.
    """
    stream, log, own = host.stream, host.log, np.flatnonzero(~dropped)
    kept = replace(
        stream,
        x=stream.x[:0],
        label=stream.label[own],
        event_time=stream.event_time[own],
        segment=stream.segment[own],
        label_time=stream.label_time[own],
        start=int(np.searchsorted(own, stream.start)),
    )
    return SimpleNamespace(
        stream=kept,
        log=SimpleNamespace(model=log.model[own], score=log.score[own], decision=log.decision[own]),
        review=host.review[own],
        used=host.used[own],
        deployments=host.deployments,
        trained_at=host.trained_at,
    )


# ============= Reviews just below the threshold =============


def review_limits(host: ReplayHost, trainer: Trainer, budget: float) -> np.ndarray:
    """
    Score from which on each deployed model sends an edit to review, in the order of deployment.

    The limit lets at most `budget` of the normal held-out edits of the model pass, the same ones
    that set its threshold.
    """
    stream, limits = host.stream, []
    for deployment in host.deployments:
        if deployment.version == "first":
            rows = stream.known(-1, stream.start_ms)
        else:
            _, rows = trainer.train(_ms(deployment.version))
        held = held_out(stream.event_time[rows], trainer.recipe["holdout"])
        rows = rows[held & (stream.label[rows] == NORMAL)]
        limits.append(budget_threshold(deployment.model.predict(stream.x[rows]), budget))
    return np.array(limits)


@dataclass(frozen=True)
class Near:
    """
    Edits just below the threshold.

    `flagged` marks all of them and `review` those that found room under the daily cap; `serving` is
    the number of the deployment that scored each edit.
    """

    flagged: np.ndarray
    review: np.ndarray
    serving: np.ndarray

    @classmethod
    def of(cls, host: ReplayHost, limits: np.ndarray, cap: float) -> "Near":
        """Find them in a finished run."""
        stream, score = host.stream, host.log.score
        starts = np.array([deployment.at_ms for deployment in host.deployments])
        serving = np.searchsorted(starts, stream.event_time, side="right") - 1
        thresholds = np.array([deployment.threshold for deployment in host.deployments])
        flagged = (score < thresholds[serving]) & (score >= limits[serving])
        flagged[: stream.start] = False
        review = in_order(stream.event_time, flagged, cap)
        return cls(flagged, review, serving)


def per_day(host: ReplayHost, review: np.ndarray) -> np.ndarray:
    """Per served day: edits, missed ones that a review found, reviews, and all wrong decisions."""
    stream = host.stream
    own = slice(stream.start, None)
    _, day = np.unique(stream.event_time[own] // DAY_MS, return_inverse=True)
    wrong, sent = (host.log.decision != stream.label)[own], review[own]
    columns = (np.ones(len(day)), sent & wrong, sent, wrong)
    return np.stack([np.bincount(day, weights=column) for column in columns], axis=1)


def shared_answers(
    host: ReplayHost, near: Near, rule: Questions, features: list[str]
) -> dict[str, float]:
    """
    One answer for near-identical edits, without a limit on questions, as in E10.

    Edits are near-identical if they have the same model and traffic type and each column of the
    rule lies in the same range. The reviewer is right about the edit with which a group asks.

    Returns
    -------
    counts : dict
        `decided` edits, `wrong` ones among them, and `questions`.
    """
    stream, own = host.stream, np.flatnonzero(near.flagged)
    sizes = rule.ranges(stream.x[np.ix_(own, [features.index(name) for name in rule.columns])])
    keys = np.column_stack([near.serving[own], stream.segment[own], sizes])
    asker = np.empty(len(own), dtype=np.int64)
    day = stream.event_time[own] // DAY_MS
    for number in np.unique(day):
        today, asked = np.flatnonzero(day == number), {}
        events = (
            (n, tuple(keys[i]), str(i), int(stream.event_time[own[i]]))
            for n, i in enumerate(today.tolist(), 1)
        )
        for i, place in zip(today.tolist(), rule.ask(events), strict=True):
            asker[i] = asked.setdefault(place, i)
    label = stream.label[own]
    return {
        "decided": len(own),
        "wrong": int((label[asker] != label).sum()),
        "questions": int((asker == np.arange(len(own))).sum()),
    }


# ============= Answers =============


def main_answer(against: dict[str, dict[str, Any]], gain: dict[str, Any]) -> dict[str, Any]:
    """
    Whether the default strategy keeps the model good.

    It has to keep up with monthly retraining within the margins, and to beat no retraining. There
    only a difference that is clearly larger than its margin counts, in either direction: with this
    many edits a difference can be clear and still be far too small to matter.

    Parameters
    ----------
    against : dict
        `compare` of the default with monthly retraining (`keeps_up_with`) and with no retraining
        (`beats`), for ROC-AUC and for recall at the budget.
    gain : dict
        The same for monthly retraining against no retraining. If that gains no more than the
        margins either, nothing broke that retraining could repair.

    Returns
    -------
    answer : dict
        `keeps_up`, `beats`, `worse_than_never`, `something_broke`, and the `verdict`.
    """
    keeps_up = all(item["low"] > -item["margin"] for item in against["keeps_up_with"].values())
    ahead = against["beats"].values()
    worse = any(item["high"] < -item["margin"] for item in ahead)
    beats = any(item["low"] > item["margin"] for item in ahead) and not worse
    broke = any(item["low"] > item["margin"] for item in gain.values())
    verdict = PASSED if keeps_up and beats else FAILED
    if keeps_up and not (beats or worse or broke):
        verdict = NOT_DECIDED
    return {
        "keeps_up": keeps_up,
        "beats": beats,
        "worse_than_never": worse,
        "something_broke": broke,
        "verdict": verdict,
    }


def enough(edits: EditArrays, stage: Stage, policy: dict[str, Any]) -> dict[str, Any]:
    """
    Whether there are enough bad edits for what the strategies have to decide.

    A trial needs `gate.min_rows_per_class` bad edits within `wait.max_days`, and a month needs
    enough of each class for its measures.
    """
    served = edits.event_time >= stage.first_ms
    time, by = edits.event_time[served], edits.reverted_by[served]
    first = stage.first_ms // DAY_MS
    days = int(time[-1] // DAY_MS - first) + 1
    bad = np.bincount(time[by != 0] // DAY_MS - first, minlength=days)
    span = int(policy["wait"]["max_days"])
    trials = np.convolve(bad, np.ones(span, dtype=int), mode="valid")
    month = time.astype("datetime64[ms]").astype("datetime64[M]")
    months = [
        {
            "month": str(name),
            "edits": int((month == name).sum()),
            **{
                view: int((by[month == name] == who).sum())
                for view, who in (("people", PERSON), ("bots", BOT))
            },
        }
        for name in np.unique(month)
    ]
    needed = int(policy["gate"]["min_rows_per_class"])
    return {
        "months": months,
        "bad_per_day": float(bad.mean()),
        "bad_in_a_trial": {
            "needed": needed,
            "days": span,
            "median": float(np.median(trials)),
            "fewest": int(trials.min()),
            "share_with_enough": float((trials >= needed).mean()),
        },
    }


# ============= Run =============


def one_seed(
    evaluation: EditEvaluation,
    seed: int,
    breaks: dict[str, Any],
    views: dict[str, int],
    sampled: np.ndarray,
) -> dict[str, Any]:
    """
    Every arm with one seed: its measures, the segment hold, and the reviews near the threshold.

    `sampled` are the positions of the edits that Wikimedia's model scores as well; the default
    strategy's scores of these come back as `sample`.
    """
    config, years = evaluation.config, evaluation.stage.years
    stream, first, _ = evaluation.start(seed)
    trainer = evaluation.trainer(stream, evaluation.policy, seed)
    reverted_by, budget = evaluation.arrays.reverted_by, evaluation.policy["false_alarm_budget"]
    out: dict[str, Any] = {"runs": {view: {} for view in views}}
    for arm in config["arms"]:
        host, actions = evaluation.run(arm, evaluation.policy, trainer, first)
        for view, dropped in views.items():
            part = without(host, reverted_by == dropped)
            run = measure(part, arm, seed, years, float(budget), config["metrics"])
            out["runs"][view][arm] = run
        if arm == config["default"]:
            out["actions"] = actions
            out["sample"] = host.log.score[sampled], host.log.model[sampled]
        if arm == config["held"]:
            out["sweep"] = evaluation.hold_sweep(host, years, breaks)
            out["routes"] = by_route(hold_days(host, evaluation.hold), host.holds)
    return out | near_threshold(evaluation, stream, seed)


def near_threshold(evaluation: EditEvaluation, stream: Stream, seed: int) -> dict[str, Any]:
    """The default strategy with the thresholds of CICIDS2017, and what its reviews find."""
    config = evaluation.config
    plan = config["near_threshold"]["policy"]
    policy = {**evaluation.policy, **plan}
    trainer = evaluation.trainer(stream, policy, seed)
    host, _ = evaluation.run(config["default"], policy, trainer, trainer.first())
    limits = review_limits(host, trainer, float(plan["review_budget"]))
    near = Near.of(host, limits, float(evaluation.hold["cap"]))
    groups = dataset_config(config["dataset"])["reviews"]["groups"]
    rule = Questions({**groups, "per_event": 1.0})
    return {
        "near": per_day(host, near.review),
        "answers": shared_answers(host, near, rule, evaluation.arrays.features),
    }


def run_e11(
    config: dict[str, Any],
    name: str,
    workers: int,
    threads: int | None = None,
    edits: tuple[EditArrays, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], Sample]:
    """
    Replay one stage with every arm and answer the questions of the protocol.

    Parameters
    ----------
    config : dict
        `configs/eval/e11.yaml` content.
    name : str
        `REHEARSAL` or `TEST`.
    workers : int
        Seeds that share the machine.
    threads : int or None
        LightGBM threads per seed.
    edits : tuple or None
        Edits and their report instead of the dump (tests).

    Returns
    -------
    metrics : dict
        What goes into the results file.
    sample : Sample
        Some of the edits with the scores of the default strategy, for the comparison with
        Wikimedia's model.
    """
    stage = Stage.of(config, name)
    arrays, report = edits or stage.load()
    evaluation = EditEvaluation(config, stage, arrays, threads)
    breaks = load_config(REPO_ROOT / config["breaks_config"]).data
    seeds, counted = config["seeds"], enough(arrays, stage, evaluation.policy)
    least = int(config["metrics"]["min_rows_per_class"])
    views = {v: who for v, who in VIEWS.items() if any(m[v] >= least for m in counted["months"])}
    sample = Sample.draw(arrays, config["revert_risk"], name)
    results = in_threads(
        lambda seed: one_seed(evaluation, seed, breaks, views, sample.position), seeds, workers
    )
    runs: dict[str, dict[str, list[ArmRun]]] = {
        view: {arm: [one["runs"][view][arm] for one in results] for arm in config["arms"]}
        for view in views
    }
    boot_seed = int(config["metrics"]["bootstrap"]["seed"])

    def against(view: str, ours: str, theirs: str) -> dict[str, Any]:
        own, others, margins = runs[view][ours], runs[view][theirs], config["margins"]
        return {n: compare(own, others, n, boot_seed, margins.get(n)) for n in COMPARED}

    default, references = config["default"], ("keeps_up_with", "beats")
    ranked = {
        name: {n: against("people", default, config[name])[n] for n in RANKING}
        for name in references
    }
    gain = against("people", config["keeps_up_with"], config["beats"])
    # reviews are counted per day: seeds are averaged, and blocks of days resampled
    boot, near_days = breaks["bootstrap"], np.mean([one["near"] for one in results], axis=0)
    draws = day_draws(
        len(near_days),
        int(boot["block_days"]),
        int(boot["resamples"]),
        np.random.default_rng(int(boot["seed"])),
    )
    sweeps = [one["sweep"] for one in results]
    units = {n: np.mean([one[n] for one in sweeps], axis=0) for n in sweeps[0]}
    hold = benefits({"edits": (units, draws)}, breaks)
    near = benefit(near_days, float(breaks["reviews_per_error"]), draws)
    counts = [one["answers"] for one in results]
    answers = {n: float(np.mean([one[n] for one in counts])) for n in counts[0]}
    wrong = answers["wrong"] / max(answers["decided"], 1)
    held = hold["variants"][str(evaluation.hold["cap"])]["edits"]
    most_wrong = float(config["near_threshold"]["most_wrong"])
    metrics = {
        "stage": stage.name,
        "period": {k: str(v) for k, v in config["stages"][name].items()},
        "years": stage.years,
        "seeds": seeds,
        "budget": float(evaluation.policy["false_alarm_budget"]),
        "report": report,
        "enough": counted,
        "segments": _segments(evaluation),
        "arms": {
            view: {arm: summarize(own) for arm, own in arms.items()} for view, arms in runs.items()
        },
        "per_year": {arm: monthly_series(own, length=4) for arm, own in runs["people"].items()},
        "per_month": {
            arm: monthly_series(runs["people"][arm])
            for arm in (default, *(config[name] for name in references))
        },
        "against": {
            view: {
                other: against(view, default, other)
                for other in config["arms"]
                # a hold changes who decides, and not what a strategy serves
                if other != default and not other.endswith("_hold")
            }
            for view in views
        },
        "gain_of_monthly": gain,
        "actions": results[0]["actions"],
        "hold": hold,
        "hold_cap": evaluation.hold["cap"],
        "routes": add_routes([one["routes"] for one in results]),
        "near_threshold": {**near, "settings": config["near_threshold"]["policy"]},
        "shared_answers": {**answers, "share_wrong": wrong},
        "answers": {
            "keeps_the_model_good": main_answer(ranked, {n: gain[n] for n in RANKING}),
            "hold_is_worth_it": PASSED if held["low"] > 0 else FAILED,
            "near_threshold_is_worth_it": PASSED if near["low"] > 0 else FAILED,
            "shared_answers_hold": PASSED if wrong <= most_wrong else FAILED,
        },
    }
    return metrics, sample.scored(*zip(*(one["sample"] for one in results), strict=True))


def _segments(evaluation: EditEvaluation) -> dict[str, dict[str, float]]:
    """Share of the served edits and of the bad ones for every traffic type that occurs."""
    stream = evaluation.stream(0)
    code, label = stream.segment[stream.start :], stream.label[stream.start :]
    out = {}
    for number, name in enumerate(stream.segments):
        own = code == number
        if own.any():
            bad = float((label[own] == ATTACK).mean())
            out[name] = {"share": float(own.mean()), "bad": bad}
    return out
