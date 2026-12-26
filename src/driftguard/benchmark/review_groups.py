"""E10: questions about groups of near-identical events, on the tuning days of CICIDS2017."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from driftguard.benchmark.recovery_eval import in_threads
from driftguard.benchmark.unknown_attacks import ALONE as CLASSIFIER
from driftguard.benchmark.unknown_attacks import (
    EVENLY,
    FamilyShares,
    Scored,
    Traffic,
    compared_reviews,
    difference,
    draws_of,
    in_order,
    load_frame,
    traffic_of,
)
from driftguard.common.config import load_config
from driftguard.common.settings import REPO_ROOT
from driftguard.data.registry import dataset_config, feature_names
from driftguard.recovery.model import held_out
from driftguard.recovery.quality import ATTACK, NORMAL, budget_threshold
from driftguard.recovery.questions import Questions
from driftguard.recovery.segments import Segmenter
from driftguard.recovery.strategies import source_policy
from driftguard.streamfeatures.windows import BEHAVIOR_FEATURES
from driftguard.training.train import train_model

# ============= Constants =============

ALONE = "alone"
# what near-identical events have in common in each way to group, besides what they always share
WAYS: dict[str, tuple[str, ...]] = {
    ALONE: (),
    "same_score": ("score",),
    "addresses": ("hosts",),
    "sizes": ("sizes",),
    "sizes_and_addresses": ("sizes", "hosts"),
}
# the days on which E9 judged the detector
CLOSED = {"thursday", "friday"}
# an event that no answer decides
NOBODY = -1
# growth that no group reaches, so that it asks only once
NEVER = 10**12
COUNTS = ("events", "questions", "decided", "wrong", "missed", "gain")
MISTAKES_SEED = 29


# ============= Settings =============


@dataclass(frozen=True)
class Settings:
    """Contents of the configs that a run uses."""

    e10: dict[str, Any]
    lightgbm: dict[str, Any]
    # `groups` block of the source config: the rule of the live stack
    groups: dict[str, Any]
    policy: dict[str, Any]
    # largest share of a day's events in review when every event asks for itself
    cap: float

    @classmethod
    def load(cls, e10: dict[str, Any], threads: int = 1) -> "Settings":
        """Read the configs of the live stack."""
        model, hold = (load_config(REPO_ROOT / e10[f"{n}_config"]).data for n in ("model", "hold"))
        policy = load_config(REPO_ROOT / "configs" / "recovery_policy.yaml").data
        return cls(
            e10=e10,
            lightgbm={**model["lightgbm"], "n_jobs": threads},
            groups=dict(dataset_config(e10["dataset"])["reviews"]["groups"]),
            policy=source_policy(policy, e10["dataset"]),
            cap=float(hold["cap"]),
        )

    def rule(self, **changes: Any) -> Questions:
        """The live rule without a limit on questions, or with other values."""
        config = {**self.groups, "per_event": 1.0, **changes}
        return Questions({**config, "ask_again_at": config["ask_again_at"] or NEVER})


# ============= Traffic =============


@dataclass(frozen=True)
class Days:
    """
    The events of several days, one day after the other, with what groups are built from.

    `number` is the day of every event, from 0 on. `hosts` has a code for the source and one for the
    destination; codes are comparable within a day only.
    """

    traffic: Traffic
    names: list[str]
    number: np.ndarray
    segment: np.ndarray
    hosts: np.ndarray

    @classmethod
    def load(cls, names: list[str], load: Callable[[str], tuple[Traffic, np.ndarray]]) -> "Days":
        """Load the days in their order."""
        traffic, hosts = zip(*(load(name) for name in names), strict=True)
        config = dataset_config("cicids2017").data
        segmenter = Segmenter.from_config(config, feature_names("cicids2017"))
        joined = Traffic.join(traffic)
        return cls(
            traffic=joined,
            names=list(names),
            number=np.repeat(np.arange(len(names)), [len(one) for one in traffic]),
            segment=segmenter.codes(joined.x),
            hosts=np.concatenate(hosts),
        )

    def sizes(self, rule: Questions) -> np.ndarray:
        """Range of every size column that the rule compares, shape (n, columns)."""
        inputs = [*feature_names("cicids2017"), *BEHAVIOR_FEATURES]
        return rule.ranges(self.traffic.x[:, [inputs.index(name) for name in rule.columns]])


def load_reviewed(day: str) -> tuple[Traffic, np.ndarray]:
    """One day of CICIDS2017, and a code for the source and the destination of every flow."""
    frame = load_frame(day)
    codes = [
        np.unique(frame[column].astype(str).to_numpy(), return_inverse=True)[1]
        for column in ("src_ip", "dst_ip")
    ]
    return traffic_of(frame), np.stack(codes, axis=1)


# ============= Models =============


@dataclass(frozen=True)
class Scores:
    """
    What one seed says about the events: each day is scored by a model of the other days.

    `held` has for each day the scores of the normal events that set the limits of its model.
    """

    score: np.ndarray
    held: list[np.ndarray]

    def reaches(self, days: Days, budget: float) -> np.ndarray:
        """Events whose score at most this share of the normal events reaches."""
        limit = np.array([budget_threshold(held, budget) for held in self.held])
        return self.score >= limit[days.number]


def score_days(
    days: Days, settings: Settings, workers: int, say: Callable[[str], None]
) -> list[Scores]:
    """Train one model per day and seed on the other days, and score that day with it."""
    seeds, traffic = [int(seed) for seed in settings.e10["seeds"]], days.traffic
    threads = int(settings.lightgbm["n_jobs"])
    scores = [Scores(np.empty(len(traffic)), []) for _ in seeds]
    for number, name in enumerate(days.names):
        own, others = (
            np.flatnonzero(mask) for mask in (days.number == number, days.number != number)
        )
        held = held_out(traffic.event_time[others], settings.policy["training"]["holdout"])
        x, label = traffic.x[others[~held]], traffic.label[others[~held]]
        normal = traffic.x[others[held & (traffic.label[others] == NORMAL)]]
        reviewed = traffic.x[own]

        def one(seed: int, x=x, label=label, normal=normal, reviewed=reviewed, name=name) -> tuple:
            booster = train_model(x, label, settings.lightgbm, seed)[0].booster_
            say(f"{name} by a model of the other days, seed {seed}")
            return tuple(booster.predict(rows, num_threads=threads) for rows in (reviewed, normal))

        for of_seed, (score, of_normal) in zip(
            scores, in_threads(one, seeds, workers), strict=True
        ):
            of_seed.score[own] = score
            of_seed.held.append(of_normal)
    return scores


# ============= Questions =============


def alike(days: Days, way: str, own: np.ndarray, score: np.ndarray, sizes: np.ndarray) -> list[int]:
    """What each of these events has in common with near-identical ones, as a number."""
    parts = {
        "score": lambda: [np.unique(score[own], return_inverse=True)[1]],
        "hosts": lambda: list(days.hosts[own].T),
        "sizes": lambda: list(sizes[own].T),
    }
    columns = [days.segment[own].astype(np.int64)]
    for part in WAYS[way]:
        columns += parts[part]()
    return np.unique(np.stack(columns, axis=1), axis=0, return_inverse=True)[1].ravel().tolist()


def ask(
    days: Days,
    review: np.ndarray,
    way: str,
    rule: Questions,
    score: np.ndarray,
    sizes: np.ndarray,
) -> np.ndarray:
    """
    Whose answer decides each event.

    Parameters
    ----------
    days : Days
        Events.
    review : np.ndarray
        Events that have a reason to be reviewed, boolean, shape (n,).
    way : str
        Name in `WAYS`; with `ALONE` every event asks for itself.
    rule : Questions
        When a group asks, and how many questions a day has room for.
    score, sizes : np.ndarray
        Scores and size ranges of all events.

    Returns
    -------
    asker : np.ndarray
        For every event the position of the one with which its group asked, or `NOBODY`.
    """
    asker = np.full(len(review), NOBODY)
    if way == ALONE:
        asker[review] = np.flatnonzero(review)
        return asker
    time = days.traffic.event_time
    for number in range(len(days.names)):
        first = int(np.argmax(days.number == number))
        own = np.flatnonzero(review & (days.number == number))
        keys, positions = alike(days, way, own, score, sizes), own.tolist()
        stream = (
            (i - first + 1, key, str(i), int(time[i]))
            for i, key in zip(positions, keys, strict=True)
        )
        asked: dict[Any, int] = {}
        for i, place in zip(positions, rule.ask(stream), strict=True):
            if place is not None:
                asker[i] = asked.setdefault(place, i)
    return asker


# ============= Outcome =============


@dataclass(frozen=True)
class Answers:
    """
    What one seed's answers did.

    `counts` has a row per block of time with the columns `COUNTS`: its events, the questions, the
    events that an answer decided, those decided wrongly, the attacks among them, and the missed
    attacks that the answers avoided minus the normal events that they call an attack. `found` marks
    the events that raised an alarm or that an answer calls an attack.
    """

    counts: np.ndarray
    found: np.ndarray


def answer(
    days: Days,
    block: np.ndarray,
    alarm: np.ndarray,
    asker: np.ndarray,
    mistaken: np.ndarray | None = None,
) -> Answers:
    """Answer every question with the label of the event that asked, or its opposite if mistaken."""
    label = days.traffic.label
    own = np.flatnonzero(asker != NOBODY)
    given = label[asker[own]]
    if mistaken is not None:
        given = np.where(mistaken[asker[own]], 1 - given, given)
    called, attack, wrong = given == ATTACK, label[own] == ATTACK, given != label[own]
    n_blocks = int(block.max()) + 1

    def per_block(position: np.ndarray) -> np.ndarray:
        return np.bincount(block[position], minlength=n_blocks)

    gain = per_block(own[called & attack]) - per_block(own[called & ~attack])
    counts = [
        np.bincount(block, minlength=n_blocks),
        per_block(own[asker[own] == own]),
        per_block(own),
        per_block(own[wrong]),
        per_block(own[wrong & attack]),
        gain,
    ]
    found = alarm.copy()
    found[own[called]] = True
    return Answers(np.stack(counts, axis=1).astype(np.float64), found)


# ============= Intervals =============


class Draws:
    """
    Resamples of the seeds and of the blocks of time within each day, the same ones for every way.

    Parameters
    ----------
    days : Days
        Events.
    seeds : int
        Number of seeds.
    e10 : dict
        `configs/eval/e10.yaml` content.
    """

    def __init__(self, days: Days, seeds: int, e10: dict[str, Any]):
        config = e10["bootstrap"]
        rng, resamples = np.random.default_rng(int(config["seed"])), int(config["resamples"])
        self.block = days.traffic.blocks(int(e10["block_minutes"]))
        # events are in time order, so a block starts where its number first appears
        self.day = days.number[np.unique(self.block, return_index=True)[1]]
        self.seeds = draws_of(seeds, resamples, rng) / seeds
        sizes = np.bincount(self.day)
        self.blocks = np.concatenate([draws_of(int(n), resamples, rng) for n in sizes], axis=1)

    def totals(
        self, counts: np.ndarray, day: int | None = None
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """
        Sums of `COUNTS` over the blocks of a day, or of all days, averaged over the seeds.

        Parameters
        ----------
        counts : np.ndarray
            `Answers.counts` of every seed, shape (seeds, blocks, columns).
        day : int or None
            Day to sum up.

        Returns
        -------
        totals, drawn : tuple of dict
            The value and its resamples per column.
        """
        own = np.ones(len(self.day), dtype=bool) if day is None else self.day == day
        totals = counts[:, own].sum(axis=1).mean(axis=0)
        per_seed = np.einsum("rb,sbk->rsk", self.blocks[:, own], counts[:, own], optimize=True)
        drawn = np.einsum("rs,rsk->rk", self.seeds, per_seed)
        return (
            dict(zip(COUNTS, totals.tolist(), strict=True)),
            dict(zip(COUNTS, drawn.T, strict=True)),
        )


def _interval(value: float, drawn: np.ndarray) -> dict[str, float]:
    low, high = np.percentile(drawn, [2.5, 97.5])
    return {"value": float(value), "low": float(low), "high": float(high)}


def _net(counts: dict[str, Any], price: float) -> Any:
    """Net benefit per 1,000 events when `price` answers cost as much as one missed attack."""
    return 1000 * (counts["gain"] - counts["questions"] / price) / counts["events"]


# ============= Summary =============


class Summary:
    """Sums up what the answers of every seed did, with intervals over the same resamples."""

    def __init__(self, days: Days, settings: Settings):
        self.days = days
        self.price = float(settings.e10["reviews_per_error"])
        seeds = len(settings.e10["seeds"])
        self.draws = Draws(days, seeds, settings.e10)
        self.shares_of = FamilyShares(days.traffic, seeds, settings.e10["bootstrap"])

    def __call__(self, answers: list[Answers]) -> dict[str, Any]:
        """
        One way or limit over all seeds.

        Returns
        -------
        summary : dict
            `questions` per day, `decided` and `wrong` (events that an answer decided, and the share
            decided wrongly), `missed` (attacks among the wrong ones), `gain` (missed attacks
            avoided minus normal events called an attack), `net_per_1000_events`,
            `mean_share_found`, and the share of every family.
        """
        counts = np.stack([one.counts for one in answers])
        total, drawn = self.draws.totals(counts)
        questions = {}
        for number, name in enumerate(self.days.names):
            of_day, resampled = self.draws.totals(counts, number)
            questions[name] = _interval(of_day["questions"], resampled["questions"])
        decided = np.maximum(drawn["decided"], 1)
        shares, _ = self.shares_of([one.found for one in answers])
        per_seed = counts.sum(axis=1)
        wrong = per_seed[:, COUNTS.index("wrong")] / np.maximum(
            per_seed[:, COUNTS.index("decided")], 1
        )
        return {
            "questions": questions,
            "questions_of_all_days": _interval(total["questions"], drawn["questions"]),
            "decided": total["decided"],
            "events_per_question": total["decided"] / max(total["questions"], 1),
            "wrong": _interval(total["wrong"] / max(total["decided"], 1), drawn["wrong"] / decided),
            "wrong_per_seed": wrong.tolist(),
            "missed": total["missed"],
            "gain": total["gain"],
            "net_per_1000_events": _interval(_net(total, self.price), _net(drawn, self.price)),
            "mean_share_found": float(shares.mean()),
            "families": dict(
                zip(self.shares_of.families, shares.mean(axis=0).tolist(), strict=True)
            ),
        }

    def against(self, ours: list[Answers], theirs: list[Answers]) -> dict[str, Any]:
        """Difference of the mean share found, see `unknown_attacks.difference`."""
        shares = (self.shares_of([one.found for one in arm]) for arm in (ours, theirs))
        return difference(*shares, self.shares_of.families)


def choose(ways: dict[str, dict[str, Any]], most_wrong: float) -> str:
    """The way with the fewest questions among those that decide few enough events wrongly."""
    admissible = [name for name, way in ways.items() if way["wrong"]["value"] <= most_wrong]
    return min(admissible, key=lambda name: ways[name]["questions_of_all_days"]["value"])


def judge(limits: list[dict[str, Any]], per_event: float) -> dict[str, bool]:
    """
    Whether the limit of the live stack stays.

    It has to need fewer answers than the limit in events on every day, and the interval of the
    difference in the mean share found must not lie below zero.
    """
    before = next(row for row in limits if row["kind"] == "events")
    ours = next(r for r in limits if r["kind"] == "questions" and r["value"] == per_event)
    fewer = all(
        ours["questions"][day]["value"] < of_day["value"]
        for day, of_day in before["questions"].items()
    )
    finds_no_less = ours["against_events"]["high"] >= 0
    return {
        "fewer_answers": fewer,
        "finds_no_less": finds_no_less,
        "stays": fewer and finds_no_less,
    }


# ============= Review limit =============


def highest_of_the_last_block(
    days: Days, block: np.ndarray, score: np.ndarray, passed: np.ndarray, share: float
) -> np.ndarray:
    """
    Passed events whose score only this share of the passed events of the block before exceeds.

    Unlike the arm of E9 this needs no look ahead. The first block of a day sends nothing.
    """
    limit = np.full(int(block.max()) + 1, np.inf)
    first = np.unique(block, return_index=True)[1]
    for number in range(1, len(limit)):
        if days.number[first[number]] != days.number[first[number - 1]]:
            continue
        before = score[first[number - 1] : first[number]]
        before = before[passed[first[number - 1] : first[number]]]
        if len(before):
            limit[number] = np.quantile(before, 1 - share, method="higher")
    return passed & (score > limit[block])


def compare_limits(
    days: Days, scores: list[Scores], settings: Settings, summary: Summary
) -> list[dict[str, Any]]:
    """Widths of the band below the threshold, and other ways to choose events near it."""
    plan, block = settings.e10["review_limit"], summary.draws.block
    alarms = [one.reaches(days, float(settings.policy["false_alarm_budget"])) for one in scores]
    time = days.traffic.event_time

    def summed(reviews: list[np.ndarray], **names: Any) -> dict[str, Any]:
        """Every event asks for itself."""
        askers = [np.where(review, np.arange(len(review)), NOBODY) for review in reviews]
        rows = zip(alarms, askers, strict=True)
        return {**names, **summary([answer(days, block, *row) for row in rows])}

    out = []
    for budget in plan["budgets"]:
        reviews = [
            in_order(time, one.reaches(days, float(budget)) & ~alarm, settings.cap)
            for one, alarm in zip(scores, alarms, strict=True)
        ]
        out.append(summed(reviews, kind="band", value=float(budget)))
        evenly = [
            compared_reviews(
                days.traffic,
                Scored({}, {CLASSIFIER: one.score}),
                ~alarm,
                review,
                int(settings.e10["block_minutes"]),
            )[EVENLY]
            for one, alarm, review in zip(scores, alarms, reviews, strict=True)
        ]
        out.append(summed(evenly, kind="evenly", value=float(budget)))
    for share in plan["newest"]:
        reviews = [
            in_order(
                time,
                highest_of_the_last_block(days, block, one.score, ~alarm, float(share)),
                settings.cap,
            )
            for one, alarm in zip(scores, alarms, strict=True)
        ]
        out.append(summed(reviews, kind="newest", value=float(share)))
    return out


# ============= Run =============


def run_e10(
    settings: Settings,
    load: Callable[[str], tuple[Traffic, np.ndarray]] = load_reviewed,
    workers: int = 1,
    say: Callable[[str], None] = lambda text: None,
) -> dict[str, Any]:
    """
    Compare the ways to group and the limits on Monday to Wednesday.

    Parameters
    ----------
    settings : Settings
        Contents of the configs.
    load : callable
        Day to its traffic and the hosts of its events.
    workers : int
        Seeds that are trained at the same time.
    say : callable
        Receives a line of text for every finished piece of work.

    Returns
    -------
    metrics : dict
        `ways` without a limit and the `chosen` one, `limits` with the `criteria`, `sensitivity`,
        and `review_limit`.

    Raises
    ------
    ValueError
        If the settings name a day of E9.
    """
    e10, policy = settings.e10, settings.policy
    if CLOSED & set(e10["days"]):
        raise ValueError(f"E10 uses the tuning days only, not {', '.join(sorted(CLOSED))}")
    days = Days.load(e10["days"], load)
    say("the days are loaded")
    scores = score_days(days, settings, workers, say)
    alarms = [one.reaches(days, float(policy["false_alarm_budget"])) for one in scores]
    near = [
        one.reaches(days, float(policy["review_budget"])) & ~alarm
        for one, alarm in zip(scores, alarms, strict=True)
    ]
    summary = Summary(days, settings)
    block, live = summary.draws.block, settings.rule()

    def play(way: str, rule: Questions, mistaken=None) -> list[Answers]:
        """Answers of every seed when events are grouped in this way."""
        sizes, mistakes = days.sizes(rule), mistaken or [None] * len(scores)
        out = []
        for one, alarm, review, wrong in zip(scores, alarms, near, mistakes, strict=True):
            asker = ask(days, review, way, rule, one.score, sizes)
            out.append(answer(days, block, alarm, asker, wrong))
        return out

    def in_events(mistaken=None) -> list[Answers]:
        """The limit before: every event asks for itself, up to a share of the day's events."""
        mistakes, out = mistaken or [None] * len(scores), []
        for alarm, review, wrong in zip(alarms, near, mistakes, strict=True):
            capped = in_order(days.traffic.event_time, review, settings.cap)
            asker = np.where(capped, np.arange(len(capped)), NOBODY)
            out.append(answer(days, block, alarm, asker, wrong))
        return out

    ways = {}
    for way in e10["ways"]:
        ways[way] = summary(play(way, live))
        say(f"grouped by {way}")
    chosen = choose(ways, float(e10["most_wrong"]))

    nobody = np.full(len(days.traffic), NOBODY)
    before = in_events()
    limits = [
        {"kind": "classifier", "value": None}
        | summary([answer(days, block, alarm, nobody) for alarm in alarms]),
        {"kind": "events", "value": settings.cap} | summary(before),
    ]
    main = float(settings.groups["per_event"])
    for limit in e10["limits"]:
        ours = play(chosen, settings.rule(per_event=float(limit)))
        row = {"kind": "questions", "value": float(limit), **summary(ours)}
        limits.append({**row, "against_events": summary.against(ours, before)})
        say(f"one question per {1 / float(limit):,.0f} events")

    plan, rng = e10["sensitivity"], np.random.default_rng(MISTAKES_SEED)
    share = float(plan["wrong_answers"])
    mistaken = [rng.random(len(days.traffic)) < share for _ in scores]
    reviewers = {
        "events": summary(in_events(mistaken)),
        "questions": summary(play(chosen, settings.rule(per_event=main), mistaken)),
    }
    variants = []
    for name in ("range_factor", "pause_minutes", "ask_again_at"):
        for value in plan[name]:
            row = summary(play(chosen, settings.rule(**{name: value})))
            variants.append({"setting": name, "value": value, **row})
    say("other reviewers and other values of the rule")
    review_limit = compare_limits(days, scores, settings, summary)
    say("widths of the band below the threshold")
    return {
        "days": days.names,
        "seeds": e10["seeds"],
        "budgets": {name: policy[name] for name in ("false_alarm_budget", "review_budget")},
        "rule": settings.groups,
        "most_wrong": float(e10["most_wrong"]),
        "events": dict(zip(days.names, np.bincount(days.number).tolist(), strict=True)),
        "families": {name: len(own) for name, own in days.traffic.attacks.items()},
        "in_review": {
            name: float(np.mean([review[days.number == number].sum() for review in near]))
            for number, name in enumerate(days.names)
        },
        "ways": ways,
        "chosen": chosen,
        "in_use": e10["in_use"],
        "limits": limits,
        "criteria": judge(limits, main),
        "sensitivity": {"wrong_answers": share, "reviewers": reviewers, "variants": variants},
        "review_limit": review_limit,
    }
