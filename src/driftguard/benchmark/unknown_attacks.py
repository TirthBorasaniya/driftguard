"""E9: attacks of unknown families, found by the classifier, the detector, or other reviews."""

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from driftguard.benchmark.holds import benefit
from driftguard.benchmark.recovery_eval import in_threads
from driftguard.common.clock import DAY_MS, MINUTE_MS
from driftguard.common.config import load_config
from driftguard.common.settings import REPO_ROOT
from driftguard.data.cicids2017 import load_day
from driftguard.data.registry import feature_names
from driftguard.novelty.detector import COMBINATION, EXTREME, fit_detector, thresholds_at
from driftguard.recovery.model import held_out
from driftguard.recovery.parts import select_for_review
from driftguard.recovery.quality import ATTACK, NORMAL, budget_threshold
from driftguard.recovery.strategies import source_policy
from driftguard.streamfeatures.offline import exact_features
from driftguard.streamfeatures.windows import BEHAVIOR_FEATURES
from driftguard.training.export import onnx_scores, onnx_session, to_onnx_bytes
from driftguard.training.train import train_model

# ============= Constants =============

FOREST = "isolation forest"
# detectors that are compared, and the parts whose scores each one uses
DETECTORS = {
    "both_parts": (COMBINATION, EXTREME),
    "combination": (COMBINATION,),
    "extreme": (EXTREME,),
    "isolation_forest": (FOREST,),
}
ALONE, DETECTOR = "classifier_alone", "detector"
SAME_TIME, EVENLY = "nearest_same_time", "nearest_evenly"
NEAREST = (SAME_TIME, EVENLY)


# ============= Traffic =============


@dataclass(frozen=True)
class Traffic:
    """
    Events in stream order.

    `attempted` marks attacks without an effect on their target. They have the label of normal
    traffic.
    """

    x: np.ndarray
    label: np.ndarray
    family: np.ndarray
    attempted: np.ndarray
    event_time: np.ndarray

    def __len__(self) -> int:
        return len(self.label)

    @classmethod
    def join(cls, parts: Iterable["Traffic"]) -> "Traffic":
        """The events of several days, one after the other."""
        parts = list(parts)
        columns = ("x", "label", "family", "attempted", "event_time")
        return cls(*(np.concatenate([getattr(part, name) for part in parts]) for name in columns))

    @cached_property
    def attacks(self) -> dict[str, np.ndarray]:
        """Attack family to the positions of its events, in the order of their first events."""
        position = np.flatnonzero(self.label == ATTACK)
        names, first, code = np.unique(
            self.family[position], return_index=True, return_inverse=True
        )
        return {str(names[i]): position[code == i] for i in np.argsort(first)}

    @property
    def ordinary(self) -> np.ndarray:
        """Normal events that are no attempted attack."""
        return (self.label == NORMAL) & ~self.attempted

    def blocks(self, minutes: int) -> np.ndarray:
        """Number of the block of time that holds each event; blocks without events do not count."""
        return np.unique(self.event_time // (minutes * MINUTE_MS), return_inverse=True)[1]


def load_frame(day: str) -> pd.DataFrame:
    """One day of CICIDS2017 in stream order, with the features over time windows."""
    frame, _ = load_day(day)
    frame = frame.sort_values(["event_time", "event_id"], kind="mergesort").reset_index(drop=True)
    return exact_features(frame, load_config(REPO_ROOT / "configs" / "stream_features.yaml").data)


def load_traffic(day: str) -> Traffic:
    """One day of CICIDS2017 with the model inputs of the live stack."""
    return traffic_of(load_frame(day))


def traffic_of(frame: pd.DataFrame) -> Traffic:
    """The events of a loaded day."""
    names = [*feature_names("cicids2017"), *BEHAVIOR_FEATURES]
    return Traffic(
        x=frame[names].to_numpy(np.float32),
        label=frame["label"].to_numpy(np.int8),
        family=frame["label_family"].to_numpy(str),
        attempted=frame["attempted"].to_numpy(bool),
        event_time=frame["event_time"].to_numpy(np.int64),
    )


# ============= Models =============


@dataclass(frozen=True)
class Learned:
    """
    Training events, cut once for all seeds.

    `teach` holds the rows of the blocks that teach the models. `normal` holds the normal ones among
    them, and `held` the normal events of the blocks that set the thresholds.
    """

    teach: np.ndarray
    label: np.ndarray
    normal: np.ndarray
    held: np.ndarray

    @classmethod
    def from_traffic(cls, traffic: Traffic, holdout: dict[str, int]) -> "Learned":
        """Hold out blocks of time as the training recipe of the live stack does."""
        held, normal = held_out(traffic.event_time, holdout), traffic.label == NORMAL
        teach = traffic.x[~held]
        label = traffic.label[~held]
        return cls(teach, label, teach[label == NORMAL], traffic.x[held & normal])


@dataclass(frozen=True)
class Scored:
    """
    Scores of one seed: `held` for the normal events that set the thresholds, `test` for the others.

    Both map the classifier (`ALONE`) and every part of a detector to an array.
    """

    held: dict[str, np.ndarray]
    test: dict[str, np.ndarray]

    def passed(self, budget: float) -> np.ndarray:
        """Test events on which the classifier raises no alarm at this false-alarm budget."""
        return self.test[ALONE] < budget_threshold(self.held[ALONE], budget)

    def flagged(self, detector: str, budget: float) -> np.ndarray:
        """Test events that a detector flags when it may flag this share of normal events."""
        parts = DETECTORS[detector]
        limits = thresholds_at({part: self.held[part] for part in parts}, budget)
        return np.any([self.test[part] >= limits[part] for part in parts], axis=0)


@dataclass(frozen=True)
class Settings:
    """Contents of the configs that a run uses."""

    e9: dict[str, Any]
    lightgbm: dict[str, Any]
    novelty: dict[str, Any]
    policy: dict[str, Any]
    cap: float

    @classmethod
    def load(cls, e9: dict[str, Any], threads: int = 1) -> "Settings":
        """Read the configs of the live stack that `configs/eval/e9.yaml` names."""
        model, novelty, hold = (
            load_config(REPO_ROOT / e9[f"{name}_config"]).data
            for name in ("model", "detector", "hold")
        )
        policy = load_config(REPO_ROOT / "configs" / "recovery_policy.yaml").data
        return cls(
            e9=e9,
            lightgbm={**model["lightgbm"], "n_jobs": threads},
            novelty=novelty,
            policy=source_policy(policy, e9["dataset"]),
            cap=float(hold["cap"]),
        )


def fit_scorers(
    learned: Learned, settings: Settings, seed: int
) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Train the classifier and every detector part; each scorer maps events to scores."""
    threads = int(settings.lightgbm["n_jobs"])
    booster = train_model(learned.teach, learned.label, settings.lightgbm, seed)[0].booster_
    detector = fit_detector(learned.normal, learned.held, settings.novelty, settings.lightgbm, seed)
    config = settings.e9["isolation_forest"]
    rng = np.random.default_rng(seed)
    rows = rng.choice(
        len(learned.normal), min(int(config["rows"]), len(learned.normal)), replace=False
    )
    forest = IsolationForest(
        n_estimators=int(config["n_estimators"]),
        max_samples=min(int(config["max_samples"]), len(rows)),
        random_state=seed,
        n_jobs=threads,
    ).fit(learned.normal[rows])
    return {
        ALONE: lambda x: booster.predict(x, num_threads=threads),
        COMBINATION: detector.combination,
        EXTREME: detector.extreme.score,
        FOREST: lambda x: -forest.score_samples(x),
    }


def score_seed(learned: Learned, x: np.ndarray, settings: Settings, seed: int) -> Scored:
    """Train everything with one seed and score the held-out and the test events."""
    scorers = fit_scorers(learned, settings, seed)
    return Scored(
        held={name: score(learned.held) for name, score in scorers.items()},
        test={name: score(x) for name, score in scorers.items()},
    )


# ============= Choice of the detector =============


def flagged_shares(traffic: Traffic, scored: Scored, budget: float) -> dict[str, dict[str, float]]:
    """Per detector: the share of each attack family, and of the normal events, that it flags."""
    out = {}
    for name in DETECTORS:
        flagged = scored.flagged(name, budget)
        shares = {family: float(flagged[own].mean()) for family, own in traffic.attacks.items()}
        out[name] = {"families": shares, "normal": float(flagged[traffic.ordinary].mean())}
    return out


def summarize_choice(runs: list[dict[str, dict[str, Any]]], budget: float) -> dict[str, Any]:
    """
    Compare the detectors on the tuning days.

    Parameters
    ----------
    runs : list of dict
        `flagged_shares` of every fold and seed.
    budget : float
        Share of normal events that a detector may flag.

    Returns
    -------
    choice : dict
        `detectors`: per detector the mean share of each family over the seeds, their mean, and the
        share of normal events flagged. `chosen`: the one with the highest mean over the families.
    """
    detectors = {}
    for name in DETECTORS:
        families: dict[str, list[float]] = {}
        for run in runs:
            for family, share in run[name]["families"].items():
                families.setdefault(family, []).append(share)
        shares = {family: float(np.mean(values)) for family, values in families.items()}
        detectors[name] = {
            "families": shares,
            "mean": float(np.mean(list(shares.values()))),
            "normal_flagged": float(np.mean([run[name]["normal"] for run in runs])),
        }
    chosen = max(detectors, key=lambda name: detectors[name]["mean"])
    return {"budget": budget, "detectors": detectors, "chosen": chosen}


# ============= Reviews =============


def in_order(event_time: np.ndarray, flagged: np.ndarray, cap: float) -> np.ndarray:
    """The flagged events that go to review as they arrive, at most `cap` of each day so far."""
    review = np.zeros(len(flagged), dtype=bool)
    day = event_time // DAY_MS
    for number in np.unique(day):
        own = day == number
        part = np.zeros(int(own.sum()), dtype=np.int64)
        review[own] = select_for_review(part, {}, cap, single=flagged[own])
    return review


def nearest(
    score: np.ndarray, passed: np.ndarray, block: np.ndarray, quota: np.ndarray
) -> np.ndarray:
    """
    In every block of time, the passed events whose score is nearest the threshold.

    Parameters
    ----------
    score : np.ndarray
        Classifier scores, shape (n,).
    passed : np.ndarray
        Events without an alarm; their scores are below the threshold, so the highest is nearest.
    block : np.ndarray
        Block number of every event, 0 to len(quota) - 1.
    quota : np.ndarray
        Reviews per block. Equal scores are taken in the order of the stream.

    Returns
    -------
    review : np.ndarray
        Boolean mask, shape (n,).
    """
    candidates = np.flatnonzero(passed)
    order = candidates[np.lexsort((candidates, -score[candidates], block[candidates]))]
    size = np.bincount(block[order], minlength=len(quota))
    rank = np.arange(len(order)) - np.repeat(np.cumsum(size) - size, size)
    review = np.zeros(len(score), dtype=bool)
    review[order[rank < quota[block[order]]]] = True
    return review


def compared_reviews(
    traffic: Traffic, scored: Scored, passed: np.ndarray, sent: np.ndarray, minutes: int
) -> dict[str, np.ndarray]:
    """
    As many reviews as the detector sent, spent on the events nearest the classifier's threshold.

    Returns
    -------
    reviews : dict
        `SAME_TIME`: the same number in every block of `minutes`. `EVENLY`: the number of the whole
        day, spread evenly over its events.
    """
    block = traffic.blocks(minutes)
    size = np.bincount(block)
    same = np.bincount(block[sent], minlength=len(size))
    evenly = np.zeros(len(size), dtype=np.int64)
    day = traffic.event_time[np.cumsum(size) - 1] // DAY_MS
    for number in np.unique(day):
        own = day == number
        share = same[own].sum() / size[own].sum()
        evenly[own] = np.diff(np.floor(share * np.cumsum(size[own]) + 1e-9), prepend=0)
    score = scored.test[ALONE]
    return {
        SAME_TIME: nearest(score, passed, block, same),
        EVENLY: nearest(score, passed, block, evenly),
    }


# ============= One seed =============


@dataclass(frozen=True)
class Outcome:
    """What the arms do with the test events under one setting: the reviews of each arm."""

    passed: np.ndarray
    reviews: dict[str, np.ndarray]

    def found(self, arm: str) -> np.ndarray:
        """Events that raised an alarm or went to review."""
        return ~self.passed | self.reviews[arm]


def play(
    traffic: Traffic,
    scored: Scored,
    settings: Settings,
    detector: str | None = None,
    classifier_budget: float | None = None,
    detector_budget: float | None = None,
    cap: float | None = None,
) -> Outcome:
    """Run every arm on the test events; what is not given has the value of the live stack."""
    passed = scored.passed(classifier_budget or float(settings.policy["false_alarm_budget"]))
    flagged = scored.flagged(
        detector or settings.e9["detectors"][0],
        detector_budget or float(settings.novelty["budget"]),
    )
    sent = in_order(traffic.event_time, flagged & passed, cap or settings.cap)
    nobody = np.zeros(len(traffic), dtype=bool)
    others = compared_reviews(traffic, scored, passed, sent, int(settings.e9["block_minutes"]))
    return Outcome(passed, {ALONE: nobody, DETECTOR: sent, **others})


def first_find(traffic: Traffic, found: np.ndarray, family: str) -> float | None:
    """Minutes from the first event of a family to the first one that is found."""
    own = traffic.attacks[family]
    hits = own[found[own]]
    if not len(hits):
        return None
    return float(traffic.event_time[hits[0]] - traffic.event_time[own[0]]) / MINUTE_MS


# ============= Intervals =============


def draws_of(n: int, resamples: int, rng: np.random.Generator) -> np.ndarray:
    """How often each of `n` units appears in every resample, shape (resamples, n)."""
    return rng.multinomial(n, np.full(n, 1 / n), size=resamples)


class FamilyShares:
    """
    Share found per family with its uncertainty.

    A resample draws the seeds and, within every family, blocks of time; all arms meet the same
    draws, so their differences are paired. Families are not resampled.

    Parameters
    ----------
    traffic : Traffic
        Test events.
    seeds : int
        Number of outcomes that will be compared.
    config : dict
        `bootstrap` block of `configs/eval/e9.yaml`.
    """

    def __init__(self, traffic: Traffic, seeds: int, config: dict[str, Any]):
        rng, resamples = np.random.default_rng(int(config["seed"])), int(config["resamples"])
        self.families = list(traffic.attacks)
        self.seeds = draws_of(seeds, resamples, rng) / seeds
        self.blocks = []
        length = int(config["family_block_minutes"]) * MINUTE_MS
        for own in traffic.attacks.values():
            _, block = np.unique(traffic.event_time[own] // length, return_inverse=True)
            self.blocks.append((own, block, draws_of(int(block.max()) + 1, resamples, rng)))

    def __call__(self, found: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """
        Shares of one arm.

        Parameters
        ----------
        found : list of np.ndarray
            For every seed, the events that the arm found.

        Returns
        -------
        shares, resampled : tuple of np.ndarray
            The share per seed and family, and per resample and family.
        """
        shares = np.empty((len(found), len(self.families)))
        resampled = np.empty((len(self.seeds), len(self.families)))
        for column, (own, block, draws) in enumerate(self.blocks):
            size = np.bincount(block)
            hits = np.stack([np.bincount(block, weights=one[own]) for one in found])
            shares[:, column] = hits.sum(axis=1) / size.sum()
            drawn = (draws @ hits.T) / (draws @ size)[:, None]
            resampled[:, column] = (drawn * self.seeds).sum(axis=1)
        return shares, resampled


def difference(
    ours: tuple[np.ndarray, np.ndarray],
    theirs: tuple[np.ndarray, np.ndarray],
    families: list[str],
) -> dict[str, Any]:
    """
    Difference of the mean share found between two arms, with its 95% interval.

    `without_one_family` is the smallest difference that is left when one family is ignored, and the
    name of that family.
    """
    change = (ours[0] - theirs[0]).mean(axis=0)
    low, high = np.percentile((ours[1] - theirs[1]).mean(axis=1), [2.5, 97.5])
    without = (change.sum() - change) / max(len(change) - 1, 1)
    worst = int(without.argmin())
    return {
        "difference": float(change.mean()),
        "low": float(low),
        "high": float(high),
        "without_one_family": {"difference": float(without[worst]), "family": families[worst]},
    }


# ============= Result =============


def review_benefit(
    traffic: Traffic, reviews: list[np.ndarray], minutes: int, e9: dict[str, Any]
) -> dict[str, Any]:
    """
    Net benefit of an arm's reviews, averaged over the seeds.

    Every reviewed attack is a miss that was avoided, because only passed events are reviewed. The
    interval resamples blocks of time.
    """
    block, attack = traffic.blocks(minutes), traffic.label == ATTACK
    n_blocks = int(block.max()) + 1
    rows = np.zeros((n_blocks, 4))
    rows[:, 0] = np.bincount(block, minlength=n_blocks)
    for review in reviews:
        rows[:, 1] += np.bincount(block[review & attack], minlength=n_blocks) / len(reviews)
        rows[:, 2] += np.bincount(block[review], minlength=n_blocks) / len(reviews)
    boot = e9["bootstrap"]
    rng = np.random.default_rng(int(boot["seed"]))
    draws = draws_of(n_blocks, int(boot["resamples"]), rng)
    return benefit(rows, float(e9["reviews_per_error"]), draws)


def summarize_arm(
    traffic: Traffic, outcomes: list[Outcome], arm: str, shares: np.ndarray, quiet: np.ndarray
) -> dict[str, Any]:
    """Averages of one arm over the seeds: what it found, how fast, and what it cost."""
    reviews = [outcome.reviews[arm] for outcome in outcomes]
    attack = traffic.label == ATTACK
    kinds = {
        "attacks": attack,
        "attempted": ~attack & traffic.attempted,
        "other_normal": traffic.ordinary,
    }
    families = {}
    for column, family in enumerate(traffic.attacks):
        times = [first_find(traffic, outcome.found(arm), family) for outcome in outcomes]
        known = [time for time in times if time is not None]
        families[family] = {
            "found": float(shares[:, column].mean()),
            "lowest": float(shares[:, column].min()),
            "highest": float(shares[:, column].max()),
            "first_find_minutes": float(np.median(known)) if known else None,
            "seeds_without_a_find": len(times) - len(known),
        }
    return {
        "mean_share_found": float(shares.mean()),
        "families": families,
        "reviews": float(np.mean([review.sum() for review in reviews])),
        "review_share": float(np.mean([review.mean() for review in reviews])),
        "reviewed": {
            name: float(np.mean([(review & kind).sum() for review in reviews]))
            for name, kind in kinds.items()
        },
        "quiet_review_share": float(np.mean([review[quiet].mean() for review in reviews])),
    }


def quiet_events(traffic: Traffic, minutes: int) -> np.ndarray:
    """Events of the blocks of time without an attack, also without an attempted one."""
    block = traffic.blocks(minutes)
    return ~np.isin(block, np.unique(block[~traffic.ordinary]))


def compare_arms(traffic: Traffic, outcomes: list[Outcome], settings: Settings) -> dict[str, Any]:
    """Every arm, the difference of the detector to the others, and what its reviews are worth."""
    e9 = settings.e9
    minutes = int(e9["block_minutes"])
    shares_of = FamilyShares(traffic, len(outcomes), e9["bootstrap"])
    arms = list(outcomes[0].reviews)
    shares = {arm: shares_of([outcome.found(arm) for outcome in outcomes]) for arm in arms}
    quiet = quiet_events(traffic, minutes)
    alarms = [~outcome.passed for outcome in outcomes]
    return {
        "arms": {arm: summarize_arm(traffic, outcomes, arm, shares[arm][0], quiet) for arm in arms},
        "against": {
            arm: difference(shares[DETECTOR], shares[arm], shares_of.families)
            for arm in arms
            if arm != DETECTOR
        },
        "benefit": {
            arm: review_benefit(
                traffic, [outcome.reviews[arm] for outcome in outcomes], minutes, e9
            )
            for arm in arms
            if arm != ALONE
        },
        "false_alarm_rate": float(np.mean([alarm[traffic.ordinary].mean() for alarm in alarms])),
        "quiet_false_alarm_rate": float(np.mean([alarm[quiet].mean() for alarm in alarms])),
        "quiet_events": int(quiet.sum()),
    }


def criteria(result: dict[str, Any]) -> dict[str, bool]:
    """The three conditions of the protocol, and whether all of them hold."""
    against = [result["against"][arm] for arm in NEAREST]
    held = {
        "finds_more": all(item["low"] > 0 for item in against),
        "not_one_attack": all(item["without_one_family"]["difference"] > 0 for item in against),
        "worth_the_reviews": result["benefit"][DETECTOR]["low"] > 0,
    }
    return {**held, "helps": all(held.values())}


# ============= Sensitivity =============


def variants(settings: Settings) -> list[dict[str, Any]]:
    """Settings that are reported next to the result; each changes one value of the live stack."""
    main = {
        "detector": settings.e9["detectors"][0],
        "classifier_budget": float(settings.policy["false_alarm_budget"]),
        "detector_budget": float(settings.novelty["budget"]),
        "cap": settings.cap,
    }
    rows = [main]
    for name, values in settings.e9["sensitivity"].items():
        rows += [{**main, name: float(value)} for value in values if float(value) != main[name]]
    rows += [{**main, "detector": name} for name in settings.e9["detectors"][1:]]
    return rows


def sensitivity(traffic: Traffic, scored: list[Scored], settings: Settings) -> list[dict[str, Any]]:
    """Mean share found by every arm for each variant, and the reviews of the detector."""
    out = []
    for setting in variants(settings):
        outcomes = [play(traffic, one, settings, **setting) for one in scored]
        found = {
            arm: float(
                np.mean(
                    [
                        outcome.found(arm)[own].mean()
                        for outcome in outcomes
                        for own in traffic.attacks.values()
                    ]
                )
            )
            for arm in outcomes[0].reviews
        }
        sent = float(np.mean([outcome.reviews[DETECTOR].mean() for outcome in outcomes]))
        out.append({**setting, "mean_share_found": found, "review_share": sent})
    return out


# ============= Latency =============


def latency(learned: Learned, settings: Settings, x: np.ndarray, seed: int) -> dict[str, Any]:
    """Time to score one request on one thread, for the classifier alone and with the detector."""
    model = train_model(learned.teach, learned.label, settings.lightgbm, seed)[0]
    classifier = onnx_session(to_onnx_bytes(model, x.shape[1]))
    detector = fit_detector(
        learned.normal,
        learned.held,
        settings.novelty,
        settings.lightgbm,
        seed,
        served=lambda m: _exported(m, x.shape[1]),
    )
    events, calls = (int(settings.e9["latency"][name]) for name in ("events", "calls"))
    took: dict[str, list[float]] = {ALONE: [], DETECTOR: []}
    for call in range(calls):
        first = call * events % max(len(x) - events, 1)
        batch = x[first : first + events]
        started = time.perf_counter()
        onnx_scores(classifier, batch)
        alone = time.perf_counter()
        detector.flags(batch)
        took[ALONE].append(alone - started)
        took[DETECTOR].append(time.perf_counter() - started)
    return {
        "events": events,
        "calls": calls,
        **{
            name: {
                "p50_ms": float(1000 * np.percentile(values, 50)),
                "p99_ms": float(1000 * np.percentile(values, 99)),
            }
            for name, values in took.items()
        },
    }


def _exported(model, n_features: int) -> Callable[[np.ndarray], np.ndarray]:
    """Scorer of the exported model, as the serving router runs it."""
    session = onnx_session(to_onnx_bytes(model, n_features))
    return lambda x: onnx_scores(session, x)


# ============= Run =============


def run_choice(
    settings: Settings,
    load: Callable[[str], Traffic],
    workers: int,
    say: Callable[[str], None],
) -> dict[str, Any]:
    """Compare the detectors on the tuning days and choose one."""
    tuning, budget = settings.e9["tuning"], float(settings.novelty["budget"])
    holdout, runs = settings.policy["training"]["holdout"], []
    for fold in tuning["folds"]:
        learned = Learned.from_traffic(Traffic.join(load(day) for day in fold["train"]), holdout)
        traffic = load(fold["test"])

        def one(seed: int, learned=learned, traffic=traffic, fold=fold) -> dict:
            shares = flagged_shares(traffic, score_seed(learned, traffic.x, settings, seed), budget)
            say(f"{fold['test']} as the unknown day, seed {seed}")
            return shares

        runs += in_threads(one, tuning["seeds"], workers)
    return summarize_choice(runs, budget)


def run_e9(
    settings: Settings,
    load: Callable[[str], Traffic] = load_traffic,
    workers: int = 1,
    say: Callable[[str], None] = lambda text: None,
) -> dict[str, Any]:
    """
    Choose the detector on the tuning days and test it once on the others.

    Parameters
    ----------
    settings : Settings
        Contents of the configs.
    load : callable
        Day to its traffic. The test days are not loaded before the choice is made.
    workers : int
        Seeds that are trained at the same time.
    say : callable
        Receives a line of text for every finished piece of work.

    Returns
    -------
    metrics : dict
        `choice` on the tuning days, `test` with every arm, `criteria`, `sensitivity`, `latency`.

    Raises
    ------
    ValueError
        If the tuning days choose another detector than the one in use.
    """
    e9 = settings.e9
    choice = run_choice(settings, load, workers, say)
    if choice["chosen"] != e9["detectors"][0]:
        raise ValueError(
            f"the tuning days choose {choice['chosen']}, not {e9['detectors'][0]}; "
            "the test days stay closed until the configs agree"
        )
    plan = e9["test"]
    holdout = settings.policy["training"]["holdout"]
    learned = Learned.from_traffic(Traffic.join(load(day) for day in plan["train"]), holdout)
    traffic = Traffic.join(load(day) for day in plan["days"])

    def one(seed: int) -> Scored:
        scored = score_seed(learned, traffic.x, settings, seed)
        say(f"test days, seed {seed}")
        return scored

    scored = in_threads(one, plan["seeds"], workers)
    result = compare_arms(traffic, [play(traffic, run, settings) for run in scored], settings)
    budget = float(settings.novelty["budget"])
    flagged = summarize_choice([flagged_shares(traffic, run, budget) for run in scored], budget)
    metrics = {
        "days": {"tuning": e9["tuning"]["folds"], "test": plan["days"]},
        "seeds": {"tuning": e9["tuning"]["seeds"], "test": plan["seeds"]},
        "budgets": {
            "classifier": float(settings.policy["false_alarm_budget"]),
            "detector": budget,
            "cap": settings.cap,
        },
        "detector_config": settings.novelty,
        "choice": choice,
        "families": {
            family: {
                "day": str(np.datetime64(int(traffic.event_time[own[0]]), "ms"))[:10],
                "events": len(own),
            }
            for family, own in traffic.attacks.items()
        },
        "attempted": int(traffic.attempted.sum()),
        "events": len(traffic),
        "flagged": flagged["detectors"],
        "test": result,
        "criteria": criteria(result),
        "sensitivity": sensitivity(traffic, scored, settings),
        "latency": latency(learned, settings, traffic.x[:50_000], plan["seeds"][0]),
    }
    say("summary")
    return metrics
