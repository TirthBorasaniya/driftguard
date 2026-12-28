"""Runs a label-driven strategy on the live stack: the same classes that E6 to E8 evaluate."""

import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from driftguard.common.clock import DAY_MS, day_start
from driftguard.common.logging import get_logger
from driftguard.common.metrics import (
    HELD_PARTS,
    PROMOTIONS,
    REVIEWS_OPEN,
    STRATEGY_ACTIONS,
    STRATEGY_DAY,
)
from driftguard.common.mlflow_client import CHALLENGER, CHAMPION, PREVIOUS, Registry, model_name
from driftguard.common.promotions import append_promotion
from driftguard.decisions.live import LiveLog
from driftguard.decisions.log import Labelled, LabelledBy
from driftguard.decisions.reviews import ReviewQueue
from driftguard.decisions.tables import migrate
from driftguard.features.offline import OfflineStore
from driftguard.orchestrator.runs import Stopped, TrainingRuns
from driftguard.recovery import controller
from driftguard.recovery.controller import Action
from driftguard.recovery.held import publish_held
from driftguard.recovery.hold import CONFIRM, HOLD, RELEASE, SegmentHold
from driftguard.recovery.model import Model
from driftguard.recovery.parts import BANDS, part_name, part_of
from driftguard.recovery.quality import ATTACK, NORMAL, Rate
from driftguard.recovery.segments import Segmenter
from driftguard.recovery.strategies import LABEL_DRIVEN
from driftguard.rules.keeper import RULE_ENDED, RuleEnd, RuleKeeper
from driftguard.serving import admin
from driftguard.serving.router import MODE_KEY
from driftguard.training.recipe import load_model

# ============= Constants =============

logger = get_logger("orchestrator.strategy")
REPLACED = "replaced_by_operator"
# every kind of action that is counted
KINDS = (controller.WAIT, controller.BURST, controller.RECALIBRATE, controller.RETRAIN)
KINDS += (controller.PROMOTE, controller.REFUSE, controller.ROLL_BACK, controller.ESCALATE)
KINDS += (HOLD, CONFIRM, RELEASE, REPLACED, RULE_ENDED)


# ============= Host =============


class LiveHost:
    """
    Gives a strategy what it needs from the live stack.

    It deploys nothing by itself: `deploy` only notes which model should serve, and the service
    brings the registry in line after the step has been saved.

    Parameters
    ----------
    dataset : str
        Source.
    log : LiveLog
        Decisions and labels.
    registry : Registry
        Trained models.
    runs : TrainingRuns
        Starts training and waits for it.
    policy : dict
        `configs/recovery_policy.yaml` content.
    seed : int
        Seed of the label sample.
    """

    def __init__(
        self,
        dataset: str,
        log: LiveLog,
        registry: Registry,
        runs: TrainingRuns,
        policy: dict[str, Any],
        seed: int,
    ):
        self.dataset = dataset
        self.log = log
        self.segments = log.segments
        self.registry = registry
        self.runs = runs
        self.rows_per_class = int(policy["window"]["max_rows_per_class_per_day"])
        self.seed = seed
        self.serving: tuple[str, float, int] | None = None
        self.o_deployed = False
        # model and what was stored about it, by version
        self._models: dict[str, tuple[Model, dict[str, Any]]] = {}

    def read(self, after_ms: int, until_ms: int) -> Labelled:
        """
        A sample of the decisions whose label arrived in (after_ms, until_ms].

        Events that an older model still decided after the change to the present one are left out.
        """
        rows: LabelledBy = self.log.labelled(after_ms, until_ms)
        rows = rows.sample(self.rows_per_class, [self.seed, until_ms // DAY_MS])
        if self.serving is None:
            return rows
        version, threshold, since_ms = self.serving
        own = (rows.model == version) & (rows.threshold == threshold)
        return rows.take(own | (rows.event_time < since_ms))

    def train(self, now_ms: int) -> Model | None:
        """Train on labels that had arrived by `now_ms`; None when no model came out of it."""
        version = self.runs.train(now_ms)
        return None if version is None else self.version(version)

    def newest(self, now_ms: int) -> int:
        """Day of the newest event, at least `now_ms`; a trial starts there."""
        position = self.log.newest_event()
        return now_ms if position is None else max(now_ms, day_start(position))

    def score(self, model: Model, rows: LabelledBy) -> np.ndarray:
        """What this model answered in shadow for these events; NaN where it did not answer."""
        return np.where(rows.shadow_model == model.version, rows.shadow_score, np.nan)

    def deploy(self, model: Model, now_ms: int) -> None:
        """Serve this model and threshold from `now_ms` on."""
        self.serving = model.version, model.threshold, now_ms
        self.o_deployed = True

    def _loaded(self, version: str) -> tuple[Model, dict[str, Any]]:
        if version not in self._models:
            with tempfile.TemporaryDirectory() as folder:
                self._models[version] = load_model(
                    self.registry, self.dataset, version, Path(folder)
                )
        return self._models[version]

    def version(self, version: str) -> Model:
        """A registered model with its scorer and its errors on the held-out hours."""
        return self._loaded(version)[0]

    def first_traffic(self, version: str) -> list[list[int]]:
        """Reference days that a model brought from its training, empty for retrained models."""
        return self._loaded(version)[1].get("traffic", [])

    def about(self, version: str) -> dict[str, Any]:
        """What reviewers are told about a model: its review limit and its usual inputs."""
        ref = self.registry.get_version(model_name(self.dataset), version)
        usual = self._loaded(version)[1].get("usual", {})
        return {"review_threshold": ref.review_threshold, "usual": usual}

    def load(self, saved: dict[str, Any]) -> Model:
        """A model as a saved strategy knew it, with its own threshold and error tables."""
        return Model.from_dict(saved, self.version(saved["version"]).predict)

    def forget(self, keep: set[str]) -> None:
        """Drop scorers of models that no longer take part."""
        self._models = {v: model for v, model in self._models.items() if v in keep}


# ============= Offline store =============


def labels_stored(offline: OfflineStore, log: LiveLog, now_ms: int) -> bool:
    """Whether the offline store has as many labels of the day before `now_ms` as the log."""
    after_ms = now_ms - DAY_MS
    dates = [str(np.datetime64(ms, "ms").astype("datetime64[D]")) for ms in (after_ms, now_ms)]
    stored = offline.read(log.source, "labels", ["event_id", "label_time"], dates=tuple(dates))
    arrived = stored[(stored["label_time"] > after_ms) & (stored["label_time"] <= now_ms)]
    return arrived["event_id"].nunique() >= log.count_labels(after_ms, now_ms)


class ServedTraffic:
    """
    What a model would have made of the traffic of recent days, from the offline store.

    Parameters
    ----------
    offline : OfflineStore
        Features of every scored event.
    dataset : str
        Source.
    tables : dict
        Offline table to its model input columns, in the order of the model's features.
    segmenter : Segmenter
        Segment definition on the first table's columns.
    edges : sequence of float
        Score bands of the segment hold.
    days : int
        Days before a change of the model that show its normal traffic.
    """

    def __init__(
        self,
        offline: OfflineStore,
        dataset: str,
        tables: dict[str, list[str]],
        segmenter: Segmenter,
        edges: list[float],
        days: int,
    ):
        self.offline = offline
        self.dataset = dataset
        self.tables = tables
        self.segmenter = segmenter
        self.edges = edges
        self.days = days

    def per_day(self, model: Model, now_ms: int) -> np.ndarray:
        """
        Events per day and part in the days before `now_ms`, shape (days with events, parts).

        One day is in memory at a time. Without any stored day the result has no rows.
        """
        n_parts = len(self.segmenter.names) * len(BANDS)
        days = []
        for number in range(self.days, 0, -1):
            day_ms = now_ms - number * DAY_MS
            events = self.offline.inputs(self.dataset, self.tables, day_ms)
            if events.empty:
                continue
            x = events.drop(columns="event_id").to_numpy(np.float32)
            segment = self.segmenter.codes(x)
            part = part_of(segment, model.predict(x), model.threshold, self.edges)
            days.append(np.bincount(part, minlength=n_parts))
        return np.array(days, dtype=np.int64).reshape(-1, n_parts)


# ============= Service =============


class StrategyService:
    """
    Steps a strategy and the segment hold once per finished day of event time.

    A step reads the log, decides, and saves its whole result in one transaction. Only then are the
    registry, the rollout mode, and the published hold brought in line with the saved state. The
    same happens at every start. A crash at any point therefore repeats a step or finishes one, and
    never takes a different decision.

    Parameters
    ----------
    dataset : str
        Source.
    strategy : str
        Name in `LABEL_DRIVEN`.
    policy, hold_config : dict
        `configs/recovery_policy.yaml` and `configs/segment_hold.yaml` content.
    host : LiveHost
        Log, training, and models.
    traffic : ServedTraffic
        Reference days of the hold.
    redis_client : redis.Redis
        Rollout mode and held parts.
    log_path : Path
        `promotions.jsonl`.
    stop : threading.Event
        Set to stop the service.
    poll_s : float
        Seconds between checks for a finished day.
    rules : RuleKeeper or None
        Rules of reviewers, which are judged with every step and published beside the held parts.
    """

    def __init__(
        self,
        dataset: str,
        strategy: str,
        policy: dict[str, Any],
        hold_config: dict[str, Any],
        host: LiveHost,
        traffic: ServedTraffic,
        redis_client,
        log_path: Path,
        stop: threading.Event,
        poll_s: float = 5.0,
        rules: RuleKeeper | None = None,
    ):
        self.dataset = dataset
        self.rules = rules
        self.name = model_name(dataset)
        self.strategy = strategy
        self.policy = policy
        self.hold_config = hold_config
        self.host = host
        self.log = host.log
        self.registry = host.registry
        self.traffic = traffic
        self.redis = redis_client
        self.log_path = log_path
        self.stop = stop
        self.poll_s = poll_s
        self.edges = [float(edge) for edge in hold_config["band_edges"]]
        self.queue = ReviewQueue(self.log.engine, dataset)
        self.errors: dict[str, dict[str, float | int]] = {}
        self.keeper = None
        for kind in KINDS:
            # present from the start; `increase()` does not see the first count of a new series
            STRATEGY_ACTIONS.labels(dataset=dataset, kind=kind)

    # ----- start -----

    def load(self) -> bool:
        """
        Continue from the saved state, or start with the present champion.

        Returns
        -------
        o_ready : bool
            False while there is no champion or no event yet.
        """
        saved = self.log.load_state()
        if saved is not None and saved["strategy"] == self.strategy:
            keeper = LABEL_DRIVEN[self.strategy].resume(
                self.policy, self.host, saved["keeper"], self.host.load
            )
            self.host.serving = keeper.model.version, keeper.model.threshold, keeper.since_ms
            self.hold = SegmentHold(self.hold_config, len(self.log.segments))
            self.hold.restore(saved["hold"])
            self.now_ms, self.applied = saved["now_ms"], tuple(saved["applied"])
            self.errors = saved.get("errors", {})
            self.keeper = keeper
            return True
        champion = self.registry.get_alias(self.name, CHAMPION)
        first = self.log.next_day(0 if saved is None else saved["now_ms"])
        if champion is None or first is None:
            return False
        model = self.host.version(champion.version)
        self.now_ms, self.applied = first, (champion.version, champion.threshold)
        keeper = LABEL_DRIVEN[self.strategy](self.policy, self.host, model, first)
        self.hold = SegmentHold(self.hold_config, len(self.log.segments))
        self.hold.reset(first, self._reference(model, first))
        self.keeper = keeper
        self._save(first)
        logger.info("strategy_started", strategy=self.strategy, champion=champion.version)
        return True

    def _reference(self, model: Model, now_ms: int) -> np.ndarray:
        """Days that show the hold what is normal under this model."""
        days = self.traffic.per_day(model, now_ms)
        if len(days):
            return days
        # right after the bootstrap nothing has been scored yet; the first model brings its own
        parts = len(self.log.segments) * len(BANDS)
        known = self.host.first_traffic(model.version) or [[0] * parts]
        return np.array(known, dtype=np.int64).reshape(-1, parts)

    # ----- one day -----

    def step(self, day_ms: int) -> list[dict[str, Any]]:
        """
        Judge the serving model at the start of a day with what is known by then.

        Returns
        -------
        taken : list of dict
            Actions of the strategy and of the hold, as they were saved.
        """
        before_ms, self.host.o_deployed = self.now_ms, False
        actions = self.keeper.step(day_ms)
        verdicts = self.log.new_verdicts(self.edges)
        seen = len(self.hold.events)
        rows = self.host.read(before_ms, day_ms)
        self.errors = self._error_rates(rows)
        if self.host.o_deployed:
            # answers about another model say nothing about this one
            self.hold.reset(day_ms, self._reference(self.keeper.model, day_ms))
        else:
            self._count_reviews()
            part = part_of(rows.segment, rows.score, rows.threshold, self.edges)
            wrong = (rows.decision != rows.label).astype(np.int64)
            # another model can have decided part of the day, until an operator replaced it
            model = self.keeper.model
            counts = self.log.part_counts(
                before_ms, day_ms, self.edges, model.version, model.threshold
            )
            self.hold.step(
                day_ms,
                counts,
                (verdicts.part, verdicts.wrong),
                (rows.event_time, part, wrong, rows.weight),
            )
        taken = [self._plain(action) for action in actions]
        taken += [self._plain(self._described(event)) for event in self.hold.events[seen:]]
        ends = self.rules.due(day_ms) if self.rules is not None else []
        taken += [self._plain(end.action(day_ms)) for end in ends]
        self.now_ms = day_ms
        self._save(day_ms, taken, verdicts.event_ids, ends)
        for action in taken:
            STRATEGY_ACTIONS.labels(dataset=self.dataset, kind=action["kind"]).inc()
            logger.info("strategy_action", **{k: action[k] for k in ("kind", "reason")})
        STRATEGY_DAY.labels(dataset=self.dataset).set(day_ms / 1000)
        return taken

    def _error_rates(self, rows: LabelledBy) -> dict[str, dict[str, float | int]]:
        """
        Error rates of the serving model on newly labelled events, with the limits of the strategy.

        A class without a labelled event is left out.
        """
        model, limits, rates = self.keeper.model, self.policy["limits"], {}
        own = rows.take((rows.model == model.version) & (rows.threshold == model.threshold))
        for name, label, limit in (
            ("false_alarms", NORMAL, float(limits["false_alarm_rate"])),
            ("missed", ATTACK, 1 - model.recall + float(limits["recall_drop"])),
        ):
            decision = own.decision[own.label == label]
            if len(decision):
                rate = Rate(int((decision != label).sum()), len(decision))
                rates[name] = {**rate.as_dict(), "limit": limit}
        return rates

    def _count_reviews(self) -> None:
        """Tell every open hold how many of its events have gone to review."""
        for part, held in self.hold.holds.items():
            sent = self.log.reviews_per_part(held.since_ms, self.edges)
            held.sent = int(sent[part])

    def _described(self, event) -> Action:
        """An event of the hold as an action, with the name of its part."""
        evidence = {"part": part_name(event.part, self.log.segments), **event.evidence}
        return Action(event.at_ms, event.kind, event.reason, evidence)

    @staticmethod
    def _plain(action: Action) -> dict[str, Any]:
        return {"kind": action.kind, "reason": action.reason, "evidence": action.evidence}

    def _save(self, now_ms: int, taken=(), used=(), ends: Sequence[RuleEnd] = ()) -> None:
        state = {
            "strategy": self.strategy,
            "now_ms": now_ms,
            "applied": list(self.applied),
            "keeper": self.keeper.state(),
            "hold": self.hold.state(),
            # only for people who look at the state
            "errors": self.errors,
            "about": self.host.about(self.keeper.model.version),
        }

        def end_rules(connection) -> None:
            if ends:
                self.rules.end(connection, ends, int(time.time() * 1000), now_ms)

        self.log.save_step(now_ms, state, taken, used, end_rules)

    # ----- registry, rollout mode, held parts -----

    def reconcile(self) -> None:
        """
        Bring everything outside the log in line with the saved state; can be repeated at any time.

        A champion that is neither the wanted one nor the one that this service set last was put
        there by a person, for example with `make rollback`. The strategy accepts it and goes on
        from there.
        """
        champion = self.registry.get_alias(self.name, CHAMPION)
        if champion is None:
            raise RuntimeError(f"{self.name} has no champion alias")
        wanted = self.keeper.model.version, self.keeper.model.threshold
        current = champion.version, champion.threshold
        if current not in (wanted, self.applied):
            self._accept(champion.version)
        elif current != wanted:
            self._change_champion(champion.version)
        if self.applied != (self.keeper.model.version, self.keeper.model.threshold):
            self.applied = self.keeper.model.version, self.keeper.model.threshold
            self._save(self.now_ms)
        self._set_shadow()
        cap = float(self.hold_config["cap"])
        publish_held(self.redis, self.dataset, self.now_ms, self.hold.left(), cap, self.edges)
        if self.rules is not None:
            self.rules.publish(self.redis)
        HELD_PARTS.labels(dataset=self.dataset).set(len(self.hold.holds))
        REVIEWS_OPEN.labels(dataset=self.dataset).set(self.queue.count())

    def _change_champion(self, old: str) -> None:
        """Move the champion alias, or only the threshold of the present champion."""
        model = self.keeper.model
        previous = self.registry.get_alias(self.name, PREVIOUS)
        o_back = previous is not None and previous.version == model.version
        action = "threshold_reset" if model.version == old else "rollback" if o_back else "promote"
        # the log comes first: a crash in between writes the entry twice, but never loses it
        append_promotion(
            self.log_path,
            {
                "dataset": self.dataset,
                "action": action,
                "champion": model.version,
                "previous_champion": old,
                "threshold": model.threshold,
                "strategy": self.strategy,
            },
        )
        self.registry.set_threshold(self.name, model.version, model.threshold)
        if action == "promote":
            self.registry.set_alias(self.name, PREVIOUS, old)
        self.registry.set_alias(self.name, CHAMPION, model.version)
        if action == "rollback":
            self.registry.delete_alias(self.name, PREVIOUS)
        result = {"promote": "promoted", "rollback": "rolled_back"}.get(action, action)
        PROMOTIONS.labels(dataset=self.dataset, result=result).inc()
        logger.info("champion_changed", action=action, champion=model.version, previous=old)

    def _accept(self, version: str) -> None:
        """Go on with a champion that a person chose."""
        model = self.host.version(version)
        champion = self.registry.get_version(self.name, version)
        model = replace(model, threshold=champion.threshold)
        reason = f"version {version} was made champion outside the strategy"
        self.keeper.replace_model(model, self.now_ms)
        self.hold.reset(self.now_ms, self._reference(model, self.now_ms))
        self.applied = model.version, model.threshold
        taken = [{"kind": REPLACED, "reason": reason, "evidence": {"model": version}}]
        self._save(self.now_ms, taken)
        STRATEGY_ACTIONS.labels(dataset=self.dataset, kind=REPLACED).inc()
        logger.warning("champion_accepted", version=version)

    def _set_shadow(self) -> None:
        """Let the candidate of a trial, or the replaced model on probation, answer in shadow."""
        trial = self.keeper.trial or self.keeper.probation
        wanted = trial.candidate.version if trial else None
        challenger = self.registry.get_alias(self.name, CHALLENGER)
        if wanted is None:
            if challenger is not None:
                self.registry.delete_alias(self.name, CHALLENGER)
        elif challenger is None or challenger.version != wanted:
            self.registry.set_alias(self.name, CHALLENGER, wanted)
        mode = "champion_only" if wanted is None else "shadow"
        if self.redis.get(MODE_KEY.format(dataset=self.dataset)) != mode:
            admin.set_mode(self.redis, self.dataset, mode)
        self.host.forget({self.keeper.model.version, wanted or ""})

    # ----- loop -----

    def catch_up(self) -> int:
        """Step every finished day that has not been judged; returns how many there were."""
        steps = 0
        while not self.stop.is_set():
            closed, day_ms = self.log.closed_day(), self.log.next_day(self.now_ms + DAY_MS)
            if closed is None or day_ms is None or day_ms > closed:
                break
            self.step(day_ms)
            self.reconcile()
            steps += 1
        return steps

    def healthy(self) -> bool:
        """Liveness; an unreachable database or registry is retried, not fatal."""
        return not self.stop.is_set()

    def run(self) -> None:
        """Work until the service stops."""
        o_migrated = False
        while not self.stop.is_set():
            try:
                if not o_migrated:
                    migrate(self.log.engine)
                    o_migrated = True
                if self.keeper is None and not self.load():
                    self.stop.wait(self.poll_s)
                    continue
                self.reconcile()
                self.catch_up()
            except Stopped:
                break
            except Exception as exc:  # noqa: BLE001
                # the step was not saved, so what is in memory may be half of it: read it again
                self.keeper = None
                logger.error("strategy_step_failed", error=f"{type(exc).__name__}: {exc}"[:500])
            self.stop.wait(self.poll_s)
