"""The live services in one process: real code on SQLite with fakes for what runs beside them."""

import json
import threading
from collections import Counter, defaultdict
from types import SimpleNamespace

import fakeredis
import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from driftguard.common.clock import DAY_MS
from driftguard.common.config import load_config
from driftguard.common.mlflow_client import CHAMPION, model_name
from driftguard.common.settings import REPO_ROOT
from driftguard.consumer.dlq import DeadLetterQueue
from driftguard.consumer.idempotency import IdempotencyStore
from driftguard.consumer.main import BatchProcessor, Message
from driftguard.consumer.scoring import ScoreResponse
from driftguard.consumer.sinks import FeatureSink
from driftguard.consumer.validation import FlowValidator
from driftguard.data.registry import dataset_config, feature_names, stream_features_enabled
from driftguard.decisions.live import LiveLog
from driftguard.decisions.reviews import ReviewQueue
from driftguard.decisions.tables import migrate
from driftguard.decisions.writer import DECISIONS, LABELS, DecisionWriter
from driftguard.features.offline import OfflineStore, offline_tables
from driftguard.orchestrator.runs import TrainingRuns
from driftguard.orchestrator.strategy import (
    LiveHost,
    ServedTraffic,
    StrategyService,
    labels_stored,
)
from driftguard.recovery.held import ReviewRouter, review_router
from driftguard.recovery.segments import Segmenter
from driftguard.rules.book import RuleBook
from driftguard.rules.keeper import RuleKeeper
from driftguard.rules.live import RuleChecker
from driftguard.serving.model_store import ModelStore
from driftguard.serving.router import Router
from driftguard.streamfeatures.keys import HostKeyer
from driftguard.streamfeatures.push import BehaviorSink
from driftguard.streamfeatures.windows import StreamFeatureComputer
from driftguard.training.deps import model_features
from driftguard.training.flow import STATUS_REGISTERED
from driftguard.training.recipe import RecipeDeps, first_model, run_recipe, store_history
from driftguard.training.validate import ValidationReport
from driftguard.training.window import recent_labelled

from .fakes import FakeRegistry

DATASET = "kyoto"
FEATURES = feature_names(DATASET)
# seconds of behavioural features need a salt for the hashed hosts
SALT = "salt-for-tests-only-0123"


class Killed(BaseException):
    """The process dies; nothing in it can catch this."""


class Chaos:
    """
    Kills a process around every call that has an effect outside it.

    The first time a call is made, the process dies before it takes effect; the second time it dies
    right after; from the third time on the call goes through. Calls are told apart by their name
    and arguments, so a restarted process meets the same two deaths at the next new call.
    """

    def __init__(self):
        self.seen = Counter()
        self.deaths = 0

    def wrap(self, target, *names, moment=lambda: None):
        """
        Put every named method of an object under threat.

        `moment()` tells calls with the same arguments apart, for example by the committed offsets.
        """
        for name in names:
            setattr(target, name, self._deadly(name, getattr(target, name), moment))

    def _deadly(self, name, call, moment):
        def threatened(*args, **kwargs):
            # large arguments, such as the state of a step, do not identify the call
            key = name, repr([a for a in args if isinstance(a, int | float | str)]), moment()
            self.seen[key] += 1
            if self.seen[key] == 1:
                self.deaths += 1
                raise Killed(f"before {name}")
            result = call(*args, **kwargs)
            if self.seen[key] == 2:
                self.deaths += 1
                raise Killed(f"after {name}")
            return result

        return threatened


class Topic:
    """One Kafka topic whose only partition is read from the last committed offset."""

    def __init__(self):
        self.records = []
        self.committed = 0


class TopicConsumer:
    """Consumer of several topics in one group; a new one starts at the committed offsets."""

    def __init__(self, topics):
        self.topics = topics
        self.position = {name: topic.committed for name, topic in topics.items()}

    def consume(self, num_messages, timeout=0.0):
        out = []
        for name, topic in self.topics.items():
            first = self.position[name]
            for offset, record in enumerate(topic.records[first : first + num_messages], first):
                out.append(
                    SimpleNamespace(
                        error=lambda: None,
                        topic=lambda name=name: name,
                        partition=lambda: 0,
                        offset=lambda offset=offset: offset,
                        value=lambda record=record: record,
                    )
                )
            self.position[name] = min(first + num_messages, len(topic.records))
        return out

    def commit(self, asynchronous=False):
        for name, topic in self.topics.items():
            topic.committed = self.position[name]


class RouterClient:
    """The scoring client of the consumer, without HTTP between it and the serving router."""

    shadow_timeout_s = 5.0

    def __init__(self, router):
        self.router = router

    @property
    def last_mode(self):
        """The real client learns the mode from the last response, one request later."""
        return self.router.state().mode

    @staticmethod
    def _split(chunk):
        return [event_id for event_id, _ in chunk], np.array([v for _, v in chunk], np.float32)

    def score(self, chunk, names):
        ids, matrix = self._split(chunk)
        response = self.router.score(ids, names, matrix)
        return ScoreResponse(response["rollout_mode"], response["results"], response["latency_ms"])

    def score_shadow(self, chunk, names):
        ids, matrix = self._split(chunk)
        response = self.router.score_shadow(ids, names, matrix)
        if response is None:
            return None
        scores = {item["event_id"]: item["score"] for item in response["results"]}
        return {"model_version": response["model_version"], "scores": scores}


class LiveStack:
    """
    Consumer, decision writer, serving router, and strategy service over shared stores.

    `restart_*` drops a service with everything it had in memory and starts it again.
    """

    chaos = None

    def __init__(
        self,
        folder,
        strategy,
        policy,
        hold,
        model_config,
        seed,
        dataset=DATASET,
        o_threads=False,
        novelty=None,
        o_groups=True,
    ):
        self.strategy, self.policy, self.hold, self.seed = strategy, policy, hold, seed
        self.novelty = novelty
        # without groups every event asks for itself, whatever the config of the source says
        self.router_of = review_router if o_groups else ReviewRouter
        self.dataset, self.name = dataset, model_name(dataset)
        self.tables, self.features = offline_tables(dataset), model_features(dataset)
        self.model_config = {**model_config, "seed": seed}
        # the API under test answers from other threads
        options = {"connect_args": {"check_same_thread": False}} if o_threads else {}
        self.engine = create_engine(f"sqlite:///{folder / 'log.db'}", **options)
        migrate(self.engine)
        self.folder = folder
        self.redis = fakeredis.FakeRedis(decode_responses=True)
        self.registry = FakeRegistry()
        self.offline = OfflineStore(folder / "offline")
        self.topics = {"predictions": Topic(), "labels": Topic()}
        self.segmenter = Segmenter.from_config(dataset_config(dataset).data, self.features)
        self.trained: list[str] = []
        self.results: dict[str, str] = {}
        self.queue = ReviewQueue(self.engine, dataset)
        config = load_config(REPO_ROOT / "configs" / "rules.yaml").data
        self.rules = RuleBook(self.engine, dataset, config)

    # ----- services -----

    def bootstrap(self, frame, known):
        """First model from the rows of the history whose label is `known`, and the first start."""
        configs = self.policy, self.hold, self.model_config, 1000, self.novelty
        trained, *_ = first_model(frame[known], self.dataset, self.features, *configs)
        store_history(frame, self.offline, self.dataset, self.tables, self.policy["training"])
        tags = {**trained.limits(), "trigger_id": "bootstrap"}
        version = self.registry.register(self.dataset, trained.artifacts(), tags)
        self.registry.set_alias(self.name, CHAMPION, version)
        self.start_serving()
        self.start_consumer()
        self.start_writer()
        self.start_strategy()

    def start_serving(self):
        self.models = ModelStore(self.registry, self.dataset, warmup_rows=1)
        self.models.refresh()
        self.router = Router(self.models, self.redis, self.dataset, state_ttl_s=0.0)

    def behaviour(self):
        """Computer of the behavioural features, or None for a source without them."""
        if not stream_features_enabled(self.dataset):
            return None
        config = load_config(REPO_ROOT / "configs" / "stream_features.yaml").data
        return StreamFeatureComputer(self.redis, HostKeyer(SALT), config, self.dataset)

    def start_consumer(self, owner="consumer"):
        computer = self.behaviour()
        self.processor = BatchProcessor(
            dataset=self.dataset,
            deserialize=json.loads,
            validator=FlowValidator(self.dataset),
            idempotency=IdempotencyStore(self.redis, owner),
            sink=FeatureSink(self.dataset, self.offline, None),
            scorer=RouterClient(self.router),
            dlq=DeadLetterQueue(lambda topic, **kw: None, self.dataset),
            emit_prediction=self.topics["predictions"].records.append,
            flush=lambda: None,
            stream_features=computer.compute if computer else None,
            batch_size=64,
            behavior_sink=BehaviorSink(self.dataset, self.offline, None) if computer else None,
            reviews=self.router_of(self.redis, self.dataset, float(self.hold["cap"])),
            host_key=HostKeyer(SALT).key if computer else None,
            rules=RuleChecker(self.redis, self.dataset, float(self.rules.config["sample"])),
        )

    def start_writer(self):
        streams = {
            "predictions": (DECISIONS, dict),
            "labels": (LABELS, dict),
        }
        log = LiveLog(self.engine, self.dataset, self.segmenter.names)
        consumer = TopicConsumer(self.topics)
        if self.chaos:
            offsets = {"moment": lambda: tuple(t.committed for t in self.topics.values())}
            self.chaos.wrap(log, "store", **offsets)
            self.chaos.wrap(consumer, "commit", **offsets)
        self.writer = DecisionWriter(consumer, streams, log, batch_size=700)

    def start_strategy(self):
        stop = threading.Event()
        log = LiveLog(self.engine, self.dataset, self.segmenter.names)
        if self.chaos:
            self.chaos.wrap(log, "save_step")
        runs = TrainingRuns(
            self.dataset,
            self.registry,
            self.redis,
            submit=self._run_flow,
            state_of=lambda run_id: "COMPLETED",
            result_of=self.results.get,
            complete=lambda now_ms: labels_stored(self.offline, log, now_ms),
            stop=stop,
            poll_s=0.0,
        )
        edges = self.hold["band_edges"]
        traffic = ServedTraffic(
            self.offline,
            self.dataset,
            self.tables,
            self.segmenter,
            edges,
            int(self.hold["reference_days"]),
        )
        self.service = StrategyService(
            self.dataset,
            self.strategy,
            self.policy,
            self.hold,
            LiveHost(self.dataset, log, self.registry, runs, self.policy, self.seed),
            traffic,
            self.redis,
            self.folder / "promotions.jsonl",
            stop,
            poll_s=0.0,
            rules=RuleKeeper(self.rules),
        )

    def _run_flow(self, parameters, key):
        """The Prefect flow; a repeated key returns the run that exists."""
        if key in self.trained:
            return key
        self.trained.append(key)
        recipe = self.policy["training"]
        deps = RecipeDeps(
            registry=self.registry,
            build_window=lambda end_ms: recent_labelled(
                self.offline,
                self.dataset,
                end_ms,
                int(recipe["window_days"]),
                int(recipe["max_rows_per_class"]),
                self.tables,
            ),
            validator=SimpleNamespace(validate=lambda frame: ValidationReport(True, [], 1)),
            report_status=self.results.__setitem__,
            policy=self.policy,
            model_config=self.model_config,
            reference_max_rows=1000,
            features=self.features,
            segmenter=self.segmenter,
            novelty=self.novelty,
        )
        assert run_recipe(parameters, deps)["status"] in (STATUS_REGISTERED, "rejected")
        return key

    # ----- traffic -----

    def score(self, records, batch=200):
        """Score flow records in poll batches."""
        for first in range(0, len(records), batch):
            self.processor.process(self.messages(records[first : first + batch]))

    @staticmethod
    def messages(records):
        return [
            Message(r["event_id"].encode(), json.dumps(r).encode(), "flows", 0, i)
            for i, r in enumerate(records)
        ]

    def write(self):
        """Copy everything that is new in the topics into the log; restart a writer that died."""
        while True:
            try:
                while messages := self.writer.consumer.consume(self.writer.batch_size):
                    self.writer.write(messages)
                return
            except Killed:
                self.start_writer()

    def send_labels(self, labels):
        """Labels reach their topic and, through the label sink, the offline store."""
        if not labels:
            return
        self.topics["labels"].records += labels
        frame = pd.DataFrame(labels)
        frame["label_timestamp"] = pd.to_datetime(frame["label_time"], unit="ms", utc=True)
        self.offline.append(self.dataset, "labels", frame)

    def step(self, now_ms):
        """
        What the strategy service does once a day is over, and what serving does after it.

        A service that dies is started again and goes on from what it had saved.
        """
        while True:
            try:
                if self.service.keeper is None:
                    assert self.service.load()
                if now_ms > self.service.now_ms:
                    self.service.step(now_ms)
                self.service.reconcile()
                break
            except Killed:
                self.start_strategy()
        self.models.refresh()

    def threaten(self):
        """From now on the strategy and the writer die around everything they do to the outside."""
        self.chaos = Chaos()
        names = ("set_alias", "delete_alias", "set_threshold")
        self.chaos.wrap(self.registry, *names, moment=lambda: self.service.now_ms)
        self.chaos.wrap(self, "_run_flow")
        self.chaos.wrap(self.redis, "set")
        self.start_strategy()
        self.start_writer()
        return self.chaos

    def answer_reviews(self, label_of):
        """Reviewers who are right about the newest event of a group answer every question."""
        for group in self.queue.waiting(limit=10_000):
            verdict = label_of[group["newest_event"]]
            self.queue.answer(group["id"], verdict, group["question"], "test", 1)


def history(stream):
    """The events before the start of a replay stream as a history frame for the bootstrap."""
    rows = np.arange(stream.start)
    frame = pd.DataFrame(stream.x[rows], columns=FEATURES)
    frame.insert(0, "event_id", [f"e{i:08d}" for i in rows])
    return frame.assign(
        event_time=stream.event_time[rows],
        label=stream.label[rows],
        label_family="",
        label_time=stream.label_time[rows],
    )


def stream_records(stream):
    """
    Flow and label messages per day of a replay stream, in the order in which they arrive.

    Event ids sort like stream positions, so that ties in time break the same way in both.
    """
    days = defaultdict(lambda: ([], []))
    for i in range(stream.start, len(stream.label)):
        record = {
            "event_id": f"e{i:08d}",
            "dataset": DATASET,
            "source_file": "test",
            "row_index": i,
            "event_time": int(stream.event_time[i]),
            **dict(zip(FEATURES, (float(v) for v in stream.x[i]), strict=True)),
        }
        days[int(stream.event_time[i]) // DAY_MS][0].append(record)
    known = np.flatnonzero(stream.label_time <= stream.event_time[-1])
    for i in known[np.argsort(stream.label_time[known], kind="stable")]:
        if i < stream.start:
            continue
        label = {
            "event_id": f"e{i:08d}",
            "label": int(stream.label[i]),
            "label_family": "",
            "label_time": int(stream.label_time[i]),
        }
        # labels with a time up to midnight are known when the next day starts
        days[(int(stream.label_time[i]) - 1) // DAY_MS][1].append(label)
    return dict(sorted(days.items()))
