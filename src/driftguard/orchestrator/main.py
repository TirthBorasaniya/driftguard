"""Orchestrator: runs the retraining strategy, and records or acts on drift events."""

import asyncio
import contextlib
import signal
import threading
import time
from collections.abc import Iterator
from typing import Any

from confluent_kafka import KafkaException
from sqlalchemy.exc import SQLAlchemyError

from driftguard.common.config import load_config
from driftguard.common.logging import configure_logging, get_logger
from driftguard.common.metrics import start_metrics_server
from driftguard.common.settings import get_settings
from driftguard.orchestrator.triggers import (
    RESULT_KEY,
    TriggerStore,
    handle_drift_event,
    note_drift_event,
    reconcile_runs,
)
from driftguard.recovery.strategies import DRIFT_SIGNALS, source_policy, strategy_name

# ============= Constants =============

logger = get_logger("orchestrator")
# pause before a drift event is stored again after the database has refused it
RETRY_S = 5.0


# ============= Prefect adapters =============


@contextlib.contextmanager
def prefect_server() -> Iterator[None]:
    """
    Make the Prefect client use the server in the settings.

    The client has settings of its own. If they hold no address it starts a temporary server in the
    calling process, which knows no deployment and no flow run, so that is switched off here.
    """
    from prefect.settings import (
        PREFECT_API_URL,
        PREFECT_SERVER_ALLOW_EPHEMERAL_MODE,
        temporary_settings,
    )

    server = {
        PREFECT_API_URL: get_settings().prefect_api_url,
        PREFECT_SERVER_ALLOW_EPHEMERAL_MODE: False,
    }
    with temporary_settings(server):
        yield


def submit_deployment(deployment: str, parameters: dict, idempotency_key: str | None = None) -> str:
    """
    Create a flow run of the deployment and return immediately (`timeout=0`).

    With an idempotency key, a second call returns the run of the first one.
    """
    from prefect.deployments import run_deployment

    with prefect_server():
        flow_run = run_deployment(
            name=deployment,
            parameters=parameters,
            timeout=0,
            as_subflow=False,
            idempotency_key=idempotency_key,
        )
    return str(flow_run.id)


def flow_run_state(flow_run_id: str) -> str | None:
    """Return the state type name of a flow run, or None if it cannot be read."""
    from prefect.client.orchestration import get_client

    async def _read() -> str | None:
        async with get_client() as client:
            run = await client.read_flow_run(flow_run_id)
            return run.state.type.value if run.state else None

    try:
        with prefect_server():
            return asyncio.run(_read())
    except Exception as exc:  # noqa: BLE001
        # the Prefect API may be briefly unavailable; the next reconcile pass retries
        logger.warning("flow_run_state_unavailable", flow_run_id=flow_run_id, error=str(exc))
        return None


# ============= Service =============


def build_strategy(name: str, settings, stop: threading.Event):
    """
    The service that runs a label-driven strategy.

    Raises
    ------
    ValueError
        If no decision log is configured.
    """
    from redis import Redis

    from driftguard.common.mlflow_client import MlflowRegistry
    from driftguard.data.registry import dataset_config, feature_names
    from driftguard.decisions.live import LiveLog
    from driftguard.decisions.tables import connect
    from driftguard.features.offline import OfflineStore, offline_tables
    from driftguard.orchestrator.runs import TrainingRuns
    from driftguard.orchestrator.strategy import (
        LiveHost,
        ServedTraffic,
        StrategyService,
        labels_stored,
    )
    from driftguard.recovery.segments import Segmenter
    from driftguard.rules.book import RuleBook
    from driftguard.rules.keeper import RuleKeeper

    url = settings.decision_log_url.get_secret_value()
    if not url:
        raise ValueError(
            f"the {name} strategy reads labelled decisions and needs DECISION_LOG_URL; "
            f"set RETRAIN_STRATEGY={DRIFT_SIGNALS} to run without a decision log"
        )
    dataset = settings.dataset
    policy, hold, retrain, model, rules = (
        load_config(settings.config_path(f"{file}.yaml")).data
        for file in ("recovery_policy", "segment_hold", "retrain", "model", "rules")
    )
    policy = source_policy(policy, dataset)
    segmenter = Segmenter.from_config(dataset_config(dataset).data, feature_names(dataset))
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    registry = MlflowRegistry(settings.mlflow_tracking_uri)
    log = LiveLog(connect(url), dataset, segmenter.names)
    offline = OfflineStore(settings.offline_store_dir)
    runs = TrainingRuns(
        dataset,
        registry,
        redis,
        submit=lambda parameters, key: submit_deployment(retrain["deployment"], parameters, key),
        state_of=flow_run_state,
        result_of=lambda trigger_id: redis.get(RESULT_KEY.format(trigger_id=trigger_id)),
        complete=lambda now_ms: labels_stored(offline, log, now_ms),
        stop=stop,
    )
    traffic = ServedTraffic(
        offline,
        dataset,
        offline_tables(dataset),
        segmenter,
        hold["band_edges"],
        int(hold["reference_days"]),
    )
    return StrategyService(
        dataset,
        name,
        policy,
        hold,
        LiveHost(dataset, log, registry, runs, policy, int(model["seed"])),
        traffic,
        redis,
        settings.promotions_log_path,
        stop,
        rules=RuleKeeper(RuleBook(log.engine, dataset, rules)),
    )


class OrchestratorService:
    """
    Consumes `drift.events` and records them.

    With the drift-signal strategy an event also submits a retraining run. A label-driven strategy
    runs beside this service, and drift events are then only a record of what the monitor saw. They
    go to the decision log as well, which such a strategy needs anyway, and the review API shows
    them.
    """

    def __init__(self, strategy: str = DRIFT_SIGNALS):
        from confluent_kafka import Consumer
        from redis import Redis

        from driftguard.common.kafka import consumer_config
        from driftguard.data.schemas import topic_name
        from driftguard.data.serde import TopicSerde, registry_client

        self.strategy = strategy
        self.settings = get_settings()
        self.config = load_config(self.settings.config_path("retrain.yaml"))
        self.store = TriggerStore(self.settings.orchestrator_db_path)
        self.redis = Redis.from_url(self.settings.redis_url, decode_responses=True)
        self.consumer = Consumer(
            consumer_config(
                self.settings.kafka_bootstrap_servers, "driftguard-orchestrator", "orchestrator"
            )
        )
        self.consumer.subscribe([topic_name("drift")])
        self.serde = TopicSerde(registry_client(self.settings.schema_registry_url), "drift")
        self.log = self._decision_log()
        self._running = True

    def _decision_log(self):
        """The decision log; None for the drift-signal strategy, which must not wait for one."""
        from driftguard.decisions.live import LiveLog
        from driftguard.decisions.tables import connect

        if self.strategy == DRIFT_SIGNALS:
            return None
        url = self.settings.decision_log_url.get_secret_value()
        return LiveLog(connect(url), self.settings.dataset, [])

    def _keep(self, event: dict[str, Any]) -> None:
        """Store a drift event of this source; while the database is down it waits here."""
        if self.log is None or event["dataset"] != self.log.source:
            return
        while self._running:
            try:
                self.log.add_drift_event(event)
                return
            except SQLAlchemyError as exc:
                logger.error("drift_event_not_stored", error=type(exc).__name__)
                time.sleep(RETRY_S)

    def _commit(self, message) -> None:
        """
        Mark a message as handled.

        After a wait longer than the poll interval the group has dropped this consumer. It joins
        again, and the message arrives once more.
        """
        try:
            self.consumer.commit(message=message, asynchronous=False)
        except KafkaException as exc:
            logger.warning("drift_commit_refused", error=str(exc))

    def healthy(self) -> bool:
        """Liveness for `/healthz`."""
        return self._running

    def stop(self, *_args: object) -> None:
        """Stop after the current poll."""
        self._running = False

    def _submit(self, parameters: dict) -> str:
        return submit_deployment(self.config["deployment"], parameters)

    def run(self) -> None:
        """Handle drift events and reconcile run states every `status_poll_s` seconds."""
        last_reconcile = 0.0
        while self._running:
            message = self.consumer.poll(1.0)
            if message is not None and not message.error():
                try:
                    event = self.serde.deserialize(message.value())
                except Exception as exc:  # noqa: BLE001
                    # a poison drift record would otherwise crash-loop the service; skip it
                    logger.error("drift_event_undecodable", error=type(exc).__name__)
                    self._commit(message)
                    continue
                self._keep(event)
                if self.strategy == DRIFT_SIGNALS:
                    outcome = handle_drift_event(event, self.store, self.redis, self._submit)
                else:
                    outcome = note_drift_event(event, self.store)
                logger.info(
                    "drift_event_handled",
                    window_id=event["window_id"],
                    trigger_id=outcome.trigger_id,
                    status=outcome.status,
                    flow_run_id=outcome.flow_run_id,
                )
                self._commit(message)
            if time.monotonic() - last_reconcile >= float(self.config["status_poll_s"]):
                reconcile_runs(
                    self.store,
                    flow_run_state,
                    lambda tid: self.redis.get(RESULT_KEY.format(trigger_id=tid)),
                )
                last_reconcile = time.monotonic()
        self.consumer.close()


def main() -> None:
    """Entry point `python -m driftguard.orchestrator.main`: drift events and the strategy."""
    settings = get_settings()
    configure_logging("orchestrator", settings.log_level)
    config = load_config(settings.config_path("retrain.yaml")).data
    name = strategy_name(config, settings.retrain_strategy)
    logger.info("retraining_strategy", strategy=name)
    service, stop = OrchestratorService(name), threading.Event()
    if name == DRIFT_SIGNALS:
        from driftguard.orchestrator.rollout import RolloutService

        controller = RolloutService(settings.dataset)
        stop_controller = controller.stop
    else:
        controller = build_strategy(name, settings, stop)
        stop_controller = stop.set
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: (service.stop(), stop_controller()))
    thread = threading.Thread(target=controller.run, name="strategy", daemon=True)
    thread.start()
    # the strategy runs in a thread; its death must turn the health check red
    start_metrics_server(
        settings.metrics_port,
        lambda: service.healthy() and controller.healthy() and thread.is_alive(),
    )
    service.run()
    # a step that waits for a training run gives up at once and is repeated after the restart
    thread.join(timeout=30)


if __name__ == "__main__":
    main()
