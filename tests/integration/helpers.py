"""Helpers for tests that run against the Docker Compose stack (never run in unit CI)."""

import contextlib
import subprocess
import time
import uuid
from collections.abc import Callable, Iterator

import httpx
import pandas as pd
import pytest

from driftguard.common.kafka import consumer_config, producer_config
from driftguard.common.metrics import scrape_metric
from driftguard.common.settings import Settings, get_settings
from driftguard.data.registry import feature_names
from driftguard.data.schemas import topic_name
from driftguard.data.serde import TopicSerde, registry_client
from driftguard.data.synthetic import synthetic_flows
from driftguard.producer.replay import run_replay

# ============= Constants =============

DATASET = "cicids2017"


# ============= Stack =============


class StackNotReadyError(RuntimeError):
    """A service that the tests need does not answer."""


def stack_addresses() -> dict[str, str]:
    """Published addresses of the Compose stack, the defaults of the settings, per variable."""
    fields = Settings.model_fields.values()
    return {field.alias: field.default for field in fields if "localhost" in str(field.default)}


@contextlib.contextmanager
def local_stack() -> Iterator[None]:
    """
    Point the settings at the Compose stack on this machine once all of its services answer.

    The tests kill and restart its containers, so they must talk to them as well. An address in an
    older `.env`, or in the shell of another project, would send them somewhere else.

    Raises
    ------
    StackNotReadyError
        If a service does not answer.
    """
    try:
        with pytest.MonkeyPatch.context() as patch:
            for variable, address in stack_addresses().items():
                patch.setenv(variable, address)
            get_settings.cache_clear()
            settings = get_settings()
            for url in (
                f"{settings.serving_url}/readyz",
                f"{settings.reviews_url}/readyz",
                f"{settings.mlflow_tracking_uri}/health",
                f"{settings.prefect_api_url}/health",
                f"{settings.schema_registry_url}/subjects",
                "http://localhost:9101/healthz",
                "http://localhost:9103/healthz",
            ):
                try:
                    httpx.get(url, timeout=5).raise_for_status()
                except httpx.HTTPError as exc:
                    raise StackNotReadyError(f"{url}: {exc}") from exc
            yield
    finally:
        get_settings.cache_clear()


def compose(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run `docker compose <args>` from the repository root."""
    return subprocess.run(["docker", "compose", *args], check=check, capture_output=True, text=True)


def wait_for(predicate: Callable[[], bool], timeout_s: float, interval_s: float = 1.0) -> bool:
    """Poll until `predicate()` is true or the timeout elapses."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return False


def metric_value(url: str, name: str, **labels: str) -> float:
    """Sum a Prometheus metric from a `/metrics` endpoint, filtered by labels."""
    return scrape_metric(url, name, **labels)


def log_rows(query: str, event_ids: list[str] | None = None) -> list[list[str]]:
    """
    Rows of a query on the decision log, run with psql inside the database container.

    The database is not published to the host. `event_ids` are loaded into a temporary table
    `wanted` first, because thousands of ids do not fit into a command line.
    """
    script = ""
    if event_ids is not None:
        ids = "\n".join(event_ids)
        script = "CREATE TEMP TABLE wanted (event_id text PRIMARY KEY);\nCOPY wanted FROM STDIN;\n"
        script += f"{ids}\n\\.\n"
    psql = ["psql", "-U", "driftguard", "-d", "driftguard", "-v", "ON_ERROR_STOP=1", "-qAt"]
    done = subprocess.run(
        ["docker", "compose", "exec", "-T", "postgres", *psql, "-F", "\t"],
        input=f"{script}{query};\n",
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.split("\t") for line in done.stdout.splitlines() if line]


# ============= Producing and collecting =============


def produce(
    frame: pd.DataFrame,
    duplicate_rate: float = 0.0,
    rate_eps: float | None = None,
    seed: int = 1,
    label_coverage: float = 1.0,
) -> dict:
    """
    Produce flows, and a little later the labels of this share of them; returns stats.

    The next model learns from every label, also in a test that runs after this one.
    """
    from confluent_kafka import Producer

    settings = get_settings()
    client = registry_client(settings.schema_registry_url)
    flows, labels = TopicSerde(client, "flows", DATASET), TopicSerde(client, "labels", DATASET)
    name = f"it-{uuid.uuid4().hex[:8]}"
    producer = Producer(producer_config(settings.kafka_bootstrap_servers, name))
    speed = (
        {"mode": "fixed_rate", "rate_eps": rate_eps, "burst": rate_eps}
        if rate_eps
        else {"mode": "max"}
    )
    config = {
        "speed": speed,
        "label_delay_min": 100,
        "label_delay_max": 500,
        "label_coverage": label_coverage,
        "duplicate_rate": duplicate_rate,
        "seed": seed,
        "flush_every": 1000,
    }

    def send(topic, key, value):
        producer.produce(topic, key=key.encode(), value=value)
        producer.poll(0)

    stats = run_replay(
        frame,
        DATASET,
        config,
        send,
        flows.serialize,
        labels.serialize,
        flows.topic,
        labels.topic,
        flush=lambda: producer.flush(30),
    )
    return stats.as_dict()


def produce_synthetic(
    n_events: int, duplicate_rate: float, rate_eps: float | None = None, seed: int = 1
) -> tuple[list[str], dict]:
    """Produce synthetic flows (unique ids per call) with their labels; returns ids and stats."""
    frame = synthetic_flows(DATASET, n_events, seed=seed, id_tag=f"-{uuid.uuid4().hex[:8]}")
    return frame["event_id"].tolist(), produce(frame, duplicate_rate, rate_eps, seed)


def collect_predictions(event_ids: set[str], timeout_s: float = 300.0) -> list[dict]:
    """Read `predictions.v1` from the beginning with a fresh group; return records for the ids."""
    from confluent_kafka import Consumer

    settings = get_settings()
    serde = TopicSerde(registry_client(settings.schema_registry_url), "predictions")
    consumer = Consumer(
        consumer_config(
            settings.kafka_bootstrap_servers, f"it-collect-{uuid.uuid4().hex}", "it-collect"
        )
    )
    consumer.subscribe([topic_name("predictions")])
    found, seen = [], set()
    deadline, idle_since = time.monotonic() + timeout_s, time.monotonic()
    while time.monotonic() < deadline:
        messages = consumer.consume(num_messages=5000, timeout=1.0)
        if not messages and seen >= event_ids and time.monotonic() - idle_since > 15:
            break
        for message in messages:
            if message.error():
                continue
            idle_since = time.monotonic()
            record = serde.deserialize(message.value())
            if record["event_id"] in event_ids:
                found.append(record)
                seen.add(record["event_id"])
    consumer.close()
    return found


def collect_dlq(source_offsets_after: int | None = None, timeout_s: float = 60.0) -> list[dict]:
    """Read the DLQ from the beginning; return headers of each record."""
    from confluent_kafka import Consumer

    settings = get_settings()
    consumer = Consumer(
        consumer_config(settings.kafka_bootstrap_servers, f"it-dlq-{uuid.uuid4().hex}", "it-dlq")
    )
    consumer.subscribe([topic_name("dlq")])
    records, deadline = [], time.monotonic() + timeout_s
    idle = 0
    while time.monotonic() < deadline and idle < 10:
        messages = consumer.consume(num_messages=1000, timeout=1.0)
        idle = 0 if messages else idle + 1
        for message in messages:
            if message.error():
                continue
            headers = {k: v.decode() for k, v in (message.headers() or [])}
            headers["key"] = (message.key() or b"").decode(errors="replace")
            records.append(headers)
    consumer.close()
    return records


def features() -> list[str]:
    """Flow feature names."""
    return feature_names(DATASET)
