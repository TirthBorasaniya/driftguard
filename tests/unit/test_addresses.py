"""Every program talks to the servers in the settings, never to one that a library starts."""

import json
import os
import re
import uuid

import httpx
import pytest
import yaml

from driftguard.common.mlflow_client import MlflowRegistry
from driftguard.common.settings import REPO_ROOT, Settings, get_settings
from driftguard.orchestrator import main as orchestrator
from tests.integration.helpers import StackNotReadyError, local_stack, stack_addresses

pytestmark = pytest.mark.unit
# what an .env of the first version leaves behind: a database file, and no address for Prefect
OLD_TRACKING_URI = "sqlite:///mlruns/mlflow.db"
PUBLISHED = {
    "KAFKA_BOOTSTRAP_SERVERS": "kafka",
    "SCHEMA_REGISTRY_URL": "schema-registry",
    "REDIS_URL": "redis",
    "MLFLOW_TRACKING_URI": "mlflow",
    "PREFECT_API_URL": "prefect-server",
    "SERVING_URL": "serving",
    "REVIEWS_URL": "reviews",
    "PROMETHEUS_URL": "prometheus",
}
MLFLOW = stack_addresses()["MLFLOW_TRACKING_URI"]


# ----- Prefect -----


class PrefectServer:
    """Answers the real Prefect client in place of the network and keeps what it was asked."""

    def __init__(self, monkeypatch, url):
        self.asked: list[tuple[str, str]] = []
        self.runs: dict[str, dict] = {}
        self.deployment = {"id": str(uuid.uuid4()), "flow_id": str(uuid.uuid4()), "name": "d"}
        server = self

        async def handle(_transport, request):
            return server.answer(request)

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
        settings = Settings(_env_file=None, PREFECT_API_URL=url)
        monkeypatch.setattr(orchestrator, "get_settings", lambda: settings)

    def answer(self, request):
        path = request.url.path.removeprefix("/api")
        if path == "/csrf-token":
            return httpx.Response(422, json={"detail": "CSRF protection is disabled."})
        self.asked.append((request.method, str(request.url)))
        if path == "/deployments/name/retrain/retrain-on-drift":
            return httpx.Response(200, json=self.deployment)
        if path == f"/deployments/{self.deployment['id']}/create_flow_run":
            body = json.loads(request.content)
            run = {
                "id": str(uuid.uuid4()),
                "name": "run",
                "flow_id": self.deployment["flow_id"],
                "parameters": body["parameters"],
                "state": {"type": "SCHEDULED", "name": "Scheduled"},
            }
            return httpx.Response(201, json=self.runs.setdefault(body["idempotency_key"], run))
        for run in self.runs.values():
            if path == f"/flow_runs/{run['id']}":
                return httpx.Response(200, json=run)
        return httpx.Response(404, json={"detail": path})


def test_runs_are_submitted_to_and_read_from_the_prefect_server_in_the_settings(monkeypatch):
    """
    Regression: without `PREFECT_API_URL` in the environment the client ignored the settings and
    started a temporary server in the calling process, which knows no deployment.
    """
    monkeypatch.delenv("PREFECT_API_URL", raising=False)
    server = PrefectServer(monkeypatch, "http://prefect.test:4200/api")
    parameters = {"dataset": "cicids2017", "window_end_ms": 1}
    run_id = orchestrator.submit_deployment("retrain/retrain-on-drift", parameters, "day-1")
    assert orchestrator.submit_deployment("retrain/retrain-on-drift", {}, "day-1") == run_id
    assert server.runs["day-1"]["id"] == run_id
    assert server.runs["day-1"]["parameters"] == parameters
    assert orchestrator.flow_run_state(run_id) == "SCHEDULED"
    assert server.asked
    assert all(url.startswith("http://prefect.test:4200/api/") for _, url in server.asked)


def test_prefect_never_starts_a_server_of_its_own(monkeypatch):
    monkeypatch.delenv("PREFECT_API_URL", raising=False)
    server = PrefectServer(monkeypatch, "")
    with pytest.raises(ValueError, match="PREFECT_API_URL"):
        orchestrator.submit_deployment("retrain/retrain-on-drift", {})
    assert orchestrator.flow_run_state(str(uuid.uuid4())) is None
    assert server.asked == []


# ----- MLflow -----


@pytest.mark.parametrize("uri", [OLD_TRACKING_URI, "mlruns", "file:///tmp/mlruns", ""])
def test_the_registry_has_to_be_a_server(uri):
    """
    Regression: a database file opened a second, empty registry in the calling process, or failed
    inside MLflow with an error that did not say why.
    """
    with pytest.raises(ValueError, match="MLFLOW_TRACKING_URI") as error:
        MlflowRegistry(uri)
    assert MLFLOW in str(error.value)


def test_a_refused_registry_address_does_not_show_its_password():
    word = "not-to-be-shown"
    with pytest.raises(ValueError) as error:
        MlflowRegistry(f"postgresql://user:{word}@db/mlflow")
    assert word not in str(error.value) and "postgresql" in str(error.value)


# ----- tests against the Compose stack -----


def test_default_addresses_are_the_published_ports_of_the_compose_stack():
    services = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text())["services"]
    addresses = stack_addresses()
    assert addresses.keys() == PUBLISHED.keys()
    for variable, address in addresses.items():
        port = re.search(r"localhost:(\d+)", address).group(1)
        published = [entry.split(":")[1] for entry in services[PUBLISHED[variable]]["ports"]]
        assert port in published, variable
    # on a Mac the AirPlay receiver listens on 5000 and 7000
    ports = [
        entry.split(":")[1] for service in services.values() for entry in service.get("ports", [])
    ]
    assert not {"5000", "7000"} & set(ports)


@pytest.fixture
def old_environment(monkeypatch):
    """Addresses of another project in the shell, or of an older version in `.env`."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", OLD_TRACKING_URI)
    monkeypatch.setenv("PREFECT_API_URL", "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_the_stack_tests_ignore_the_addresses_of_the_shell_and_of_env(monkeypatch, old_environment):
    """Regression: they asked a local database file and a temporary Prefect server instead."""
    asked = []

    def get(url, **_options):
        asked.append(url)
        return httpx.Response(200, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", get)
    assert get_settings().mlflow_tracking_uri == OLD_TRACKING_URI
    with local_stack():
        assert get_settings().mlflow_tracking_uri == MLFLOW
        assert get_settings().prefect_api_url == "http://localhost:4200/api"
    assert {f"{MLFLOW}/health", "http://localhost:4200/api/health"} <= set(asked)
    assert os.environ["MLFLOW_TRACKING_URI"] == OLD_TRACKING_URI
    assert get_settings().mlflow_tracking_uri == OLD_TRACKING_URI


@pytest.mark.parametrize("down", [MLFLOW, "http://localhost:4200"])
def test_the_stack_tests_stop_at_once_when_a_service_does_not_answer(
    monkeypatch, old_environment, down
):
    def get(url, **_options):
        if url.startswith(down):
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", get)
    with pytest.raises(StackNotReadyError, match=re.escape(down)), local_stack():
        pytest.fail("a test ran without the service")
    assert os.environ["MLFLOW_TRACKING_URI"] == OLD_TRACKING_URI
