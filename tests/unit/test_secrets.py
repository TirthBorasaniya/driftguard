"""Tests for secret validation, the env generator, and the delivery tracker."""

import pytest
from fastapi.testclient import TestClient

from driftguard.common.kafka import DeliveryError, DeliveryTracker
from driftguard.common.secrets import require_secret, secret_problem
from driftguard.common.settings import Settings
from driftguard.serving.app import create_app
from driftguard.streamfeatures.keys import HostKeyer

from .fakes import FakeRegistry, model_artifacts

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("value", ["", "   ", "change-me", "CHANGE-ME", "changeme", "short-one"])
def test_unusable_secrets_rejected(value):
    assert secret_problem(value) is not None
    with pytest.raises(ValueError, match="make env"):
        require_secret("X", value)


def test_strong_secret_accepted():
    assert secret_problem("a-long-random-secret-value") is None


def test_host_keyer_rejects_placeholder_salt():
    for salt in ("", "change-me", "short"):
        with pytest.raises(ValueError):
            HostKeyer(salt)
    assert len(HostKeyer("a-long-random-secret-value").key("10.0.0.1")) == 64


def test_admin_api_disabled_for_placeholder_token(tmp_path, repo_root):
    import fakeredis

    from driftguard.common.mlflow_client import CHAMPION, model_name

    registry = FakeRegistry()
    version = registry.register("cicids2017", model_artifacts(["a", "b"], 1), {"threshold": 0.5})
    registry.set_alias(model_name("cicids2017"), CHAMPION, version)
    settings = Settings(
        _env_file=None,
        ADMIN_TOKEN="change-me",
        DATASET="cicids2017",
        CONFIG_DIR=repo_root / "configs",
        PROMOTIONS_LOG_PATH=tmp_path / "p.jsonl",
    )
    app = create_app(
        settings, registry, fakeredis.FakeRedis(decode_responses=True), o_start_watcher=False
    )
    with TestClient(app) as client:
        response = client.post(
            "/admin/rollback",
            json={"dataset": "cicids2017"},
            headers={"Authorization": "Bearer change-me"},
        )
    assert response.status_code == 503 and "placeholder" in response.json()["detail"]


def _init_env():
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "init_env.py"
    spec = spec_from_file_location("init_env_script", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_init_env_generates_strong_secrets_and_keeps_other_lines():
    module = _init_env()
    example = (
        "DATASET=cicids2017\nADMIN_TOKEN=\nIP_HASH_SALT=change-me\nGF_ADMIN_PASSWORD="
        "already-a-strong-password-1\n"
    )
    rendered = module.render_env(example)
    lines = dict(line.split("=", 1) for line in rendered.splitlines())
    assert lines["DATASET"] == "cicids2017"
    assert (
        secret_problem(lines["ADMIN_TOKEN"]) is None
        and secret_problem(lines["IP_HASH_SALT"]) is None
    )
    assert lines["GF_ADMIN_PASSWORD"] == "already-a-strong-password-1"
    assert lines["ADMIN_TOKEN"] != lines["IP_HASH_SALT"]


def test_init_env_adds_only_what_an_existing_file_lacks(tmp_path, repo_root):
    module, target, example = _init_env(), tmp_path / "environment", repo_root / ".env.example"
    before = "ADMIN_TOKEN=mine\nIP_HASH_SALT=\n# GF_ADMIN_PASSWORD=commented\nexport X=1"
    target.write_text(before)
    said = module.complete(target, example)
    after = target.read_text()
    assert after.startswith(before + "\n")
    added = dict(line.split("=", 1) for line in after[len(before) + 1 :].splitlines())
    assert set(added) == {"GF_ADMIN_PASSWORD", "POSTGRES_PASSWORD"}
    assert all(secret_problem(value) is None for value in added.values())
    assert not any(value in said for value in added.values())
    assert "unchanged" in module.complete(target, example)
    assert target.read_text() == after


def test_init_env_names_addresses_that_an_older_version_left_behind(tmp_path, repo_root):
    """Regression: `make env` left a database file as MLflow address in place without a word."""
    module, target = _init_env(), tmp_path / "environment"
    example = repo_root / ".env.example"
    old = "MLFLOW_TRACKING_URI=sqlite:///mlruns/mlflow.db\nKAFKA_BOOTSTRAP_SERVERS=localhost:9092\n"
    target.write_text(old)
    said = module.complete(target, example)
    assert target.read_text().startswith(old)
    address = Settings.model_fields["mlflow_tracking_uri"].default
    assert "MLFLOW_TRACKING_URI" in said and address in said
    # the other addresses are right or missing, and a missing one has a working default
    assert "KAFKA_BOOTSTRAP_SERVERS" not in said and "PREFECT_API_URL" not in said
    # the note stays until somebody changes the line, and it does not repeat a value that may hold
    # a password
    word = "not-to-be-shown"
    target.write_text(f"MLFLOW_TRACKING_URI=postgresql://user:{word}@db/mlflow\n")
    said = module.complete(target, example)
    assert "MLFLOW_TRACKING_URI" in said and word not in said
    assert "MLFLOW_TRACKING_URI" in module.complete(target, example)
    target.write_text(module.render_env(example.read_text()))
    said = module.complete(target, example)
    assert "leaving it unchanged" in said and "MLFLOW_TRACKING_URI" not in said
    target.write_text(target.read_text().replace(f"={address}", f'="{address}"'))
    assert "MLFLOW_TRACKING_URI" not in module.complete(target, example)


def test_env_example_ships_no_usable_secret():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / ".env.example").read_text()
    for key in ("ADMIN_TOKEN", "IP_HASH_SALT", "GF_ADMIN_PASSWORD", "POSTGRES_PASSWORD"):
        line = next(item for item in text.splitlines() if item.startswith(f"{key}="))
        assert secret_problem(line.split("=", 1)[1]) is not None


class Msg:
    def topic(self):
        return "t"

    def partition(self):
        return 0


def test_delivery_tracker_raises_once_and_clears():
    tracker = DeliveryTracker()
    tracker(None, Msg())
    tracker.raise_if_failed()
    tracker("broker down", Msg())
    with pytest.raises(DeliveryError, match="failed delivery"):
        tracker.raise_if_failed()
    tracker.raise_if_failed()
