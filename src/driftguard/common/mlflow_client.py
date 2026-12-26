"""MLflow registry access by alias (champion, challenger, previous_champion), never stages."""

import contextlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

# ============= Constants =============

CHAMPION, CHALLENGER, PREVIOUS = "champion", "challenger", "previous_champion"
ALIASES = (CHAMPION, CHALLENGER, PREVIOUS)
MODEL_FILE, FEATURES_FILE, REFERENCE_FILE = "model.onnx", "features.json", "reference.parquet"
# recall and errors per segment at the threshold; only models of the shared recipe have it
QUALITY_FILE = "quality.json"
# unknown-attack detector that was trained with the model: one of its parts, and the rest of it
NOVELTY_MODEL_FILE, NOVELTY_FILE = "novelty.onnx", "novelty.json"


# MLflow error codes for an unknown model and for an alias that is not set
NOT_SET = ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE")
# tag that a version gets last, once everything else about it is stored
COMPLETE = "complete"


def model_name(dataset: str) -> str:
    """Registered model name per dataset."""
    return f"driftguard-{dataset}"


# ============= Registry interface =============


@dataclass(frozen=True)
class ModelRef:
    """A registered model version resolved from an alias."""

    name: str
    version: str
    tags: dict[str, str]
    source: str

    @property
    def threshold(self) -> float:
        """Decision threshold stored with the model version."""
        return float(self.tags["threshold"])

    @property
    def review_threshold(self) -> float | None:
        """Score from which a passed event goes to review; None if the version stores none."""
        stored = self.tags.get("review_threshold")
        return None if stored is None else float(stored)


class Registry(Protocol):
    """Subset of registry operations used by serving, training, and the rollout controller."""

    def get_alias(self, name: str, alias: str) -> ModelRef | None:
        """Resolve an alias to a model version, or None."""
        ...

    def get_version(self, name: str, version: str) -> ModelRef:
        """A model version by its number."""
        ...

    def find_trigger(self, name: str, trigger_id: str) -> str | None:
        """Version that the training run of this trigger registered, or None."""
        ...

    def set_threshold(self, name: str, version: str, threshold: float) -> None:
        """Change the decision threshold that is stored with a model version."""
        ...

    def set_alias(self, name: str, alias: str, version: str) -> None:
        """Point an alias at a model version."""
        ...

    def delete_alias(self, name: str, alias: str) -> None:
        """Remove an alias if it exists."""
        ...

    def download(self, ref: ModelRef, dst: Path) -> Path:
        """Download a version's model directory into `dst`."""
        ...


class MlflowRegistry:
    """
    Registry backed by an MLflow tracking server.

    Parameters
    ----------
    tracking_uri : str
        Address of the server that every service uses.

    Raises
    ------
    ValueError
        If this is a database or a folder. MLflow would open a second registry there, and an alias
        that is moved in one of them changes nothing in the other.
    """

    def __init__(self, tracking_uri: str):
        import mlflow
        from mlflow import MlflowClient

        scheme = urlsplit(tracking_uri).scheme
        if scheme not in ("http", "https"):
            raise ValueError(
                "MLFLOW_TRACKING_URI must be the http address of the MLflow server that every "
                "service uses (http://localhost:5000 for the local stack), not "
                f"{scheme or 'a path'}; check .env and the shell"
            )
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
        self.client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)

    def get_alias(self, name: str, alias: str) -> ModelRef | None:
        """
        Resolve an alias, or None when it is not set.

        Any other failure is raised. A registry that cannot be reached says nothing about the alias,
        and a caller that took it for a removed one would unload the served model.
        """
        from mlflow.exceptions import MlflowException

        try:
            version = self.client.get_model_version_by_alias(name, alias)
        except MlflowException as exc:
            if exc.error_code not in NOT_SET:
                raise
            return None
        return ModelRef(name, str(version.version), dict(version.tags or {}), version.source)

    def get_version(self, name: str, version: str) -> ModelRef:
        """A model version by its number."""
        found = self.client.get_model_version(name, version)
        return ModelRef(name, str(found.version), dict(found.tags or {}), found.source)

    def find_trigger(self, name: str, trigger_id: str) -> str | None:
        """Version that the training run of this trigger registered, or None."""
        query = f"name = '{name}' and tag.trigger_id = '{trigger_id}'"
        # a version without its last tag comes from a run that died while it registered the model
        found = [v for v in self.client.search_model_versions(query) if COMPLETE in (v.tags or {})]
        return str(max(int(v.version) for v in found)) if found else None

    def set_threshold(self, name: str, version: str, threshold: float) -> None:
        """Change the decision threshold that is stored with a model version."""
        self.client.set_model_version_tag(name, version, "threshold", str(threshold))

    def set_alias(self, name: str, alias: str, version: str) -> None:
        """Point an alias at a version."""
        self.client.set_registered_model_alias(name, alias, str(version))

    def delete_alias(self, name: str, alias: str) -> None:
        """Remove an alias if present."""
        from mlflow.exceptions import MlflowException

        try:
            self.client.delete_registered_model_alias(name, alias)
        except MlflowException as exc:
            if exc.error_code not in NOT_SET:
                raise

    def download(self, ref: ModelRef, dst: Path) -> Path:
        """Download the version's model directory (ONNX, features, reference sample)."""
        import mlflow

        dst.mkdir(parents=True, exist_ok=True)
        local = mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{ref.name}/{ref.version}", dst_path=str(dst)
        )
        return Path(local)

    def register(
        self,
        dataset: str,
        artifacts: dict[str, bytes],
        tags: dict[str, Any],
        metrics: dict[str, float],
        params: dict[str, Any],
        experiment: str = "driftguard",
    ) -> str:
        """
        Log a run with the model directory and create a registered model version.

        Parameters
        ----------
        dataset : str
            Dataset name (model name suffix).
        artifacts : dict
            File name to bytes, written under the run's `model/` directory.
        tags : dict
            Version tags (must include `threshold`).
        metrics, params : dict
            Logged on the run.
        experiment : str
            Experiment name.

        Returns
        -------
        version : str
            New model version.
        """
        import mlflow
        from mlflow.exceptions import MlflowException

        name = model_name(dataset)
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=f"{dataset}-{tags.get('trigger_id', 'manual')}") as run:
            mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
            with tempfile.TemporaryDirectory() as tmp:
                model_dir = Path(tmp) / "model"
                model_dir.mkdir()
                for file_name, payload in artifacts.items():
                    (model_dir / file_name).write_bytes(payload)
                mlflow.log_artifacts(str(model_dir), artifact_path="model")
            source = f"{run.info.artifact_uri}/model"
        with contextlib.suppress(MlflowException):
            # already registered
            self.client.create_registered_model(name)
        version = self.client.create_model_version(name, source, run_id=run.info.run_id)
        for key, value in [*tags.items(), (COMPLETE, "true")]:
            self.client.set_model_version_tag(name, version.version, key, str(value))
        return str(version.version)


def features_json(names: list[str]) -> bytes:
    """Serialize the ordered model input feature names."""
    return json.dumps(names).encode()
