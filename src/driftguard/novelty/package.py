"""The unknown-attack detector as files of a registered model."""

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from driftguard.common.config import load_config
from driftguard.common.mlflow_client import NOVELTY_FILE, NOVELTY_MODEL_FILE
from driftguard.common.settings import Settings
from driftguard.novelty.detector import Detector, Scorer, fit_detector
from driftguard.training.export import onnx_scores, onnx_session, parity_check, to_onnx_bytes

# ============= Settings =============


def novelty_config(settings: Settings, dataset: str) -> dict[str, Any] | None:
    """`configs/novelty.yaml` when this source has a detector, otherwise None."""
    config = load_config(settings.config_path("novelty.yaml")).data
    return config if dataset in config["sources"] else None


# ============= Files =============


def detector_files(
    normal: np.ndarray, held: np.ndarray, config: dict[str, Any], model_config: dict[str, Any]
) -> dict[str, bytes]:
    """
    Train a detector and set its thresholds on the scores that will be served.

    Parameters
    ----------
    normal, held : np.ndarray
        Normal events that teach the detector, and others that set its thresholds, float32.
    config : dict
        `configs/novelty.yaml` content.
    model_config : dict
        `configs/model.yaml` content.

    Returns
    -------
    files : dict
        File name to content.
    """
    seed, onnx = int(model_config["seed"]), model_config["onnx"]
    files: dict[str, bytes] = {}

    def served(model: lgb.LGBMClassifier) -> Scorer:
        """Scorer of the exported model."""
        n_features = normal.shape[1]
        payload = to_onnx_bytes(model, n_features, int(onnx["split"]), int(onnx["target_opset"]))
        session = onnx_session(payload)
        rows, largest = int(onnx["parity_rows"]), float(onnx["parity_max_abs_diff"])
        parity_check(model, session, normal, rows, largest, seed)
        files[NOVELTY_MODEL_FILE] = payload
        return lambda x: onnx_scores(session, x)

    detector = fit_detector(normal, held, config, model_config["lightgbm"], seed, served)
    files[NOVELTY_FILE] = json.dumps(detector.as_dict()).encode()
    return files


def load_detector(folder: Path) -> Detector | None:
    """The detector of a downloaded model, or None if the model was trained without one."""
    if not (folder / NOVELTY_FILE).exists():
        return None
    session = onnx_session(folder / NOVELTY_MODEL_FILE)
    saved = json.loads((folder / NOVELTY_FILE).read_text())
    return Detector.from_dict(saved, lambda x: onnx_scores(session, x))
