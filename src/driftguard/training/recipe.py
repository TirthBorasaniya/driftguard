"""The training recipe of the label-driven strategies, packaged for serving."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from driftguard.common.clock import DAY_MS
from driftguard.common.logging import get_logger
from driftguard.common.mlflow_client import MODEL_FILE, QUALITY_FILE, Registry, model_name
from driftguard.data.registry import dataset_config
from driftguard.features.offline import OfflineStore
from driftguard.novelty.package import detector_files
from driftguard.recovery.model import (
    Model,
    both_classes,
    held_out,
    newest_per_class,
    operating_point,
)
from driftguard.recovery.parts import BANDS, part_of
from driftguard.recovery.quality import NORMAL, budget_threshold
from driftguard.recovery.segments import Segmenter
from driftguard.training.evaluate import evaluate_scores
from driftguard.training.export import onnx_scores, onnx_session, parity_check, to_onnx_bytes
from driftguard.training.flow import (
    STATUS_INSUFFICIENT,
    STATUS_REGISTERED,
    STATUS_REJECTED_DQ,
    TrainedModel,
)
from driftguard.training.train import predict_scores, train_model
from driftguard.training.window import data_hash, epoch_ms

# ============= Constants =============

logger = get_logger("training.recipe")
# the middle 90% of the normal events is their usual range
USUAL = (0.05, 0.95)


# ============= Training =============


def train_recipe(
    frame: pd.DataFrame,
    features: list[str],
    segmenter: Segmenter,
    policy: dict[str, Any],
    model_config: dict[str, Any],
    reference_max_rows: int,
    novelty: dict[str, Any] | None = None,
) -> TrainedModel | None:
    """
    Train as the evaluation does, and set the limits on the scores that will be served.

    Parameters
    ----------
    frame : pd.DataFrame
        Labelled events with `event_timestamp`, `label`, and the features.
    features : list of str
        Model input columns.
    segmenter : Segmenter
        Segment definition on these columns.
    policy : dict
        `configs/recovery_policy.yaml` content.
    model_config : dict
        `configs/model.yaml` content.
    reference_max_rows : int
        Size cap of the reference sample for the drift signals.
    novelty : dict or None
        `configs/novelty.yaml` content to train an unknown-attack detector on the normal events of
        the same hours; None for a source without one.

    Returns
    -------
    trained : TrainedModel or None
        None when the hours that teach or the hours that set the threshold lack a class.
    """
    seed, onnx_cfg = int(model_config["seed"]), model_config["onnx"]
    x, label = frame[features].to_numpy(np.float32), frame["label"].to_numpy(np.int8)
    held = held_out(epoch_ms(frame["event_timestamp"]), policy["training"]["holdout"])
    if not (both_classes(label[held]) and both_classes(label[~held])):
        return None
    model, weight = train_model(x[~held], label[~held], model_config["lightgbm"], seed)
    payload = to_onnx_bytes(
        model, len(features), int(onnx_cfg["split"]), int(onnx_cfg["target_opset"])
    )
    session = onnx_session(payload)
    observed = parity_check(
        model,
        session,
        x[~held],
        int(onnx_cfg["parity_rows"]),
        float(onnx_cfg["parity_max_abs_diff"]),
        seed,
    )
    score, segment = onnx_scores(session, x[held]), segmenter.codes(x[held])
    budget, review_budget = float(policy["false_alarm_budget"]), policy["review_budget"]
    point = operating_point(score, label[held], segment, len(segmenter.names), budget)
    review_threshold = None
    if review_budget is not None:
        review_threshold = budget_threshold(score[label[held] == NORMAL], float(review_budget))
    reference = frame.loc[~held, features]
    if len(reference) > reference_max_rows:
        reference = reference.sample(reference_max_rows, random_state=seed)
    reference = reference.reset_index(drop=True)
    normal = label == NORMAL
    usual = np.quantile(x[normal & ~held], USUAL, axis=0).T.tolist()
    detector = (
        {}
        if novelty is None
        else detector_files(x[normal & ~held], x[normal & held], novelty, model_config)
    )
    reference["score"] = predict_scores(model, reference[features].to_numpy(np.float32))
    return TrainedModel(
        features=features,
        onnx_bytes=payload,
        threshold=point["threshold"],
        scale_pos_weight=weight,
        parity_max_abs_diff=observed,
        validation_metrics=evaluate_scores(label[held], score, point["threshold"]),
        reference=reference,
        params={**model_config["lightgbm"], "seed": seed, "scale_pos_weight": weight},
        review_threshold=review_threshold,
        quality={
            "recall": point["recall"],
            "normal": point["normal"].as_dict(),
            "attack": point["attack"].as_dict(),
            "segments": segmenter.names,
            # what normal traffic looks like, so that a reviewer can compare
            "usual": dict(zip(features, usual, strict=True)),
        },
        detector=detector,
    )


def first_model(
    frame: pd.DataFrame,
    dataset: str,
    features: list[str],
    policy: dict[str, Any],
    hold: dict[str, Any],
    model_config: dict[str, Any],
    reference_max_rows: int,
    novelty: dict[str, Any] | None = None,
) -> tuple[TrainedModel, int, int]:
    """
    The model that serves before anything has been scored, trained on the whole history.

    The segment hold compares each day with recent traffic as the model scores it. Nothing has been
    served yet, so the last days of the history are stored with the model for that.

    Parameters
    ----------
    frame : pd.DataFrame
        History with `event_time` in epoch ms, `label`, and the features.
    dataset : str
        Source whose segments are used.
    features : list of str
        Model input columns.
    policy, hold, model_config : dict
        Contents of `recovery_policy.yaml`, `segment_hold.yaml`, and `model.yaml`.
    reference_max_rows : int
        Size cap of the reference sample.
    novelty : dict or None
        See `train_recipe`.

    Returns
    -------
    trained, train_rows, held_rows : tuple
        The packaged model, and the rows that taught it and that set its threshold.

    Raises
    ------
    ValueError
        If one of both parts lacks normal events or attacks.
    """
    frame = frame.assign(event_timestamp=pd.to_datetime(frame["event_time"], unit="ms", utc=True))
    segmenter = Segmenter.from_config(dataset_config(dataset).data, features)
    trained = train_recipe(
        frame, features, segmenter, policy, model_config, reference_max_rows, novelty
    )
    if trained is None:
        raise ValueError("the history needs normal events and attacks in its held-out blocks")
    time = frame["event_time"].to_numpy(np.int64)
    day = time // DAY_MS
    recent = day > day.max() - int(hold["reference_days"])
    x = frame.loc[recent, features].to_numpy(np.float32)
    score = onnx_scores(onnx_session(trained.onnx_bytes), x)
    part = part_of(segmenter.codes(x), score, trained.threshold, hold["band_edges"])
    days, index = np.unique(day[recent], return_inverse=True)
    n_parts = len(segmenter.names) * len(BANDS)
    counts = np.bincount(index * n_parts + part, minlength=len(days) * n_parts)
    trained.quality["traffic"] = counts.reshape(len(days), n_parts).tolist()
    held = int(held_out(time, policy["training"]["holdout"]).sum())
    return trained, len(frame) - held, held


def store_history(
    frame: pd.DataFrame,
    offline: OfflineStore,
    dataset: str,
    tables: dict[str, list[str]],
    recipe: dict[str, Any],
) -> int:
    """
    Put the history that later training windows reach back to into the offline store.

    Without it, a retraining in the first weeks would learn from a few days only, while the
    evaluated recipe always has a full window. Older rows, and rows beyond the row limit of their
    class, can never enter a later window and are left out.

    Parameters
    ----------
    frame : pd.DataFrame
        History with `event_id`, `event_time`, `label`, `label_family`, and the features. A
        `label_time` column says when each label was known; without it the event time counts.
    offline : OfflineStore
        Store that the consumer and the label sink also write to.
    dataset : str
        Dataset name.
    tables : dict
        Offline table to the feature columns stored there.
    recipe : dict
        `training` block of the policy.

    Returns
    -------
    rows : int
        Number of stored events.
    """
    time = frame["event_time"].to_numpy(np.int64)
    recent = frame[time > time.max() - int(recipe["window_days"]) * DAY_MS]
    newest = newest_per_class(
        recent["label"].to_numpy(),
        recent["event_time"].to_numpy(np.int64),
        int(recipe["max_rows_per_class"]),
    )
    rows = recent.iloc[newest].reset_index(drop=True)
    stamp = pd.to_datetime(rows["event_time"], unit="ms", utc=True)
    for table, names in tables.items():
        part = rows[["event_id", *names]].astype(dict.fromkeys(names, "float32"))
        part.insert(1, "event_timestamp", stamp)
        offline.append(dataset, table, part)
    labels = rows[["event_id", "label", "label_family"]].copy()
    labels["label_time"] = rows["label_time" if "label_time" in rows else "event_time"]
    labels["label_timestamp"] = pd.to_datetime(labels["label_time"], unit="ms", utc=True)
    offline.append(dataset, "labels", labels)
    return len(rows)


# ============= Loading =============


def load_model(
    registry: Registry, dataset: str, version: str, folder: Path
) -> tuple[Model, dict[str, Any]]:
    """
    A registered model as the strategies use it; its scorer takes the model's features in order.

    Returns
    -------
    model : Model
        Scorer, threshold, and errors on the held-out hours.
    quality : dict
        Content of the stored quality file.

    Raises
    ------
    ValueError
        If the version was not trained with the shared recipe, or for other segments.
    """
    ref = registry.get_version(model_name(dataset), version)
    path = registry.download(ref, folder)
    if not (path / QUALITY_FILE).exists():
        raise ValueError(
            f"model version {version} has no {QUALITY_FILE}; it was trained for another strategy. "
            "Register a first model with scripts/bootstrap.py --o-force-champion"
        )
    saved = json.loads((path / QUALITY_FILE).read_text())
    session = onnx_session((path / MODEL_FILE).read_bytes())
    model = Model.from_dict(
        {**saved, "version": ref.version, "threshold": ref.threshold},
        lambda x: onnx_scores(session, x),
    )
    return model, saved


# ============= Run =============


@dataclass
class RecipeDeps:
    """External dependencies of a run, injectable for tests."""

    registry: Registry
    # (end of the window in event time) -> labelled rows with features
    build_window: Callable[[int], pd.DataFrame]
    validator: Any
    report_status: Callable[[str, str], None]
    policy: dict[str, Any]
    model_config: dict[str, Any]
    reference_max_rows: int
    features: list[str]
    segmenter: Segmenter
    # settings of the unknown-attack detector, None for a source without one
    novelty: dict[str, Any] | None = None


def run_recipe(params: dict[str, Any], deps: RecipeDeps) -> dict[str, Any]:
    """
    Train one candidate and register it.

    The run decides nothing: the strategy that asked for it puts the candidate into shadow and
    judges it. A repeated run of the same trigger returns the version of the first one.

    Parameters
    ----------
    params : dict
        `dataset`, `trigger_id`, and `window_end_ms`.
    deps : RecipeDeps
        Injected dependencies.

    Returns
    -------
    summary : dict
        `status`, and the version when a model was registered.
    """
    dataset, trigger_id = params["dataset"], params["trigger_id"]
    summary: dict[str, Any] = {"trigger_id": trigger_id}

    def finish(status: str, **details: Any) -> dict[str, Any]:
        deps.report_status(trigger_id, status)
        logger.info("recipe_run_finished", trigger_id=trigger_id, status=status)
        return {**summary, "status": status, **details}

    done = deps.registry.find_trigger(model_name(dataset), trigger_id)
    if done is not None:
        return finish(STATUS_REGISTERED, version=done)
    frame = deps.build_window(int(params["window_end_ms"]))
    summary["window_rows"] = len(frame)
    if frame.empty:
        return finish(STATUS_INSUFFICIENT)
    report = deps.validator.validate(frame)
    if not report.success:
        return finish(STATUS_REJECTED_DQ, failed=report.failed[:50])
    trained = train_recipe(
        frame,
        deps.features,
        deps.segmenter,
        deps.policy,
        deps.model_config,
        deps.reference_max_rows,
        deps.novelty,
    )
    if trained is None:
        return finish(STATUS_INSUFFICIENT)
    tags = {
        "trigger_id": trigger_id,
        "window_end": int(params["window_end_ms"]),
        "train_rows": len(frame),
        "data_hash": data_hash(frame),
        **trained.limits(),
        "recall": trained.quality["recall"],
        "parity_max_abs_diff": trained.parity_max_abs_diff,
    }
    names = ("pr_auc", "roc_auc", "precision", "recall")
    metrics = {f"held_out_{name}": trained.validation_metrics[name] for name in names}
    version = deps.registry.register(dataset, trained.artifacts(), tags, metrics, trained.params)
    return finish(STATUS_REGISTERED, version=version, threshold=trained.threshold)
