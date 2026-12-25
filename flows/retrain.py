"""Prefect flow `retrain`, deployed as `retrain/retrain-on-drift`."""

from prefect import flow, get_run_logger

from driftguard.common.config import load_config
from driftguard.common.settings import get_settings
from driftguard.recovery.strategies import DRIFT_SIGNALS, strategy_name
from driftguard.training.deps import build_recipe_deps, build_retrain_deps
from driftguard.training.flow import run_retraining
from driftguard.training.recipe import run_recipe

# ============= Flow =============


@flow(name="retrain", log_prints=False)
def retrain_on_drift(dataset: str, trigger_id: str, window_id: str, window_end_ms: int) -> dict:
    """
    Train on the newest labelled events and register the model.

    With the drift-signal strategy the run also makes it the challenger and starts shadow mode. A
    label-driven strategy does that itself, because it asked for the run and waits for it.

    Parameters
    ----------
    dataset : str
        Dataset name.
    trigger_id : str
        Orchestrator trigger id (MLflow tag).
    window_id : str
        Monitor window that confirmed drift, or the day on which a strategy asked for the run.
    window_end_ms : int
        Event time bounding the training window.

    Returns
    -------
    summary : dict
        Final status (`registered`, `rejected_data_quality`, `rejected_insufficient_data`).
    """
    logger, settings = get_run_logger(), get_settings()
    params = {
        "dataset": dataset,
        "trigger_id": trigger_id,
        "window_id": window_id,
        "window_end_ms": window_end_ms,
    }
    config = load_config(settings.config_path("retrain.yaml")).data
    if strategy_name(config, settings.retrain_strategy) == DRIFT_SIGNALS:
        summary = run_retraining(params, build_retrain_deps(dataset, settings))
    else:
        summary = run_recipe(params, build_recipe_deps(dataset, settings))
    logger.info("retrain finished: %s", summary["status"])
    return summary
