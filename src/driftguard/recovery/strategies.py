"""The retraining strategies, and which one a deployment uses."""

from typing import Any

from driftguard.recovery.controller import ErrorTriggered, ModelKeeper, RecoveryController

# ============= Constants =============

ERROR_TRIGGERED, RECOVERY, DRIFT_SIGNALS = "error_triggered", "recovery", "drift_signals"
# strategies that read labelled decisions; the segment hold works beside each of them
LABEL_DRIVEN: dict[str, type[ModelKeeper]] = {
    ERROR_TRIGGERED: ErrorTriggered,
    RECOVERY: RecoveryController,
}


# ============= Choice =============


def strategy_name(retrain_config: dict[str, Any], override: str = "") -> str:
    """
    The strategy in use: `RETRAIN_STRATEGY` if set, otherwise `strategy` in configs/retrain.yaml.

    Raises
    ------
    ValueError
        If the name is unknown.
    """
    name = override or str(retrain_config["strategy"])
    if name not in (*LABEL_DRIVEN, DRIFT_SIGNALS):
        raise ValueError(f"unknown retraining strategy: {name}")
    return name
