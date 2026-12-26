"""The retraining strategies, and which one a deployment uses."""

from typing import Any

from driftguard.data.registry import dataset_config
from driftguard.recovery.controller import ErrorTriggered, ModelKeeper, RecoveryController

# ============= Constants =============

ERROR_TRIGGERED, RECOVERY, DRIFT_SIGNALS = "error_triggered", "recovery", "drift_signals"
# strategies that read labelled decisions; the segment hold works beside each of them
LABEL_DRIVEN: dict[str, type[ModelKeeper]] = {
    ERROR_TRIGGERED: ErrorTriggered,
    RECOVERY: RecoveryController,
}


# ============= Choice =============


def source_policy(policy: dict[str, Any], dataset: str) -> dict[str, Any]:
    """
    The strategy settings for one source.

    Parameters
    ----------
    policy : dict
        `configs/recovery_policy.yaml` content.
    dataset : str
        Source; the `policy` block of its config replaces single values.

    Raises
    ------
    ValueError
        If that block names a setting that `policy` does not have.
    """
    own = dict(policy)
    for name, value in dataset_config(dataset).get("policy", {}).items():
        block = isinstance(value, dict)
        unknown = {name} - set(policy) or (set(value) - set(policy[name]) if block else set())
        if unknown:
            raise ValueError(f"unknown setting in the policy of {dataset}: {', '.join(unknown)}")
        own[name] = {**policy[name], **value} if block else value
    return own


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
