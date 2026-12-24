"""Alias moves for rollback, promotion, and decline, each logged to promotions.jsonl (SPEC 7)."""

import json
from pathlib import Path
from typing import Any

from driftguard.common.metrics import PROMOTIONS
from driftguard.common.mlflow_client import CHALLENGER, CHAMPION, PREVIOUS, Registry, model_name
from driftguard.common.promotions import append_promotion
from driftguard.serving.router import FRACTION_KEY, MODE_KEY, MODES

# ============= Constants =============

# an alias move that has been decided but not finished (DECISIONS D-027)
PENDING_KEY = "dg:rollout:{dataset}:pending"


# ============= Errors =============


class RolloutConflictError(RuntimeError):
    """The requested alias move is not possible in the current state."""


# ============= Mode =============


def set_mode(redis_client, dataset: str, mode: str, canary_fraction: float | None = None) -> None:
    """
    Set the rollout mode (and optionally the canary fraction) in Redis.

    A mode change starts or ends a stage, so the same transaction drops any unfinished alias move:
    an interrupted promotion must never be replayed into a later stage.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if canary_fraction is not None and not 0.0 < canary_fraction < 1.0:
        raise ValueError("canary_fraction must be in (0, 1)")
    with redis_client.pipeline(transaction=True) as pipe:
        pipe.set(MODE_KEY.format(dataset=dataset), mode)
        if canary_fraction is not None:
            pipe.set(FRACTION_KEY.format(dataset=dataset), str(canary_fraction))
        pipe.delete(PENDING_KEY.format(dataset=dataset))
        pipe.execute()


# ============= Alias moves =============


def _apply_move(
    registry: Registry, redis_client, dataset: str, log_path: Path, move: dict[str, Any]
) -> dict[str, Any]:
    """Apply a stored move. Every step can be repeated; the last one ends the stage."""
    name = model_name(dataset)
    for alias, version in move["aliases"].items():
        if version is None:
            registry.delete_alias(name, alias)
        else:
            registry.set_alias(name, alias, version)
    entry = append_promotion(log_path, move["entry"])
    PROMOTIONS.labels(dataset=dataset, result=move["result"]).inc()
    set_mode(redis_client, dataset, "champion_only")
    return entry


def _store_and_apply(
    registry: Registry, redis_client, dataset: str, log_path: Path, move: dict[str, Any]
) -> dict[str, Any]:
    """Store the whole move before its first write, so that a restart can finish it."""
    redis_client.set(PENDING_KEY.format(dataset=dataset), json.dumps(move))
    return _apply_move(registry, redis_client, dataset, log_path, move)


def finish_interrupted_move(
    registry: Registry, redis_client, dataset: str, log_path: Path
) -> dict[str, Any] | None:
    """
    Finish the promotion or decline that a crash or a registry error interrupted.

    The log entry is marked `resumed`. If the crash came after the first entry was written, the
    log holds both.

    Returns
    -------
    entry : dict or None
        The appended `promotions.jsonl` record, or None when no move is pending.
    """
    stored = redis_client.get(PENDING_KEY.format(dataset=dataset))
    if stored is None:
        return None
    move = json.loads(stored)
    move["entry"]["resumed"] = True
    return _apply_move(registry, redis_client, dataset, log_path, move)


def rollback(
    registry: Registry,
    redis_client,
    dataset: str,
    log_path: Path,
    reason: str = "operator rollback",
) -> dict[str, Any]:
    """
    Move `previous_champion` back to `champion` and return to `champion_only`.

    The rolled-back version keeps no alias; `previous_champion` is cleared because it now
    serves. The serving watcher swaps sessions within one poll interval.

    The mode is written first: it stops the canary and cancels an interrupted promotion, which the
    controller would otherwise finish over the rollback. `previous_champion` is cleared last, so a
    rollback that fails part-way can be repeated.

    Parameters
    ----------
    registry : Registry
        Model registry.
    redis_client : object
        Holds the rollout mode.
    dataset : str
        Dataset name.
    log_path : Path
        `promotions.jsonl` path.
    reason : str
        Reason recorded in the log.

    Raises
    ------
    RolloutConflictError
        If no previous champion exists.

    Returns
    -------
    entry : dict
        The appended `promotions.jsonl` record.
    """
    name = model_name(dataset)
    previous = registry.get_alias(name, PREVIOUS)
    if previous is None:
        raise RolloutConflictError("no previous_champion to roll back to")
    current = registry.get_alias(name, CHAMPION)
    set_mode(redis_client, dataset, "champion_only")
    registry.set_alias(name, CHAMPION, previous.version)
    registry.delete_alias(name, CHALLENGER)
    registry.delete_alias(name, PREVIOUS)
    PROMOTIONS.labels(dataset=dataset, result="rolled_back").inc()
    return append_promotion(
        log_path,
        {
            "dataset": dataset,
            "action": "rollback",
            "champion": previous.version,
            "rolled_back_from": current.version if current else None,
            "reason": reason,
        },
    )


def promote(
    registry: Registry, redis_client, dataset: str, log_path: Path, evidence: dict[str, Any]
) -> dict[str, Any]:
    """
    After a passed canary: `champion` -> `previous_champion`, then `challenger` -> `champion`.

    Parameters
    ----------
    registry : Registry
        Model registry.
    redis_client : object
        Holds the rollout mode.
    dataset : str
        Dataset name.
    log_path : Path
        `promotions.jsonl` path.
    evidence : dict[str, Any]
        Gate and canary numbers recorded with the promotion.

    Raises
    ------
    RolloutConflictError
        If there is no challenger.

    Returns
    -------
    entry : dict
        The appended `promotions.jsonl` record.
    """
    name = model_name(dataset)
    challenger = registry.get_alias(name, CHALLENGER)
    if challenger is None:
        raise RolloutConflictError("no challenger to promote")
    previous = registry.get_alias(name, CHAMPION)
    if previous is not None and previous.version == challenger.version:
        # an earlier attempt already moved the champion and its stored move was lost
        previous = registry.get_alias(name, PREVIOUS)
    aliases = {CHAMPION: challenger.version, CHALLENGER: None}
    if previous is not None:
        aliases = {PREVIOUS: previous.version, **aliases}
    move = {
        "aliases": aliases,
        "result": "promoted",
        "entry": {
            "dataset": dataset,
            "action": "promote",
            "champion": challenger.version,
            "previous_champion": previous.version if previous else None,
            **evidence,
        },
    }
    return _store_and_apply(registry, redis_client, dataset, log_path, move)


def decline(
    registry: Registry,
    redis_client,
    dataset: str,
    log_path: Path,
    action: str,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    """
    Remove the challenger and return to `champion_only` (gate declined or canary rolled back).

    Parameters
    ----------
    action : str
        `decline` (shadow gate) or `canary_rolled_back` (guardrail breach).
    """
    name = model_name(dataset)
    challenger = registry.get_alias(name, CHALLENGER)
    champion = registry.get_alias(name, CHAMPION)
    move = {
        "aliases": {CHALLENGER: None},
        "result": "declined" if action == "decline" else "rolled_back",
        "entry": {
            "dataset": dataset,
            "action": action,
            "challenger": challenger.version if challenger else None,
            "champion": champion.version if champion else None,
            **evidence,
        },
    }
    return _store_and_apply(registry, redis_client, dataset, log_path, move)
