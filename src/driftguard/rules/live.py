"""Rules on live traffic: published in Redis, and checked on every event while it is scored."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from driftguard.common.logging import get_logger
from driftguard.recovery.held import Scored
from driftguard.rules.conditions import Rule

# ============= Constants =============

logger = get_logger("rules.live")
RULES_KEY = "dg:rules:{dataset}"


# ============= Publication =============


@dataclass(frozen=True)
class LiveRule:
    """
    What the consumer has to know about a version of a rule.

    Attributes
    ----------
    number, version : int
        Which one it is.
    rule : Rule
        Conditions and decision.
    share : float
        Share of its hits that it decides; 0 for a silent rule.
    until_ms : int
        Event time at which it ends.
    """

    number: int
    version: int
    rule: Rule
    share: float
    until_ms: int

    def as_dict(self) -> dict[str, Any]:
        """Plain values for JSON."""
        plain = {name: getattr(self, name) for name in ("number", "version", "share", "until_ms")}
        return {**plain, "conditions": self.rule.as_json(), "decision": self.rule.decision}

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> "LiveRule":
        """The rule that `as_dict` described."""
        rule = Rule.from_json(saved["conditions"], saved["decision"])
        names = ("number", "version", "share", "until_ms")
        return cls(rule=rule, **{name: saved[name] for name in names})


def publish_rules(redis_client, dataset: str, changed_at: int, rules: Sequence[LiveRule]) -> None:
    """
    Replace the rules that the consumer checks.

    The review service publishes after every change, and the strategy service again and again. Each
    of them may have read the log before the other one, so what is older never replaces newer rules.

    Parameters
    ----------
    redis_client : redis.Redis
        Client with `decode_responses=True`.
    dataset : str
        Source of the rules.
    changed_at : int
        Wall-clock time of the newest change, read before the rules.
    rules : sequence of LiveRule
        Every silent and every live version.
    """
    key = RULES_KEY.format(dataset=dataset)
    text = json.dumps({"changed_at": int(changed_at), "rules": [rule.as_dict() for rule in rules]})

    def replace(pipe) -> None:
        saved = pipe.get(key)
        pipe.multi()
        if saved is None or json.loads(saved)["changed_at"] <= changed_at:
            pipe.set(key, text)

    redis_client.transaction(replace, key)


# ============= Consumer side =============


class RuleChecker:
    """
    Checks the published rules on events while they are scored.

    The rules are read with every batch, so a change counts from the next batch on.

    Parameters
    ----------
    redis_client : redis.Redis
        Client with `decode_responses=True`.
    dataset : str
        Source of the events.
    """

    def __init__(self, redis_client, dataset: str):
        self.redis = redis_client
        self.key = RULES_KEY.format(dataset=dataset)
        self._read: tuple[str | None, list[LiveRule]] = None, []

    def _rules(self, names: Sequence[str]) -> list[LiveRule]:
        """The published rules, as far as the events have the inputs that they read."""
        text = self.redis.get(self.key)
        if text != self._read[0]:
            found = [
                LiveRule.from_dict(rule) for rule in json.loads(text or '{"rules": []}')["rules"]
            ]
            usable = [rule for rule in found if set(rule.rule.inputs) <= set(names)]
            for rule in found:
                if rule not in usable:
                    # an input that the present model no longer has; scoring must not stop for it
                    logger.error("rule_not_checked", rule=rule.number, inputs=rule.rule.inputs)
            self._read = text, usable
        return self._read[1]

    def check(self, batch: Scored) -> list[list[dict[str, Any]]]:
        """
        The rules that each event meets.

        Parameters
        ----------
        batch : Scored
            Scored events.

        Returns
        -------
        hits : list of list of dict
            For each event `rule`, `version`, and whether that rule `decided` it.
        """
        hits: list[list[dict[str, Any]]] = [[] for _ in batch.event_id]
        columns = dict(zip(batch.names, batch.inputs.T, strict=True))
        for live in self._rules(batch.names):
            met = live.rule.matches(columns) & (batch.event_time < live.until_ms)
            for i in np.flatnonzero(met).tolist():
                hits[i].append({"rule": live.number, "version": live.version, "decided": False})
        return hits
