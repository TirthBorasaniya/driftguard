"""Rules on live traffic: published in Redis, and checked on every event while it is scored."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from driftguard.common.logging import get_logger
from driftguard.common.shares import place_of
from driftguard.recovery.held import Scored
from driftguard.recovery.quality import NORMAL
from driftguard.rules.conditions import Rule

# ============= Constants =============

logger = get_logger("rules.live")
RULES_KEY = "dg:rules:{dataset}"
# why a person looks at an event because of the rules
RULES_DISAGREE, RULE_SAMPLE = "rules disagree", "sample of a rule"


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


@dataclass(frozen=True)
class Checked:
    """
    What the rules say about a batch, as parallel lists.

    Attributes
    ----------
    hits : list of list of dict
        For each event `rule` and `version` of every rule that it meets, and whether that rule has
        `decided` it.
    decision : list of int or None
        What live rules decide; None where the model does, or where they disagree.
    reason : list of str or None
        Why a person looks at the event, `RULES_DISAGREE` or `RULE_SAMPLE`.
    """

    hits: list[list[dict[str, Any]]]
    decision: list[int | None]
    reason: list[str | None]

    def route(self, batch: Scored) -> Scored:
        """The batch for the review router: what rules have said replaces the event's own reason."""
        rows = zip(self.decision, self.reason, strict=True)
        ruled = [decision is not None or reason is not None for decision, reason in rows]
        both = zip(ruled, self.reason, batch.reason, strict=True)
        reasons = [by_rules if o_ruled else own for o_ruled, by_rules, own in both]
        return replace(batch, reason=reasons, ruled=np.array(ruled, dtype=bool))


class RuleChecker:
    """
    Checks the published rules on events while they are scored.

    The rules are read with every batch, so a change counts from the next batch on. A live rule
    decides a share of its hits, always the same ones; a larger share holds all of the smaller one.

    Parameters
    ----------
    redis_client : redis.Redis
        Client with `decode_responses=True`.
    dataset : str
        Source of the events.
    sample : float
        Share of the events that rules call normal which a person sees nevertheless.
    """

    def __init__(self, redis_client, dataset: str, sample: float):
        self.redis = redis_client
        self.sample = sample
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

    def check(self, batch: Scored) -> Checked:
        """The rules that each event meets, and what those that are live decide about it."""
        hits: list[list[dict[str, Any]]] = [[] for _ in batch.event_id]
        votes: list[dict[int, list[dict[str, Any]]]] = [{} for _ in batch.event_id]
        columns = dict(zip(batch.names, batch.inputs.T, strict=True))
        for live in self._rules(batch.names):
            met = live.rule.matches(columns) & (batch.event_time < live.until_ms)
            for i in np.flatnonzero(met).tolist():
                hit = {"rule": live.number, "version": live.version, "decided": False}
                hits[i].append(hit)
                # the number of the rule keeps the shares of two rules apart
                if place_of(f"rule-{live.number}:{batch.event_id[i]}") < live.share:
                    votes[i].setdefault(live.rule.decision, []).append(hit)
        decision: list[int | None] = [None] * len(hits)
        reason: list[str | None] = [None] * len(hits)
        for i, vote in enumerate(votes):
            if len(vote) > 1:
                reason[i] = RULES_DISAGREE
            for value, deciding in vote.items() if len(vote) == 1 else ():
                decision[i] = value
                for hit in deciding:
                    hit["decided"] = True
                if value == NORMAL and place_of(f"sample:{batch.event_id[i]}") < self.sample:
                    reason[i] = RULE_SAMPLE
        return Checked(hits, decision, reason)
