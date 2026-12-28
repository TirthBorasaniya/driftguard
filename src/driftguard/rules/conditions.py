"""A rule: conditions on the inputs of the model that must all hold, and what it decides then."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np

# ============= Constants =============

TESTS = {
    "<": np.less,
    "<=": np.less_equal,
    ">": np.greater,
    ">=": np.greater_equal,
    "=": np.equal,
}
MOST_CONDITIONS = 5
LARGEST = float(np.finfo(np.float32).max)


# ============= Rule =============


@dataclass(frozen=True)
class Condition:
    """One input of the model compared with a value."""

    input: str
    test: str
    value: float


@dataclass(frozen=True)
class Rule:
    """
    Conditions that must all hold, and the decision about the events for which they do.

    Attributes
    ----------
    conditions : tuple of Condition
        One to `MOST_CONDITIONS` of them.
    decision : int
        1 for an attack, 0 for normal traffic.
    """

    conditions: tuple[Condition, ...]
    decision: int

    def check(self, inputs: Sequence[str]) -> None:
        """
        Refuse a rule that could not run.

        Parameters
        ----------
        inputs : sequence of str
            Inputs of the model.

        Raises
        ------
        ValueError
            With a sentence for the person who wrote it.
        """
        if not 1 <= len(self.conditions) <= MOST_CONDITIONS:
            raise ValueError(f"a rule has 1 to {MOST_CONDITIONS} conditions")
        if self.decision not in (0, 1):
            raise ValueError("a rule decides normal or attack")
        for condition in self.conditions:
            if condition.input not in inputs:
                raise ValueError(f"the model has no input {condition.input!r}")
            if condition.test not in TESTS:
                raise ValueError(f"a condition compares with one of {', '.join(TESTS)}")
            if not abs(condition.value) <= LARGEST:
                raise ValueError(f"{condition.value} is no value that {condition.input} can have")

    def matches(self, columns: Mapping[str, np.ndarray]) -> np.ndarray:
        """
        Which events meet every condition.

        Past, silent, and live traffic all go through here. The stored inputs have single precision
        and those in the consumer double, so both are compared in single precision.

        Parameters
        ----------
        columns : mapping
            Values of at least the inputs in the conditions, each of shape (n,).

        Returns
        -------
        hit : np.ndarray
            Boolean, shape (n,). A missing value meets no condition.
        """
        return np.logical_and.reduce(
            [
                TESTS[c.test](np.asarray(columns[c.input], np.float32), np.float32(c.value))
                for c in self.conditions
            ]
        )

    @property
    def inputs(self) -> list[str]:
        """Inputs that the conditions read, each once."""
        return list(dict.fromkeys(condition.input for condition in self.conditions))

    def as_json(self) -> str:
        """The conditions as they are stored and published."""
        return json.dumps([asdict(condition) for condition in self.conditions])

    @classmethod
    def from_json(cls, conditions: str, decision: int) -> "Rule":
        """The rule that `as_json` described."""
        return cls(tuple(Condition(**condition) for condition in json.loads(conditions)), decision)
