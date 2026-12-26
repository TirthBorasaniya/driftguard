"""Questions for reviewers: near-identical events form a group, and one answer covers them."""

import math
from collections.abc import Hashable, Iterable, MutableMapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from driftguard.common.clock import MINUTE_MS

# ============= Records =============


@dataclass
class Day:
    """Scored events and questions of a day so far."""

    events: int = 0
    questions: int = 0


@dataclass
class Group:
    """
    Near-identical events that follow each other.

    Attributes
    ----------
    id : str
        Id of its first event.
    last_ms : int
        Newest event time.
    events : int
        Events so far, also those that no question covers.
    question : int
        Number of its newest question, 0 before the first one.
    due : int
        Number of events after which it asks again.
    """

    id: str
    last_ms: int
    events: int = 0
    question: int = 0
    due: int = 0


@dataclass(frozen=True)
class Place:
    """Where an event waits for a person: its group, and the question that covers it."""

    group: str
    question: int = 1


# ============= Rule =============


class Questions:
    """
    Groups near-identical events and says when a person is asked about them.

    A group asks when it starts, and again each time it has grown by `ask_again_at`. An answer also
    counts for the later events up to the next question, so it never decides more than that many
    times the events that the reviewer could look at. A question is asked only while the day has
    room for it; the events that it would cover stay with the model until then.

    Parameters
    ----------
    config : dict
        `questions` block of a source config.
    """

    def __init__(self, config: dict[str, Any]):
        self.columns = [str(name) for name in config["columns"]]
        self.factor = float(config["range_factor"])
        self.pause_ms = int(float(config["pause_minutes"]) * MINUTE_MS)
        self.growth = int(config["ask_again_at"])
        self.at_start = int(config["at_start"])
        self.per_event = float(config["per_event"])
        if self.factor <= 1 or self.growth < 2:
            raise ValueError("range_factor must be above 1 and ask_again_at at least 2")

    def ranges(self, values: np.ndarray) -> np.ndarray:
        """
        The range of values that holds each value, as a number.

        Range 0 is everything below 1. Each further range spans `range_factor`: for a factor of 4
        these are 1 to 6, 7 to 30, 31 to 126, and so on, for whole numbers.
        """
        steps = np.log1p(np.maximum(values, 0)) / math.log(self.factor)
        return np.floor(steps + 0.5).astype(np.int64)

    def most(self, events: int) -> int:
        """Questions that a day has room for once this many of its events are scored."""
        return int(self.at_start + self.per_event * events + 1e-9)

    def place(
        self,
        key: Hashable,
        event_id: str,
        at_ms: int,
        events: int,
        day: Day,
        groups: MutableMapping[Hashable, Group],
    ) -> Place | None:
        """
        Put one event into its group and ask if a question is due.

        Parameters
        ----------
        key : hashable
            What near-identical events have in common.
        event_id : str
            The event; it names the group if it starts one.
        at_ms : int
            Its event time.
        events : int
            Scored events of the day up to and with this one.
        day : Day
            Counters of the day; a question is added to them.
        groups : mutable mapping
            Running groups by key; the event is added to its group.

        Returns
        -------
        place : Place or None
            None if a question is due and the day has no room for it.
        """
        group = groups.get(key)
        if group is None or at_ms - group.last_ms > self.pause_ms:
            group = groups[key] = Group(event_id, at_ms)
        if group.events >= group.due and day.questions < self.most(events):
            day.questions += 1
            group.question += 1
            group.due = max(group.events, 1) * self.growth
        o_covered = group.events < group.due
        group.events += 1
        group.last_ms = max(group.last_ms, at_ms)
        return Place(group.id, group.question) if o_covered else None

    def ask(
        self, events: Iterable[tuple[int, Hashable, str, int]], day: Day | None = None
    ) -> list[Place | None]:
        """
        Places of the events of one day that have a reason to be reviewed, in stream order.

        Parameters
        ----------
        events : iterable of tuple
            For each event its number among all events of the day (from 1 on), its key, its id, and
            its event time.
        day : Day or None
            Receives the counters.
        """
        day, groups = day or Day(), {}
        return [
            self.place(key, event_id, at_ms, number, day, groups)
            for number, key, event_id, at_ms in events
        ]
