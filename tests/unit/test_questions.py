"""Tests for the questions about groups of near-identical events."""

from collections import Counter

import numpy as np
import pytest

from driftguard.common.clock import MINUTE_MS
from driftguard.data.registry import DATASETS, dataset_config
from driftguard.recovery.questions import Day, Place, Questions
from driftguard.training.deps import model_features

pytestmark = pytest.mark.unit
CONFIG = {
    "columns": ["bytes"],
    "range_factor": 4,
    "pause_minutes": 60,
    "ask_again_at": 10,
    "at_start": 50,
    "per_event": 0.001,
}


def events(count):
    """The first events of a day, all of one group and a second apart."""
    return [(i + 1, "a", f"a{i}", 1000 * i) for i in range(count)]


def test_a_range_of_values_spans_the_factor():
    ranges = Questions(CONFIG).ranges(np.array([-5, 0, 0.9, 1, 6, 7, 30, 31, 126, 127]))
    assert ranges.tolist() == [0, 0, 0, 1, 1, 2, 2, 3, 3, 4]


def test_a_group_asks_at_its_start_and_after_every_tenfold_growth():
    day = Day()
    places = Questions(CONFIG).ask(events(1240), day)
    assert {place.group for place in places} == {"a0"}
    assert Counter(place.question for place in places) == {1: 10, 2: 90, 3: 900, 4: 240}
    assert [place.question for place in places] == sorted(place.question for place in places)
    # an answer never counts for more than ten times the events that were there when it was given
    assert day.questions == 4


def test_a_pause_ends_a_group_and_the_next_event_names_a_new_one():
    questions, hour = Questions(CONFIG), 60 * MINUTE_MS
    stream = [(1, "a", "e1", 0), (2, "a", "e2", hour), (3, "a", "e3", 2 * hour + 1)]
    assert questions.ask(stream) == [Place("e1"), Place("e1"), Place("e3")]


def test_an_event_that_arrives_late_joins_its_group():
    """Another partition can be behind; the newest event decides when a pause begins."""
    hour = 60 * MINUTE_MS
    stream = [(1, "a", "e1", 2 * hour), (2, "a", "e2", 0), (3, "a", "e3", 3 * hour)]
    assert Questions(CONFIG).ask(stream) == [Place("e1")] * 3


def test_a_day_without_room_leaves_new_groups_to_the_model():
    questions = Questions(CONFIG | {"at_start": 1})
    day = Day()
    first = questions.ask([(1, "a", "a0", 0), (2, "b", "b0", 1), (3, "a", "a1", 2)], day)
    # the answer about the first group still counts for its later events
    assert first == [Place("a0"), None, Place("a0")] and day.questions == 1


def test_a_question_that_found_no_room_is_asked_as_soon_as_there_is_some():
    """One question per 1,000 events of the day: at 2,000 there is room for the second one."""
    questions, day, groups = Questions(CONFIG | {"at_start": 0}), Day(), {}

    def place(number, key):
        return questions.place(key, f"{key}{number}", number, number, day, groups)

    assert place(999, "a") is None
    # the event before belongs to the group, although nobody was asked about it
    assert place(1000, "a") == Place("a999")
    assert place(1001, "b") is place(1999, "b") is None
    assert place(2000, "b") == Place("b1001") and day.questions == 2


def test_a_late_question_counts_for_ten_times_what_was_there_when_it_was_asked():
    """Otherwise a group that had to wait for room would have to ask again at once."""
    questions = Questions(CONFIG | {"at_start": 1, "per_event": 0})
    day, groups = Day(questions=1), {}
    for i in range(95):
        assert questions.place("a", f"a{i}", i, i + 1, day, groups) is None
    day.questions = 0  # there is room again
    places = [questions.place("a", f"a{i}", i, i + 1, day, groups) for i in range(95, 1000)]
    assert places == [Place("a0")] * (950 - 95) + [None] * 50


def test_a_group_that_cannot_ask_again_goes_on_without_a_person():
    questions = Questions(CONFIG | {"at_start": 1})
    places = questions.ask(events(12))
    assert places == [Place("a0")] * 10 + [None] * 2


@pytest.mark.parametrize("dataset", DATASETS)
def test_every_source_names_columns_that_its_events_have(dataset):
    config, known = dataset_config(dataset)["reviews"], set(model_features(dataset))
    assert config["show"] and set(config["show"]) <= known
    if "groups" in config:
        assert set(Questions(config["groups"]).columns) <= known


@pytest.mark.parametrize("wrong", [{"range_factor": 1}, {"ask_again_at": 1}])
def test_a_rule_that_could_never_group_anything_is_refused(wrong):
    with pytest.raises(ValueError, match="range_factor"):
        Questions(CONFIG | wrong)
