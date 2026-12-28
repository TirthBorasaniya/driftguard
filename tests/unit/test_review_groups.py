"""Tests for E10: whose answer counts, what it spoils, the choice, and the closed days."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from driftguard.benchmark import review_groups as e10
from driftguard.benchmark.unknown_attacks import Traffic
from driftguard.common.clock import DAY_MS, MINUTE_MS
from driftguard.common.config import load_config
from driftguard.common.render import render_headline, render_readme
from driftguard.common.results import load_results, write_results
from driftguard.common.settings import REPO_ROOT
from driftguard.data.registry import (
    DATASETS,
    REPLAYED,
    dataset_config,
    feature_names,
    group_rule,
)
from driftguard.recovery.questions import Day
from driftguard.streamfeatures.windows import BEHAVIOR_FEATURES

pytestmark = pytest.mark.unit
INPUTS = [*feature_names("cicids2017"), *BEHAVIOR_FEATURES]
MONDAY_MS = 1_499_040_000_000
# columns that the rule does not compare: the score that a fake model gives, and the day
SCORE, DAY = INPUTS.index("flow_iat_mean"), INPUTS.index("idle_max")


def _config():
    return copy.deepcopy(load_config(REPO_ROOT / "configs" / "eval" / "e10.yaml").data)


# ----- protocol -----


@pytest.mark.parametrize("dataset", [*DATASETS, *REPLAYED])
def test_groups_are_on_only_where_a_result_shows_that_shared_answers_hold(dataset):
    """A source without a result of its own stays without groups (DECISIONS D-060)."""
    flows, edits = (
        load_results(name)["metrics"] for name in ("e10_review_groups", "e11_wikipedia")
    )
    holds = {
        "cicids2017": flows["chosen"] == flows["in_use"],
        "wikipedia": edits["answers"]["shared_answers_hold"] == "passed",
    }
    assert (group_rule(dataset) is not None) == holds.get(dataset, False)


def test_the_run_uses_the_rule_and_the_limits_of_the_live_stack():
    settings, source = e10.Settings.load(_config()), dataset_config("cicids2017")
    assert settings.groups == source["reviews"]["groups"]
    assert settings.groups["per_event"] in settings.e10["limits"]
    assert settings.policy["review_budget"] in settings.e10["review_limit"]["budgets"]
    assert settings.cap == 0.05 and list(e10.WAYS) == settings.e10["ways"]
    # the live stack groups by the size columns of its config, and by nothing else
    assert e10.WAYS[settings.e10["in_use"]] == ("sizes",)
    day = Day()
    once = settings.rule(ask_again_at=None).ask([(i, 1, str(i), i) for i in range(5000)], day)
    assert {place.question for place in once} == {1} and day.questions == 1


def test_the_days_of_e9_stay_closed():
    config, opened = _config(), []
    assert not e10.CLOSED & set(config["days"])
    config["days"].append("friday")
    with pytest.raises(ValueError, match="tuning days only"):
        e10.run_e10(e10.Settings.load(config), opened.append)
    assert opened == []


# ----- answers -----


def _days(label, minutes, names=("monday",), number=None):
    n = len(label)
    number = np.zeros(n, dtype=np.int64) if number is None else np.asarray(number)
    traffic = Traffic(
        x=np.zeros((n, len(INPUTS)), dtype=np.float32),
        label=np.asarray(label, dtype=np.int8),
        family=np.where(np.asarray(label) == 1, "attack", "BENIGN"),
        attempted=np.zeros(n, dtype=bool),
        event_time=MONDAY_MS + number * DAY_MS + np.asarray(minutes) * MINUTE_MS,
    )
    hosts = np.zeros((n, 2), dtype=np.int64)
    return e10.Days(traffic, list(names), number, np.zeros(n, dtype=np.int64), hosts)


def test_a_shared_answer_decides_and_spoils_what_follows_until_the_next_question():
    """Twenty events of one group: three normal ones, then an attack that one more event ends."""
    label = [0, 0, 0] + [1] * 16 + [0]
    days, review = _days(label, np.arange(20)), np.ones(20, dtype=bool)
    rule = e10.Settings.load(_config()).rule()
    nothing = np.zeros((20, 0), dtype=np.int64)
    asker = e10.ask(days, review, "addresses", rule, np.zeros(20), nothing)
    assert asker.tolist() == [0] * 10 + [10] * 10
    alarm, block = np.zeros(20, dtype=bool), days.traffic.blocks(10)
    result = e10.answer(days, block, alarm, asker)
    counts = dict(zip(e10.COUNTS, result.counts.sum(axis=0), strict=True))
    # seven attacks after a normal first event, and one normal event after an attack
    assert counts == {
        "events": 20,
        "questions": 2,
        "decided": 20,
        "wrong": 8,
        "missed": 7,
        "gain": 9 - 1,
    }
    assert np.flatnonzero(result.found).tolist() == list(range(10, 20))
    # with the opposite of the right answer exactly the others are wrong
    opposite = e10.answer(days, block, alarm, asker, np.ones(20, dtype=bool))
    assert opposite.counts[:, e10.COUNTS.index("wrong")].sum() == 12
    alone = e10.ask(days, review, e10.ALONE, rule, np.zeros(20), nothing)
    spoiled = e10.answer(days, block, alarm, alone).counts.sum(axis=0)
    assert spoiled[1:5].tolist() == [20, 20, 0, 0]


def test_groups_end_with_their_day_and_an_event_out_of_review_belongs_to_none():
    days = _days([1] * 6, [1430, 1431, 1432, 0, 1, 2], ("a", "b"), [0, 0, 0, 1, 1, 1])
    review = np.array([True, False, True, True, True, True])
    rule = e10.Settings.load(_config()).rule()
    asker = e10.ask(days, review, "addresses", rule, np.zeros(6), np.zeros((6, 0)))
    assert asker.tolist() == [0, e10.NOBODY, 0, 3, 3, 3]


def test_every_day_begins_with_its_own_room_for_questions():
    """No event is like another one: 2 questions at once, and one more for every 10 events."""
    days = _days([0] * 80, [*range(40)] * 2, ("a", "b"), [0] * 40 + [1] * 40)
    rule = e10.Settings.load(_config()).rule(at_start=2, per_event=0.1)
    review, sizes = np.ones(80, dtype=bool), np.zeros((80, 0))
    asked = e10.ask(days, review, "same_score", rule, np.arange(80.0), sizes) != e10.NOBODY
    assert asked[:40].sum() == asked[40:].sum() == 6


def test_the_fewest_questions_win_among_the_ways_that_spoil_little():
    def way(questions, wrong):
        return {"questions_of_all_days": {"value": questions}, "wrong": {"value": wrong}}

    ways = {"alone": way(900, 0), "addresses": way(10, 0.4), "sizes": way(80, 0.0009)}
    assert e10.choose(ways, 0.001) == "sizes"
    assert e10.choose({**ways, "sizes": way(80, 0.0011)}, 0.001) == "alone"


@pytest.mark.parametrize(
    ("tuesday", "low", "high", "expected"),
    [
        (29, -0.1, 0.0, (True, True, True)),
        # as many answers on one of the days
        (30, 0.1, 0.2, (False, True, False)),
        # it finds less, and the interval says so
        (29, -0.2, -0.01, (True, False, False)),
    ],
)
def test_the_limit_in_questions_stays_only_if_both_conditions_hold(tuesday, low, high, expected):
    def per_day(monday, tuesday):
        return {"monday": {"value": monday}, "tuesday": {"value": tuesday}}

    against = {"low": low, "high": high}
    ours = {"kind": "questions", "value": 0.001, "questions": per_day(10, tuesday)}
    limits = [
        {"kind": "classifier", "value": None, "questions": per_day(0, 0)},
        {"kind": "events", "value": 0.05, "questions": per_day(20, 30)},
        {**ours, "value": 0.002, "questions": per_day(90, 90)},
        {**ours, "against_events": against},
    ]
    assert tuple(e10.judge(limits, 0.001).values()) == expected


def test_the_highest_scores_are_judged_by_the_minutes_before():
    minutes = [0, 1, 2, 3, 10, 11, 12, 0, 1]
    days = _days([0] * 9, minutes, ("a", "b"), [0] * 7 + [1] * 2)
    score = np.array([0.1, 0.2, 0.3, 0.9, 0.25, 0.35, 0.95, 0.9, 0.9])
    passed = score < 0.94
    block = days.traffic.blocks(10)
    chosen = e10.highest_of_the_last_block(days, block, score, passed, 0.5)
    # above the median of the first ten minutes; the first block of each day sends nothing
    assert np.flatnonzero(chosen).tolist() == [5]


# ----- whole run on small days -----


def small_day(day):
    """
    Ordinary traffic; from Tuesday on a flood of near-identical events of an unknown attack.

    Just before the flood some ordinary events pass between the same two hosts.
    """
    number = ["monday", "tuesday", "wednesday"].index(day)
    rng, n, flood = np.random.default_rng(number), 20_000, 1500 if number else 0
    minute = np.concatenate([rng.uniform(0, 480, n), rng.uniform(245, 285, flood)])
    x = np.zeros((n + flood, len(INPUTS)), dtype=np.float32)
    for name in dataset_config("cicids2017")["reviews"]["groups"]["columns"]:
        x[:, INPUTS.index(name)] = np.concatenate([rng.lognormal(3, 3, n), np.full(flood, 40)])
    x[:, INPUTS.index("protocol")], x[:, INPUTS.index("dst_port")] = 6, 80
    # the flood lies between the limits at 1% and at 0.1% of the normal events
    x[:, SCORE] = np.concatenate([rng.random(n), rng.uniform(0.9915, 0.998, flood)])
    x[:, DAY] = number
    hosts = np.concatenate([rng.integers(1, 40, (n, 2)), np.zeros((flood, 2), dtype=np.int64)])
    if number:
        before = np.flatnonzero((minute[:n] > 230) & (minute[:n] < 244))[:4]
        x[before, SCORE], hosts[before] = 0.995, 0
    label = (np.arange(n + flood) >= n).astype(np.int8)
    order = np.argsort(minute, kind="stable")
    traffic = Traffic(
        x=x[order],
        label=label[order],
        family=np.where(label == 1, f"flood of {day}", "BENIGN")[order],
        attempted=np.zeros(n + flood, dtype=bool),
        event_time=MONDAY_MS + number * DAY_MS + (minute[order] * MINUTE_MS).astype(np.int64),
    )
    return traffic, hosts[order]


class Booster:
    """Knows the score of every event, and refuses the day that it was trained on."""

    def __init__(self, x):
        self.taught = set(np.unique(x[:, DAY]).tolist())

    def predict(self, rows, num_threads):
        seen = set(np.unique(rows[:, DAY]).tolist())
        assert len(self.taught) == 2 and (seen == self.taught or not seen & self.taught)
        return rows[:, SCORE].astype(np.float64)


@pytest.fixture(scope="module")
def result():
    config = _config()
    config["seeds"], config["limits"] = [1, 2], [0.02, 0.01]
    config["bootstrap"]["resamples"] = 200
    settings, told = e10.Settings.load(config), []
    settings.groups["per_event"] = 0.01
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            e10, "train_model", lambda x, *args: (SimpleNamespace(booster_=Booster(x)), 1.0)
        )
        metrics = e10.run_e10(settings, small_day, workers=2, say=told.append)
    return metrics, told


def test_groups_of_equal_sizes_need_few_answers_and_spoil_nothing(result):
    metrics, told = result
    ways = metrics["ways"]
    assert metrics["chosen"] == metrics["in_use"] == "sizes"
    assert ways["sizes"]["wrong"]["value"] == ways["alone"]["wrong"]["value"] == 0
    # the flood of a day asks four times
    alone, sizes = (ways[name]["questions"]["tuesday"]["value"] for name in ("alone", "sizes"))
    assert alone - sizes > 1450 and ways["alone"]["events_per_question"] == 1
    assert 100 < ways["alone"]["questions"]["monday"]["value"] < 250
    assert any("monday by a model of the other days" in line for line in told)


def test_events_between_the_same_hosts_are_not_near_identical(result):
    """The first event is ordinary traffic, so the start of the flood gets the wrong answer."""
    addresses = result[0]["ways"]["addresses"]
    assert addresses["wrong"]["value"] > result[0]["most_wrong"]
    assert addresses["missed"] == 2 * 6  # up to the second question of each flood


def test_a_limit_on_questions_leaves_room_for_the_flood(result):
    metrics = result[0]
    classifier, events, *questions = metrics["limits"]
    assert classifier["mean_share_found"] < 0.01 < events["mean_share_found"] < 0.5
    main = questions[-1]
    assert (main["kind"], main["value"]) == ("questions", 0.01)
    assert main["mean_share_found"] == pytest.approx(1.0)
    for day in metrics["days"]:
        assert main["questions"][day]["value"] <= 50 + 0.01 * metrics["events"][day]
    assert main["against_events"]["low"] > 0
    assert metrics["criteria"] == {"fewer_answers": True, "finds_no_less": True, "stays": True}
    interval = main["net_per_1000_events"]
    assert interval["low"] <= interval["value"] <= interval["high"] and interval["value"] > 0


def test_wrong_reviewers_and_other_values_are_reported_next_to_the_result(result):
    plan = result[0]["sensitivity"]
    # in a group one mistake decides up to nine tenths of a flood
    assert plan["reviewers"]["events"]["wrong"]["value"] == pytest.approx(0.1, abs=0.03)
    assert plan["reviewers"]["questions"]["wrong"]["value"] > 0
    rows = {(row["setting"], row["value"]): row for row in plan["variants"]}
    assert len(rows) == 6
    use = result[0]["ways"]["sizes"]["questions_of_all_days"]["value"]
    never, wide = rows["ask_again_at", None], rows["range_factor", 16]
    assert never["questions_of_all_days"]["value"] < use
    assert wide["questions_of_all_days"]["value"] < use


def test_the_review_limit_is_compared_with_as_many_reviews_spread_evenly(result):
    rows = result[0]["review_limit"]
    assert [row["kind"] for row in rows] == ["band", "evenly"] * 5 + ["newest"] * 2
    for band, evenly in zip(rows[:10:2], rows[1:10:2], strict=True):
        assert band["value"] == evenly["value"]
        assert band["decided"] == pytest.approx(evenly["decided"], abs=3)
        assert band["wrong"]["value"] == evenly["wrong"]["value"] == 0
    share = [row["decided"] for row in rows[:10:2]]
    assert share == sorted(share)


def test_the_readme_says_that_the_days_are_no_test_and_gives_both_conditions(result, tmp_path):
    metrics = copy.deepcopy(result[0])
    metrics["criteria"] |= {"finds_no_less": False, "stays": False}
    write_results("e10_review_groups", metrics, None, results_dir=tmp_path)
    block = "<!-- results:e10_review_groups:start -->\n<!-- results:e10_review_groups:end -->\n"
    text = render_readme(block, tmp_path)
    assert text.splitlines()[1].startswith("**Tuning days, not a test.**")
    assert "| Same sizes (in use) |" in text and "Chosen: same sizes" in text
    assert "needs fewer answers on every day: yes" in text
    assert "finds no less of the unknown attacks: **no**" in text
    assert "| flood of tuesday (1,500) |" in text and "| Never asks again |" in text
    assert "tuning days, not a test" in render_headline(tmp_path)
