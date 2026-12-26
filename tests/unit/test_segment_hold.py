"""Tests for the segment hold: explanation without labels, probe, cap, and release."""

import copy

import numpy as np
import pytest

from driftguard.common.clock import DAY_MS
from driftguard.common.config import load_config
from driftguard.common.settings import REPO_ROOT
from driftguard.recovery import hold as h
from driftguard.recovery.parts import (
    BANDS,
    part_name,
    part_of,
    select_for_review,
    sent_by_holds,
)

pytestmark = pytest.mark.unit
SEGMENTS = ["mail", "web", "dns"]
MAIL, WEB, DNS = (len(BANDS) * i for i in range(3))  # the part "passed clearly" of each segment
ALARM = 2
NOTHING = np.zeros(0, dtype=np.int64)


def _config(**changes):
    config = copy.deepcopy(load_config(REPO_ROOT / "configs" / "segment_hold.yaml").data)
    config["surge"] = {"factor": 3, "min_share": 0.02}
    config["evidence"] = {"blame": 0.7, "error_rate": 0.2}
    return {**config, **changes}


def _day(**parts):
    """Events per part: `mail`, `web`, `dns`, and `web_alarm` for alarms in the same segment."""
    day = np.zeros(len(SEGMENTS) * len(BANDS), dtype=np.int64)
    for name, count in parts.items():
        segment, _, band = name.partition("_")
        day[SEGMENTS.index(segment) * len(BANDS) + (ALARM if band else 0)] = count
    return day


NORMAL = _day(mail=500, web=300, web_alarm=150, dns=10)


def _hold(**changes):
    hold = h.SegmentHold(_config(**changes), len(SEGMENTS))
    hold.reset(0, np.stack([NORMAL, _day(mail=400, web=350, web_alarm=100, dns=5)]))
    return hold


def _labelled(part=0, n=0, wrong=0, at_day=1, weight=1.0):
    return (
        np.full(n, at_day * DAY_MS),
        np.full(n, part),
        (np.arange(n) < wrong).astype(int),
        np.full(n, weight),
    )


def _step(hold, day, counts=NORMAL, reviewed=(NOTHING, NOTHING), labelled=None):
    return hold.step(day * DAY_MS, counts, reviewed, labelled or _labelled())


def _review(hold, part, n, wrong):
    """What the hold sends to review of n events in a part, with the first `wrong` of them wrong."""
    # enough other events come before each one to stay under the cap
    sent = hold.route(np.tile([MAIL] * 25 + [part], n))
    count = int(sent.sum())
    return np.full(count, part), (np.arange(count) < wrong).astype(int)


# ----- parts and the explanation without labels -----


def test_parts_combine_the_segment_and_the_score_band():
    segment, score = np.array([0, 0, 0, 2]), np.array([0.1, 0.5, 0.9, 0.9])
    parts = part_of(segment, score, 0.8, [0.4, 1.0])
    assert parts.tolist() == [0, 1, 2, 8]
    assert part_name(8, SEGMENTS) == "dns, alarm"


@pytest.mark.parametrize(
    ("day", "cause", "kind", "part"),
    [
        (_day(mail=500, web=300, web_alarm=150, dns=200), "dns", h.SURGE, DNS),
        (_day(mail=500, web=300, web_alarm=150, dns_alarm=200), "dns", h.SURGE, DNS + ALARM),
        (_day(mail=0, web=300, web_alarm=150, dns=10), "mail", h.COLLAPSE, None),
        (_day(mail=500, web=20, web_alarm=700, dns=10), "web", h.SURGE, WEB + ALARM),
    ],
)
def test_a_change_of_one_segment_is_named(day, cause, kind, part):
    shift = h.explain_shift(day, h.Seen.of(NORMAL[None]), factor=3, min_share=0.02)
    assert (SEGMENTS[shift.cause], shift.kind, shift.part) == (cause, kind, part)
    assert shift.blame == pytest.approx(1.0)


@pytest.mark.parametrize(
    "day",
    [
        NORMAL * 10,  # a busier day with the same mix
        NORMAL // 10,
        _day(mail=500, web=300, web_alarm=150, dns=25),  # a small segment that stays small
        _day(mail=250, web=300, web_alarm=150, dns=10),  # less, but not silent
        _day(),  # another model decided every event, so nothing is known
    ],
)
def test_ordinary_days_are_not_explained(day):
    assert h.explain_shift(day, h.Seen.of(NORMAL[None]), factor=3, min_share=0.05) is None


def test_a_silent_segment_does_not_hide_a_surge_that_can_be_reviewed():
    """Mail stops and DNS appears on the same day: two causes, but one part to review."""
    day = _day(mail=0, web=300, web_alarm=150, dns=400)
    shift = h.explain_shift(day, h.Seen.of(NORMAL[None]), factor=3, min_share=0.02)
    assert shift.blame < 0.7 and shift.part == DNS and shift.part_blame == pytest.approx(1.0)
    hold = _hold()
    _step(hold, 1, day)
    assert list(hold.holds) == [DNS]


# ----- probe, confirmation, release -----


def test_a_surge_is_probed_first_and_held_when_the_verdicts_are_bad():
    hold = _hold()
    surge = _day(mail=500, web=300, web_alarm=150, dns=300)
    _step(hold, 1, surge)
    reviewed = _review(hold, DNS, 200, wrong=45)
    assert len(reviewed[0]) == 50  # the probe
    assert not _review(hold, WEB, 200, wrong=0)[0].any()  # nothing else is sent
    _step(hold, 2, surge, reviewed)
    assert hold.holds[DNS].o_sure
    assert [event.kind for event in hold.events] == [h.HOLD, h.CONFIRM]
    assert len(_review(hold, DNS, 200, wrong=0)[0]) == 200  # no longer limited to a probe


def test_a_surge_is_released_when_the_verdicts_are_good_and_not_held_again():
    hold = _hold()
    surge = _day(mail=500, web=300, web_alarm=150, dns=300)
    _step(hold, 1, surge)
    _step(hold, 2, surge, _review(hold, DNS, 200, wrong=3))
    assert not hold.holds and hold.events[-1].kind == h.RELEASE
    assert hold.events[-1].evidence == {"reviews": 50, "wrong": 3}
    for day in range(3, 10):
        _step(hold, day, surge)
    assert not hold.holds and len(hold.events) == 2
    _step(hold, 10, _day(mail=500, web=300, web_alarm=150, dns=4000))
    assert list(hold.holds) == [DNS]  # a much larger surge is a new question


def test_too_few_verdicts_decide_nothing():
    hold = _hold()
    surge = _day(mail=500, web=300, web_alarm=150, dns=300)
    _step(hold, 1, surge)
    _step(hold, 2, surge, _review(hold, DNS, 29, wrong=29))
    assert not hold.holds[DNS].o_sure and len(hold.events) == 1
    assert len(_review(hold, DNS, 200, wrong=0)[0]) == 21  # the rest of the probe


def test_a_confirmed_hold_ends_when_the_model_is_right_again():
    hold = _hold()
    surge = _day(mail=500, web=300, web_alarm=150, dns=300)
    _step(hold, 1, surge)
    _step(hold, 2, surge, _review(hold, DNS, 50, wrong=50))
    _step(hold, 3, surge, _review(hold, DNS, 60, wrong=0))
    assert hold.holds  # 50 of the newest 100 verdicts are still wrong
    _step(hold, 4, surge, _review(hold, DNS, 100, wrong=0))
    assert not hold.holds and "reliable" in hold.events[-1].reason


def test_another_model_ends_every_hold():
    hold = _hold()
    _step(hold, 1, _day(mail=500, web=300, web_alarm=150, dns=300))
    hold.reset(2 * DAY_MS, NORMAL[None])
    assert not hold.holds and "another model" in hold.events[-1].reason
    assert not hold.route(np.full(100, DNS)).any()


def test_an_uncertain_explanation_does_nothing():
    """Two segments surge alike, so neither is the cause."""
    hold = h.SegmentHold(_config(), len(SEGMENTS))
    hold.reset(0, _day(mail=900, web=5, dns=5)[None])
    shift = _step(hold, 1, _day(mail=900, web=200, dns=200))
    assert shift.part_blame == pytest.approx(0.5) and not hold.holds and not hold.events


# ----- labelled evidence -----


def test_labels_start_a_hold_without_a_surge():
    hold = _hold()
    _step(hold, 1, labelled=_labelled(WEB + ALARM, 100, wrong=60))
    assert hold.holds[WEB + ALARM].o_sure and hold.events[0].reason == "labels"


@pytest.mark.parametrize(
    "labelled",
    [
        _labelled(WEB, 49, wrong=49),  # too few rows
        _labelled(WEB, 100, wrong=22),  # the lower bound is below the limit
        _labelled(),
    ],
)
def test_weak_labelled_evidence_does_nothing(labelled):
    hold = _hold()
    _step(hold, 1, labelled=labelled)
    assert not hold.holds


def test_errors_spread_over_several_parts_blame_none():
    hold = _hold()
    rows = [_labelled(part, 100, wrong=60) for part in (MAIL, WEB, DNS)]
    _step(hold, 1, labelled=tuple(np.concatenate(columns) for columns in zip(*rows, strict=True)))
    assert not hold.holds


def test_sampled_labels_count_for_what_they_stand_for():
    """Attacks are sampled ten times as sparsely, so the alarms are right far more often."""
    right, wrong = _labelled(WEB + ALARM, 100, wrong=0, weight=10.0), _labelled(WEB + ALARM, 60, 60)
    both = tuple(np.concatenate(columns) for columns in zip(right, wrong, strict=True))
    held = []
    for labelled in (both, (*both[:3], np.ones(160))):
        hold = _hold()
        _step(hold, 1, labelled=labelled)
        held.append(list(hold.holds))
    assert held == [[], [WEB + ALARM]]  # 60 of 1,060 are wrong, not 60 of 160


def test_evidence_from_before_a_release_does_not_start_the_hold_again():
    hold = _hold()
    old = _labelled(WEB + ALARM, 100, wrong=60, at_day=1)
    _step(hold, 1, labelled=old)
    _step(hold, 3, reviewed=_review(hold, WEB + ALARM, 60, wrong=0), labelled=old)
    assert not hold.holds
    _step(hold, 4, labelled=_labelled(WEB + ALARM, 100, wrong=60, at_day=3))
    assert hold.holds  # newer events are wrong again


# ----- cap -----


def _one_by_one(hold, parts):
    """What `route` must do, event by event."""
    sent, out = 0, np.zeros(len(parts), dtype=bool)
    left = {n: hold.config["probe"] - x.sent for n, x in hold.holds.items() if not x.o_sure}
    for i, part in enumerate(parts):
        if (
            part in hold.holds
            and left.get(part, 1) > 0
            and sent + 1 <= hold.config["cap"] * (i + 1)
        ):
            out[i], sent = True, sent + 1
            if part in left:
                left[part] -= 1
    return out


@pytest.mark.parametrize("cap", [0.02, 0.05, 0.3])
def test_reviews_follow_the_cap_and_the_probe_event_by_event(cap):
    rng = np.random.default_rng(0)
    for _ in range(40):
        hold = _hold(cap=cap, probe=30)
        for part in (DNS, WEB + ALARM, WEB):
            sent_before = int(rng.integers(0, 35))
            hold.holds[part] = h.Hold(part, 0, bool(rng.random() < 0.4), [], sent_before)
        mix = rng.dirichlet(np.full(4, 0.5))
        parts = rng.choice([MAIL, WEB, WEB + ALARM, DNS], size=1500, p=mix)
        expected = _one_by_one(hold, parts)
        sent = hold.route(parts)
        np.testing.assert_array_equal(sent, expected)
        assert (np.cumsum(sent) <= cap * np.arange(1, 1501) + 1e-9).all()


@pytest.mark.parametrize("batch", [1, 7, 256])
def test_reviews_do_not_depend_on_how_a_day_is_cut_into_batches(batch):
    """The scoring consumer sees a day in batches, the replay sees it at once."""
    rng = np.random.default_rng(1)
    for _ in range(10):
        left = {DNS: int(rng.integers(0, 40)), WEB + ALARM: None, WEB: int(rng.integers(0, 40))}
        parts = rng.choice([MAIL, WEB, WEB + ALARM, DNS], size=1500, p=rng.dirichlet(np.ones(4)))
        whole = select_for_review(parts, left, 0.05)
        rest, reviews, sent = dict(left), 0, []
        for first in range(0, len(parts), batch):
            part = parts[first : first + batch]
            review = select_for_review(part, rest, 0.05, first, reviews)
            reviews += int(review.sum())
            for number in (DNS, WEB):
                rest[number] -= int((review & (part == number)).sum())
            sent.append(review)
        np.testing.assert_array_equal(np.concatenate(sent), whole)


def test_a_day_over_its_cap_sends_nothing_until_enough_events_have_passed():
    part = np.full(100, DNS)
    review = select_for_review(part, {DNS: None}, 0.05, events=100, reviews=8)
    assert review.sum() == 2 and np.flatnonzero(review).tolist() == [79, 99]


def test_a_probe_is_complete_after_one_day_even_when_the_cap_binds():
    hold = _hold()
    surge = _day(mail=500, web=300, web_alarm=150, dns=900)
    _step(hold, 1, surge)
    assert hold.route(np.full(2000, DNS)).sum() == 50
    # while the answers are missing, nothing more is sent
    _step(hold, 2, surge)
    assert hold.route(np.full(2000, DNS)).sum() == 0 and DNS in hold.holds


# ----- unusual events under the same cap -----


def _two_reasons(parts, unusual, left, cap):
    """What must happen event by event: first the hold, then the detector, both under one cap."""
    left, sent, review = dict(left), 0, np.zeros(len(parts), dtype=bool)
    held = review.copy()
    for i, part in enumerate(parts):
        by_hold = part in left and left[part] != 0
        if (by_hold or unusual[i]) and sent + 1 <= cap * (i + 1) + 1e-9:
            review[i], held[i], sent = True, by_hold, sent + 1
            if by_hold and left[part] is not None:
                left[part] -= 1
    return review, held


@pytest.mark.parametrize("batch", [1, 7, 1500])
def test_held_parts_and_unusual_events_share_one_cap(batch):
    rng = np.random.default_rng(2)
    for _ in range(20):
        left = {DNS: int(rng.integers(0, 40)), WEB + ALARM: None}
        parts = rng.choice([MAIL, WEB, WEB + ALARM, DNS], size=1500, p=rng.dirichlet(np.ones(4)))
        unusual = rng.random(1500) < rng.choice([0.0, 0.01, 0.2])
        review, held = _two_reasons(parts, unusual, left, 0.05)
        rest, sent, by_hold = dict(left), [], []
        for first in range(0, len(parts), batch):
            part, own = parts[first : first + batch], unusual[first : first + batch]
            reviews = int(sum(s.sum() for s in sent))
            sent.append(select_for_review(part, rest, 0.05, first, reviews, own))
            by_hold.append(sent_by_holds(part, sent[-1], rest))
            rest[DNS] -= int((by_hold[-1] & (part == DNS)).sum())
        np.testing.assert_array_equal(np.concatenate(sent), review)
        np.testing.assert_array_equal(np.concatenate(by_hold), held)


def test_unusual_events_need_no_hold():
    unusual = np.zeros(1000, dtype=bool)
    unusual[500:700] = True
    review = select_for_review(np.full(1000, MAIL), {}, 0.05, single=unusual)
    # a quota of 25 has built up by then, and it grows by one for every 20 events
    assert review.sum() == 35 and not review[~unusual].any()
    assert not sent_by_holds(np.full(1000, MAIL), review, {}).any()
