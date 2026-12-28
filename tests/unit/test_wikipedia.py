"""Edits of a wiki: which ones count, what they are labelled, and that nothing later is used."""

import copy

import numpy as np
import pytest

from driftguard.common.clock import DAY_MS
from driftguard.data import wikipedia
from driftguard.data.registry import dataset_config
from driftguard.data.wikipedia import (
    BOT,
    COLUMNS,
    HOUR_MS,
    INPUT_COLUMNS,
    LABEL_COLUMNS,
    NOBODY,
    PERSON,
    load_edits,
    read_history,
    to_edits,
)
from tests.unit.edits import (
    ACCOUNTS,
    HELPER,
    MINUTE_MS,
    START,
    Author,
    Wiki,
    random_wiki,
    write_dump,
)

pytestmark = pytest.mark.unit
CONFIG = dataset_config("wikipedia")
FEATURES = [spec["name"] for spec in CONFIG["features"]]
ANNA, BORIS, *_ = ACCOUNTS
VISITOR = Author("10.0.0.1", "ip")
NOON = START + 12 * HOUR_MS
WINDOW_MS = 48 * HOUR_MS
END = START + 90 * DAY_MS


def edits_of(wiki, tmp_path, known_ms=END, end_ms=END, until_ms=None):
    """The edits of a wiki as an evaluation sees them in a dump of this moment."""
    path = write_dump(tmp_path / f"{known_ms}.tsv.bz2", wiki.lines(known_ms))
    until_ms = until_ms or known_ms
    rows = read_history(path, START - 9 * DAY_MS, until_ms, CONFIG)
    return to_edits(rows, end_ms, until_ms, CONFIG)


def page_with(*steps):
    """A page with a first version `good`, and then these (time after noon, author, content)."""
    wiki = Wiki()
    wiki.edit(NOON - DAY_MS, 1, ANNA, "good")
    for after, author, content in steps:
        wiki.edit(NOON + after, 1, author, content)
    return wiki


# ----- the file -----


def test_the_columns_are_those_of_the_documentation():
    assert len(COLUMNS) == len(set(COLUMNS)) == 78
    places = {"event_user_is_cross_wiki": 23, "page_id": 29, "user_id": 42, "revision_id": 61}
    assert {name: COLUMNS.index(name) + 1 for name in places} == places
    assert not set(INPUT_COLUMNS) & set(LABEL_COLUMNS)
    # what the dump says about today, or about the fate of an edit, is no input
    later = {"event_user_text", "event_user_groups", "event_user_is_bot_by", "page_namespace"}
    later |= {name for name in COLUMNS if "deleted" in name or "reverted" in name}
    assert not later & set(INPUT_COLUMNS)


def test_lines_outside_of_the_period_are_not_even_read(tmp_path):
    wiki = random_wiki(0, 12, seed=1)
    lines = wiki.lines(END)
    until_ms = START + 6 * DAY_MS
    known = {column: i for i, column in enumerate(COLUMNS)}
    for i, line in enumerate(lines):
        values = line.split("\t")
        if values[known["event_timestamp"]] >= "2019-03-07":
            values[known["revision_minor_edit"]] = "neither"
            lines[i] = "\t".join(values)
    path = write_dump(tmp_path / "broken.tsv.bz2", lines)
    rows = read_history(path, START, until_ms, CONFIG)
    assert rows["at"].min() >= START and rows["at"].max() < until_ms
    with pytest.raises(ValueError, match="unexpected boolean"):
        read_history(path, START, END, CONFIG)
    with pytest.raises(ValueError, match="no edit between"):
        read_history(path, END, END + DAY_MS, CONFIG)


# ----- labels -----


@pytest.mark.parametrize(
    ("steps", "fate"),
    [
        ([], NOBODY),
        ([(HOUR_MS, ANNA, "good")], PERSON),
        ([(HOUR_MS, HELPER, "good")], BOT),
        # an author who takes an edit back has corrected themselves
        ([(HOUR_MS, VISITOR, "good")], NOBODY),
        # exactly at the end of the window, and a second later
        ([(WINDOW_MS, ANNA, "good")], PERSON),
        ([(WINDOW_MS + 1000, ANNA, "good")], NOBODY),
        # another edit in between is reverted as well, and it does not hide this one
        ([(HOUR_MS, BORIS, "worse"), (2 * HOUR_MS, ANNA, "good")], PERSON),
        # a later version does not take the edit back
        ([(HOUR_MS, ANNA, "better")], NOBODY),
        # somebody undoes the revert, in time or too late
        ([(HOUR_MS, ANNA, "good"), (2 * HOUR_MS, BORIS, "bad")], NOBODY),
        ([(HOUR_MS, ANNA, "good"), (WINDOW_MS + 1000, BORIS, "bad")], PERSON),
        # the author insists, and a bot has the last word
        (
            [
                (HOUR_MS, ANNA, "good"),
                (2 * HOUR_MS, VISITOR, "bad"),
                (3 * HOUR_MS, HELPER, "good"),
            ],
            BOT,
        ),
        # work on top of the reverted page changes nothing
        ([(HOUR_MS, ANNA, "good"), (2 * HOUR_MS, BORIS, "better")], PERSON),
    ],
)
def test_an_edit_is_bad_if_a_revert_by_somebody_else_stands_after_48_hours(tmp_path, steps, fate):
    wiki = page_with((0, VISITOR, "bad"), *steps)
    edits, _ = edits_of(wiki, tmp_path)
    own = edits.revision == 2
    assert edits.reverted_by[own].tolist() == [fate]
    assert edits.label[own].tolist() == [int(fate != NOBODY)]
    # every label arrives at the same age, whatever it says
    assert set((edits.label_time - edits.event_time).tolist()) == {WINDOW_MS}


def test_only_edits_by_people_to_existing_articles_count(tmp_path):
    wiki = page_with((0, VISITOR, "one"), (HOUR_MS, HELPER, "two"), (2 * HOUR_MS, BORIS, "three"))
    wiki.edit(NOON, 2, BORIS, "talk", namespace=1)
    wiki.edit(NOON + HOUR_MS, 2, BORIS, "more talk", namespace=1)
    edits, report = edits_of(wiki, tmp_path)
    assert edits.revision.tolist() == [2, 4]
    left = report["left_out"]
    assert (left["outside of the articles"], left["by a bot"]) == (2, 1)
    assert left["first version of a page"] == 1 and report["edits"] == 2


def test_what_was_hidden_or_deleted_has_no_label(tmp_path):
    steps = [(i * HOUR_MS, BORIS, f"version {i}") for i in range(4)]
    wiki = page_with(*steps)
    wiki.hide(NOON + 20 * DAY_MS, 3)
    wiki.hide(NOON + 20 * DAY_MS, 4, "comment")
    edits, report = edits_of(wiki, tmp_path)
    assert edits.revision.tolist() == [2, 5]
    assert report["left_out"]["author, comment, or text hidden later"] == 2
    # the page is deleted before the last label arrives, and after the first ones have arrived; the
    # dump then keeps less about all of its edits, so none of them can be used
    wiki.edit(NOON - DAY_MS, 2, ANNA, "other")
    wiki.edit(NOON, 2, ANNA, "other page")
    wiki.delete(NOON + WINDOW_MS + 2 * HOUR_MS, 1)
    edits, report = edits_of(wiki, tmp_path)
    assert edits.revision.tolist() == [7]
    assert report["left_out"]["page deleted before the label"] == 1
    assert report["left_out"]["page deleted later"] == 1


def test_a_revert_by_a_hidden_name_may_have_been_the_author(tmp_path):
    wiki = page_with((0, BORIS, "bad"), (HOUR_MS, BORIS, "good"), (2 * HOUR_MS, VISITOR, "new"))
    assert edits_of(wiki, tmp_path)[0].label.tolist() == [0, 0, 0]
    wiki.hide(NOON + 20 * DAY_MS, 3)
    edits, report = edits_of(wiki, tmp_path)
    assert edits.revision.tolist() == [4]
    assert report["left_out"]["name of the one who reverted hidden later"] == 1


def test_an_edit_without_48_hours_after_it_has_no_label_yet(tmp_path):
    wiki = page_with((0, BORIS, "one"), (DAY_MS, BORIS, "two"), (3 * DAY_MS, BORIS, "three"))
    edits, report = edits_of(wiki, tmp_path, until_ms=NOON + 3 * DAY_MS)
    assert edits.revision.tolist() == [2, 3]
    edits, _ = edits_of(wiki, tmp_path, end_ms=NOON + DAY_MS)
    assert edits.revision.tolist() == [2]


# ----- inputs -----


def test_the_inputs_describe_the_moment_of_the_edit(tmp_path):
    newcomer = Author("Nora", began=NOON - DAY_MS)
    wiki = Wiki()
    wiki.edit(NOON - 10 * DAY_MS, 1, ANNA, "first", 1000)
    wiki.edit(NOON, 1, newcomer, "second", 1300, comment="added", tags=("mobile edit",))
    wiki.edit(NOON + HOUR_MS, 1, VISITOR, "third", 100, tags=("visualeditor", "mw-blank"))
    wiki.edit(NOON + 2 * HOUR_MS, 1, ANNA, "second", 1300, minor=True)
    wiki.edit(NOON + 3 * HOUR_MS, 1, Author("~2025-1", "temporary", NOON), "fifth", 1300)
    edits, _ = edits_of(wiki, tmp_path)
    row = {name: edits.x[:, i].tolist() for i, name in enumerate(edits.features)}
    # new account, IP address, older account (Anna has fewer than 10 edits, so new), temporary
    assert row["author_kind"] == [2, 0, 2, 1]
    assert row["author_age_days"][:2] == [1.0, -1.0] and row["author_age_days"][2] > 400
    assert row["author_edits"] == [0, -1, 1, 0] and row["author_groups"] == [0, 0, 2, 0]
    assert row["author_pause_s"] == [-1, -1, (10 * DAY_MS + 2 * HOUR_MS) / 1000, -1]
    assert row["page_age_days"][0] == 10.0 and row["page_edits"] == [1, 2, 3, 4]
    assert row["page_pause_s"] == [864000, 3600, 3600, 3600]
    assert row["bytes_after"] == [1300, 100, 1300, 1300]
    assert row["bytes_added"] == [300, 0, 1200, 0] and row["bytes_removed"] == [0, 1200, 0, 0]
    assert row["comment_length"] == [5, 0, 0, 0] and row["minor"] == [0, 0, 1, 0]
    assert row["restores"] == [0, 0, 1, 0]
    assert row["device"] == [1, 0, 0, 0] and row["editor"] == [0, 1, 0, 0]
    assert row["hour"] == [12, 13, 14, 15] and set(row["weekday"]) == {4}


@pytest.mark.parametrize("seed", range(4))
def test_nothing_that_happens_later_changes_an_edit(tmp_path, seed):
    """
    Two wikis share their first 30 days. Afterwards everything differs: edits, reverts, deleted
    pages, hidden names, groups, and tags. What was known on day 30 has to be the same in both.
    """
    cut_day, cut_ms = 30, START + 30 * DAY_MS
    before = random_wiki(0, cut_day, seed)
    found = []
    for after in (1, 2):
        wiki = random_wiki(cut_day, 80, 100 * after + seed, wiki=copy.deepcopy(before))
        # the past is hidden and deleted too, but only later
        rng = np.random.default_rng([seed, after])
        for revision in rng.integers(1, len(before.revisions), 40).tolist():
            wiki.hide(cut_ms + int(rng.integers(1, 40)) * DAY_MS, revision)
        wiki.delete(cut_ms + int(rng.integers(1, 40)) * DAY_MS, int(rng.integers(1, 31)))
        found.append(edits_of(wiki, tmp_path)[0])
    # and the same as a dump of day 30 says, which knows nothing of what follows
    found.append(edits_of(before, tmp_path, known_ms=cut_ms)[0])

    known = [edits.revision[edits.label_time <= cut_ms] for edits in found]
    # only an edit that was hidden or deleted later can be missing: the dump says less about it now
    shared = np.intersect1d(np.intersect1d(known[0], known[1]), known[2])
    assert len(shared) > 0.6 * len(known[2]) > 200
    parts = [edits_of_revisions(edits, shared) for edits in found]
    for name in parts[0]:
        np.testing.assert_array_equal(parts[0][name], parts[1][name], err_msg=name)
        np.testing.assert_array_equal(parts[0][name], parts[2][name], err_msg=name)
    assert 0.1 < parts[0]["label"].mean() < 0.9

    # the inputs of the last two days are the same as well, although their labels came later
    late = [e.revision[(e.event_time < cut_ms) & (e.label_time > cut_ms)] for e in found[:2]]
    late = np.intersect1d(*late)
    assert len(late) > 20
    np.testing.assert_array_equal(*(edits_of_revisions(e, late)["x"] for e in found[:2]))


def edits_of_revisions(edits, revisions):
    """What is known about these edits, in the order of their ids."""
    order = np.argsort(edits.revision)
    own = order[np.searchsorted(edits.revision[order], revisions)]
    names = ("x", "label", "event_time", "label_time", "reverted_by")
    return {name: getattr(edits, name)[own] for name in names}


# ----- loading -----


def test_each_period_has_a_cache_of_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr(wikipedia, "REPO_ROOT", tmp_path)
    folder = tmp_path / CONFIG["raw_dir"]
    folder.mkdir(parents=True)
    write_dump(folder / CONFIG["archive"], random_wiki(0, 12, seed=3).lines(END))
    early = START + 6 * DAY_MS
    edits, report = load_edits(START, early, early, CONFIG)
    assert report["edits"] == len(edits.label) and edits.label_time.max() <= early
    whole, _ = load_edits(START, END, END, CONFIG)
    assert len(whole.label) > len(edits.label)
    (folder / CONFIG["archive"]).write_bytes(b"")  # both periods come from their caches now
    again, _ = load_edits(START, early, early, CONFIG)
    np.testing.assert_array_equal(again.x, edits.x)
    assert again.features == FEATURES
    assert len(list((tmp_path / CONFIG["processed_dir"]).rglob("*.npz"))) == 2
    assert MINUTE_MS * 60 == HOUR_MS
