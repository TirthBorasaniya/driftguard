"""Made-up wikis, written down as the MediaWiki History dump would write them at some moment."""

import bz2
from dataclasses import dataclass, field

import numpy as np

from driftguard.common.clock import DAY_MS
from driftguard.data.registry import feature_names
from driftguard.data.wikipedia import BOT, COLUMNS, HOUR_MS, NOBODY, PERSON, EditArrays
from tests.unit.streams import day_ms

START = day_ms("2019-03-01")
MINUTE_MS = 60_000


@dataclass
class Author:
    """Somebody who edits: an account, a temporary account, or an IP address."""

    name: str
    kind: str = "account"
    began: int = START - 400 * DAY_MS
    bot: bool = False
    groups: tuple[str, ...] = ()
    # groups that the author has got after the moment of the dump's `until`
    later_groups: tuple[str, ...] = ()


@dataclass
class Revision:
    """One saved version of a page."""

    id: int
    at: int
    page: int
    author: Author
    content: str
    size: int
    namespace: int = 0
    comment: str = ""
    tags: tuple[str, ...] = ()
    minor: bool = False


@dataclass
class Wiki:
    """
    A wiki to which things happen; `lines` tells its history as it is known at one moment.

    Later knowledge finds its way into older lines, as it does in the dump: reverts, hidden names,
    new groups, and the tag `mw-reverted`. Lines about a page that was deleted lose the comment and
    the age of the page.
    """

    revisions: list[Revision] = field(default_factory=list)
    hidden: list[tuple[int, int, str]] = field(default_factory=list)
    deleted: list[tuple[int, int]] = field(default_factory=list)

    def edit(self, at, page, author, content, size=1000, **more) -> int:
        """Save a version of a page; returns its revision id."""
        self.revisions.append(
            Revision(len(self.revisions) + 1, at, page, author, content, size, **more)
        )
        return len(self.revisions)

    def hide(self, at, revision, parts="user"):
        """Hide parts of a revision from everybody."""
        self.hidden.append((at, revision, parts))

    def delete(self, at, page):
        """Delete a page with all of its versions."""
        self.deleted.append((at, page))

    def lines(self, known_ms: int) -> list[str]:
        """The lines of a dump that is made at this moment."""
        known = sorted((r for r in self.revisions if r.at < known_ms), key=lambda r: (r.at, r.id))
        hidden = {revision: parts for at, revision, parts in self.hidden if at < known_ms}
        gone = {page: at for at, page in self.deleted if at < known_ms}
        pages: dict[int, list[Revision]] = {}
        for revision in known:
            pages.setdefault(revision.page, []).append(revision)
        by_author: dict[str, list[Revision]] = {}
        rows = []
        for revision in known:
            own, theirs = pages[revision.page], by_author.setdefault(revision.author.name, [])
            i = own.index(revision)
            reverting = next(
                (
                    later
                    for j, later in enumerate(own[i + 1 :], i + 1)
                    if later.content in {r.content for r in own[:i]}
                    and later.content != own[j - 1].content
                ),
                None,
            )
            rows.append(
                self._line(
                    revision, own, theirs, reverting, hidden.get(revision.id), gone, known_ms
                )
            )
            theirs.append(revision)
        return rows

    @staticmethod
    def _line(revision, own, theirs, reverting, hidden, gone, known_ms) -> str:
        i, author = own.index(revision), revision.author
        o_hidden = "user" in (hidden or "")
        before = own[i - 1] if i else None
        registered = author.kind != "ip"
        tags = [*revision.tags, *(["mw-reverted"] if reverting else [])]
        later = author.later_groups if known_ms > START + 60 * DAY_MS else ()
        values = {
            "wiki_db": "elwiki",
            "event_entity": "revision",
            "event_type": "create",
            "event_timestamp": revision.at,
            "event_comment": (
                None if "comment" in (hidden or "") or revision.page in gone else revision.comment
            ),
            "event_user_id": None if o_hidden or not registered else abs(hash(author.name)) % 10**9,
            "event_user_text_historical": None if o_hidden else author.name,
            "event_user_text": None if o_hidden or not registered else author.name,
            "event_user_groups_historical": ",".join(author.groups),
            "event_user_groups": ",".join((*author.groups, *later)),
            "event_user_is_bot_by_historical": "group" if author.bot else None,
            "event_user_is_bot_by": "group" if author.bot else None,
            "event_user_is_anonymous": o_hidden or author.kind == "ip",
            "event_user_is_temporary": o_hidden or author.kind == "temporary",
            "event_user_is_permanent": not o_hidden and author.kind == "account",
            "event_user_registration_timestamp": author.began if registered else None,
            "event_user_first_edit_timestamp": [*theirs, revision][0].at if registered else None,
            "event_user_revision_count": len(theirs) + 1,
            "event_user_seconds_since_previous_revision": (
                (revision.at - theirs[-1].at) // 1000 if theirs else None
            ),
            "page_id": revision.page,
            "page_title": f"Page {revision.page}",
            "page_namespace_historical": revision.namespace,
            "page_namespace": revision.namespace,
            "page_is_deleted": revision.page in gone,
            "page_creation_timestamp": None if revision.page in gone else own[0].at,
            "page_first_edit_timestamp": None if revision.page in gone else own[0].at,
            "page_revision_count": i + 1,
            "page_seconds_since_previous_revision": (
                (revision.at - before.at) // 1000 if before else None
            ),
            "revision_id": revision.id,
            "revision_parent_id": before.id if before else 0,
            "revision_minor_edit": revision.minor,
            "revision_deleted_parts": hidden,
            "revision_text_bytes": revision.size,
            "revision_text_bytes_diff": revision.size - (before.size if before else 0),
            "revision_text_sha1": revision.content,
            "revision_is_deleted_by_page_deletion": revision.page in gone,
            "revision_deleted_by_page_deletion_timestamp": gone.get(revision.page),
            "revision_is_identity_reverted": reverting is not None,
            "revision_first_identity_reverting_revision_id": reverting.id if reverting else None,
            "revision_seconds_to_identity_revert": (
                (reverting.at - revision.at) // 1000 if reverting else None
            ),
            "revision_is_identity_revert": bool(
                before
                and before.content != revision.content
                and revision.content in {r.content for r in own[:i]}
            ),
            "revision_tags": ",".join(tags),
        }
        return "\t".join(_written(name, values.get(name)) for name in COLUMNS)


def _written(name, value) -> str:
    """A value as the dump writes it."""
    if value is None:
        return ""
    if name.endswith("_timestamp"):
        return (
            str(np.datetime64(int(value), "s" if value < 10**11 else "ms"))
            .replace("T", " ")
            .split(".")[0]
            + ".0"
        )
    return str(value).lower() if isinstance(value, bool) else str(value)


def write_dump(path, lines):
    """Write lines as Wikimedia does."""
    path.write_bytes(bz2.compress(("\n".join(lines) + "\n").encode()))
    return path


ACCOUNTS = [
    Author("Anna", groups=("sysop", "patroller")),
    Author("Boris", began=START - 90 * DAY_MS, later_groups=("editor",)),
    Author("Chloe", began=START + 2 * DAY_MS, later_groups=("editor", "patroller")),
    Author("Dimitris", began=START + 20 * DAY_MS),
]
HELPER = Author("HelperBot", bot=True)


def random_wiki(first_day, last_day, seed, per_day=40, wiki=None):
    """
    Add days of random edits to a wiki, with reverts, undone reverts, deletions, and hidden names.

    Days are counted from `START`. What happens on a day depends on the seed and on the wiki so far.
    """
    rng, wiki = np.random.default_rng([seed, first_day]), wiki or Wiki()
    for page in range(1, 31):
        if first_day == 0:
            wiki.edit(START - DAY_MS + page * MINUTE_MS, page, ACCOUNTS[0], f"{page}:0", 5000)
    pages: dict[int, list[Revision]] = {}
    for revision in wiki.revisions:
        pages.setdefault(revision.page, []).append(revision)
    for number in range(first_day, last_day):
        times = np.sort(rng.integers(0, DAY_MS, per_day)) // 1000 * 1000 + START + number * DAY_MS
        for at in times.tolist():
            page = int(rng.integers(1, 31))
            own = pages[page]
            o_undo = len(own) > 2 and rng.random() < 0.3
            who = rng.random()
            if who < 0.35:
                author = Author(f"10.0.0.{rng.integers(1, 9)}", "ip")
            elif who < 0.45:
                began = START + int(rng.integers(0, number + 1)) * DAY_MS
                author = Author(f"~{began}", "temporary", began)
            elif who < 0.55:
                author = HELPER
            else:
                author = ACCOUNTS[int(rng.integers(0, len(ACCOUNTS)))]
            earlier = own[-int(rng.integers(2, min(len(own), 5) + 1))] if o_undo else None
            content = earlier.content if earlier else f"{page}:{at}"
            size = earlier.size if earlier else max(own[-1].size + int(rng.normal(0, 400)), 10)
            wiki.edit(
                at,
                page,
                author,
                content,
                size,
                comment="x" * int(rng.integers(0, 60)),
                tags=(("mobile edit", "mobile web edit") if rng.random() < 0.3 else ())
                + (("visualeditor",) if rng.random() < 0.2 else ()),
                minor=bool(rng.random() < 0.2),
            )
            own.append(wiki.revisions[-1])
            if rng.random() < 0.02:
                wiki.hide(at + int(rng.integers(1, 20)) * DAY_MS, len(wiki.revisions))
        if rng.random() < 0.05:
            wiki.delete(START + number * DAY_MS + 5 * HOUR_MS, int(rng.integers(1, 31)))
    return wiki


def edit_arrays(first, last, per_day=240, break_date=None, seed=0):
    """
    A small stream of edits whose labels arrive after 48 hours.

    From `break_date` on, temporary accounts take the place of IP addresses, and most of them do as
    well as anybody else, although they look new.
    """
    rng = np.random.default_rng(seed)
    days = np.arange(day_ms(first), day_ms(last), DAY_MS)
    n = len(days) * per_day
    time = np.sort(np.repeat(days, per_day) + rng.integers(0, DAY_MS, n))
    label = (rng.random(n) < 0.35).astype(np.int8)
    names = feature_names("wikipedia")
    x = np.zeros((n, len(names)), dtype=np.float32)
    kind = np.where(label == 1, rng.choice([0, 2], n), rng.choice([0, 2, 3, 3], n))
    removed = np.exp(rng.normal(3, 1, n) + 3 * label)
    if break_date is not None:
        after = (time >= day_ms(break_date)) & (kind == 0)
        kind[after] = 1
        removed[after & (label == 0)] *= 20
    x[:, names.index("author_kind")] = kind
    x[:, names.index("bytes_removed")] = removed
    x[:, names.index("author_edits")] = np.where(kind == 3, 500, rng.integers(0, 9, n))
    x[:, names.index("device")] = rng.random(n) < 0.3
    x[:, names.index("comment_length")] = rng.integers(0, 80, n)
    by = np.where(label == 1, np.where(rng.random(n) < 0.3, BOT, PERSON), NOBODY)
    revision = np.arange(n) + 1000
    window = 48 * HOUR_MS
    return EditArrays(names, x, label, time, time + window, by.astype(np.int8), revision)
