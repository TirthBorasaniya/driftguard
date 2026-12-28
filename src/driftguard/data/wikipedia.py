"""Wikipedia edits from the MediaWiki History dump, labelled by what became of them in 48 hours."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

from driftguard.common.clock import DAY_MS
from driftguard.common.config import LoadedConfig, file_sha256
from driftguard.common.logging import get_logger
from driftguard.common.settings import REPO_ROOT
from driftguard.data.kyoto import EventArrays
from driftguard.data.registry import dataset_config

# ============= Constants =============

DATASET = "wikipedia"
logger = get_logger("data.wikipedia")
HOUR_MS = 3_600_000
# who has reverted an edit, as the page stands when the label arrives
NOBODY, PERSON, BOT, AUTHOR, HIDDEN = range(5)
ARTICLES = 0
UNKNOWN = -1.0

# columns of a line, in the order of the documentation of the dump
_USER = (
    "blocks_historical blocks groups_historical groups is_bot_by_historical is_bot_by "
    "is_created_by_self is_created_by_system is_created_by_peer is_anonymous is_temporary "
    "is_permanent"
).split()
COLUMNS = (
    "wiki_db",
    "event_log_id",
    "event_entity",
    "event_type",
    "event_timestamp",
    "event_comment",
    "event_user_id",
    "event_user_central_id",
    "event_user_text_historical",
    "event_user_text",
    *(f"event_user_{name}" for name in _USER),
    "event_user_is_cross_wiki",
    "event_user_registration_timestamp",
    "event_user_creation_timestamp",
    "event_user_first_edit_timestamp",
    "event_user_revision_count",
    "event_user_seconds_since_previous_revision",
    "page_id",
    "page_title_historical",
    "page_title",
    "page_namespace_historical",
    "page_namespace_is_content_historical",
    "page_namespace",
    "page_namespace_is_content",
    "page_is_redirect",
    "page_is_deleted",
    "page_creation_timestamp",
    "page_first_edit_timestamp",
    "page_revision_count",
    "page_seconds_since_previous_revision",
    "user_id",
    "user_central_id",
    "user_text_historical",
    "user_text",
    *(f"user_{name}" for name in _USER),
    "user_registration_timestamp",
    "user_creation_timestamp",
    "user_first_edit_timestamp",
    "revision_id",
    "revision_parent_id",
    "revision_minor_edit",
    "revision_deleted_parts",
    "revision_deleted_parts_are_suppressed",
    "revision_text_bytes",
    "revision_text_bytes_diff",
    "revision_text_sha1",
    "revision_content_model",
    "revision_content_format",
    "revision_is_deleted_by_page_deletion",
    "revision_deleted_by_page_deletion_timestamp",
    "revision_is_identity_reverted",
    "revision_first_identity_reverting_revision_id",
    "revision_seconds_to_identity_revert",
    "revision_is_identity_revert",
    "revision_is_from_before_page_creation",
    "revision_tags",
)
# What the inputs are made of. Each of these is a fact of the moment of the edit. The tags are the
# exception, so only those are read that the software sets when it saves an edit.
INPUT_COLUMNS = (
    "event_timestamp",
    "event_comment",
    "event_user_groups_historical",
    "event_user_is_anonymous",
    "event_user_is_temporary",
    "event_user_registration_timestamp",
    "event_user_creation_timestamp",
    "event_user_first_edit_timestamp",
    "event_user_revision_count",
    "event_user_seconds_since_previous_revision",
    "page_creation_timestamp",
    "page_first_edit_timestamp",
    "page_revision_count",
    "page_seconds_since_previous_revision",
    "revision_minor_edit",
    "revision_text_bytes",
    "revision_text_bytes_diff",
    "revision_is_identity_revert",
    "revision_tags",
)
# which lines are edits that count, and what became of them
LABEL_COLUMNS = (
    "event_entity",
    "event_type",
    "event_user_id",
    "event_user_text_historical",
    "event_user_is_bot_by_historical",
    "page_id",
    "page_namespace_historical",
    "revision_id",
    "revision_parent_id",
    "revision_deleted_parts",
    "revision_text_sha1",
    "revision_is_deleted_by_page_deletion",
    "revision_deleted_by_page_deletion_timestamp",
    "revision_first_identity_reverting_revision_id",
)
NUMBERS = {
    "event_user_id",
    "event_user_revision_count",
    "event_user_seconds_since_previous_revision",
    "page_id",
    "page_namespace_historical",
    "page_revision_count",
    "page_seconds_since_previous_revision",
    "revision_id",
    "revision_parent_id",
    "revision_text_bytes",
    "revision_text_bytes_diff",
    "revision_first_identity_reverting_revision_id",
}
BLOCK_BYTES = 1 << 24


# ============= Columns =============


def _times(values: pd.Series) -> np.ndarray:
    """Epoch ms of the times in a column, NaN where one is missing, shape (n,)."""
    parsed = pd.to_datetime(values, format="ISO8601", utc=True)
    return np.where(parsed.isna(), np.nan, parsed.astype("int64") / 1e6)


def _earliest(rows: pd.DataFrame, names: Iterable[str]) -> np.ndarray:
    """The earliest of several times in epoch ms, NaN where all of them are missing."""
    return np.fmin.reduce([_times(rows[name]) for name in names])


def _flags(values: pd.Series) -> np.ndarray:
    """True where a column says `true`; a missing value counts as false."""
    unknown = set(values.dropna().unique()) - {"true", "false"}
    if unknown:
        raise ValueError(f"unexpected boolean: {sorted(unknown)[:3]}")
    return (values == "true").to_numpy()


def _numbers(values: pd.Series) -> np.ndarray:
    """Numbers of a column, with `UNKNOWN` where one is missing."""
    return values.fillna(UNKNOWN).to_numpy(np.float64)


def _ids(values: pd.Series) -> np.ndarray:
    """Whole numbers of a column, 0 where one is missing."""
    return values.fillna(0).to_numpy(np.int64)


def _codes(values: pd.Series) -> np.ndarray:
    """A number for every text, the same one for equal texts, and 0 where it is missing."""
    codes = pd.util.hash_array(values.fillna("").to_numpy(object)).view(np.int64)
    return np.where(values.isna(), 0, codes)


def _per_list(values: pd.Series, of: Any) -> np.ndarray:
    """`of(items)` for every list of a column; a missing list is empty."""
    filled = values.fillna("")
    known = {text: of(set(filter(None, text.split(",")))) for text in filled.unique()}
    return filled.map(known).to_numpy()


# ============= Reading =============


def _text(at_ms: int) -> str:
    """A moment as the dump writes it, without fractions of a second."""
    return datetime.fromtimestamp(at_ms / 1000, UTC).strftime("%Y-%m-%d %H:%M:%S")


def _batches(path: Path) -> Iterator[pa.RecordBatch]:
    """The needed columns of the dump, a block of lines at a time."""
    names = [*LABEL_COLUMNS, *INPUT_COLUMNS]
    compression = "bz2" if path.suffix == ".bz2" else None
    with pa.input_stream(str(path), compression=compression) as stream:
        yield from pacsv.open_csv(
            stream,
            read_options=pacsv.ReadOptions(column_names=list(COLUMNS), block_size=BLOCK_BYTES),
            # tabs and line breaks are escaped in the dump, and quotes mean nothing
            parse_options=pacsv.ParseOptions(delimiter="\t", quote_char=False),
            convert_options=pacsv.ConvertOptions(
                include_columns=names,
                column_types={n: pa.int64() if n in NUMBERS else pa.string() for n in names},
                null_values=[""],
                strings_can_be_null=True,
            ),
        )


def _facts(rows: pd.DataFrame, config: LoadedConfig) -> pd.DataFrame:
    """
    What an evaluation needs of these lines, as numbers.

    Names, IP addresses, and comments end here: an author becomes a number that only tells whether
    two edits have the same one.
    """
    ids, names = rows["event_user_id"], rows["event_user_text_historical"]
    # an account has an id, an IP address has a name only
    author = (
        ids.astype("Int64").astype("string").where(ids.notna(), "name:" + names.astype("string"))
    )
    tags = {name: frozenset(wanted) for name, wanted in config["tags"].items()}
    parts = rows["revision_deleted_parts"]
    return pd.DataFrame(
        {
            "at": _times(rows["event_timestamp"]).astype(np.int64),
            "page": _ids(rows["page_id"]),
            "revision": _ids(rows["revision_id"]),
            "namespace": _numbers(rows["page_namespace_historical"]),
            "parent": _ids(rows["revision_parent_id"]),
            "author": _codes(author),
            "o_bot": rows["event_user_is_bot_by_historical"].notna().to_numpy(),
            # equal numbers for equal contents of a page, 0 where the content was hidden later
            "version": _codes(rows["revision_text_sha1"]),
            "o_author_hidden": _per_list(parts, lambda own: "user" in own),
            "o_hidden": parts.notna().to_numpy(),
            "o_deleted": _flags(rows["revision_is_deleted_by_page_deletion"]),
            "deleted_at": _times(rows["revision_deleted_by_page_deletion_timestamp"]),
            "reverted_by": _ids(rows["revision_first_identity_reverting_revision_id"]),
            "o_ip": _flags(rows["event_user_is_anonymous"]),
            "o_temporary": _flags(rows["event_user_is_temporary"]),
            # an account can appear in the lists of this wiki only after its first edit, but the
            # earliest of the three times is never later than the edit
            "author_began": _earliest(
                rows,
                (f"event_user_{n}_timestamp" for n in ("registration", "creation", "first_edit")),
            ),
            "author_count": _numbers(rows["event_user_revision_count"]),
            "author_pause": _numbers(rows["event_user_seconds_since_previous_revision"]),
            "groups": _per_list(rows["event_user_groups_historical"], len),
            "page_began": _earliest(
                rows, (f"page_{n}_timestamp" for n in ("creation", "first_edit"))
            ),
            "page_count": _numbers(rows["page_revision_count"]),
            "page_pause": _numbers(rows["page_seconds_since_previous_revision"]),
            "bytes": _numbers(rows["revision_text_bytes"]),
            "change": rows["revision_text_bytes_diff"].fillna(0).to_numpy(np.float64),
            "o_minor": _flags(rows["revision_minor_edit"]),
            "comment_length": rows["event_comment"].fillna("").str.len().to_numpy(np.float64),
            "o_restores": _flags(rows["revision_is_identity_revert"]),
            "o_mobile": _per_list(rows["revision_tags"], lambda own: bool(own & tags["mobile"])),
            "o_visual": _per_list(rows["revision_tags"], lambda own: bool(own & tags["visual"])),
        }
    )


def read_history(path: Path, first_ms: int, until_ms: int, config: LoadedConfig) -> pd.DataFrame:
    """
    The saved revisions of a period, page by page and in time order, see `_facts`.

    One file holds all years. Lines outside of the period are dropped as soon as their time is
    known, and nothing is counted about them.

    Parameters
    ----------
    path : Path
        Dump of one wiki.
    first_ms, until_ms : int
        First moment of the period, and the first one after it.
    config : LoadedConfig
        `configs/data/wikipedia.yaml`.

    Raises
    ------
    ValueError
        If a time is not written as `YYYY-MM-DD hh:mm:ss`, or if nothing lies in the period.
    """
    first, until = _text(first_ms), _text(until_ms)
    parts, o_checked = [], False
    for batch in _batches(path):
        time = batch.column("event_timestamp")
        if not o_checked:
            known = pc.drop_null(time)
            form = r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(\.\d+)?$"
            if not pc.all(pc.match_substring_regex(known, form)).as_py():
                raise ValueError(f"{path.name}: unexpected form of a time")
            o_checked = len(known) > 0
        inside = pc.and_(pc.greater_equal(time, first), pc.less(time, until))
        saved = pc.and_(
            pc.equal(batch.column("event_entity"), "revision"),
            pc.equal(batch.column("event_type"), "create"),
        )
        found = batch.filter(pc.and_(inside, saved))
        if found.num_rows:
            parts.append(_facts(found.to_pandas(), config))
    if not parts:
        raise ValueError(f"{path.name}: no edit between {first} and {until}")
    rows = pd.concat(parts, ignore_index=True)
    return rows.sort_values(["page", "at", "revision"], kind="stable", ignore_index=True)


# ============= Labels =============


class Pages:
    """
    Follows a page from one revision to the next, to see which reverts stand.

    Parameters
    ----------
    rows : pd.DataFrame
        Result of `read_history`.
    window_ms : int
        How long after an edit its label is given.
    """

    def __init__(self, rows: pd.DataFrame, window_ms: int):
        names = ("page", "at", "revision", "version", "author", "o_bot", "reverted_by")
        self.page, self.at, self.revision, self.version, self.author, self.o_bot, self.first = (
            rows[name].to_numpy() for name in names
        )
        self.author = np.where(rows["o_author_hidden"], 0, self.author)
        self.window_ms = window_ms

    def fate(self, i: int) -> int:
        """
        Who has reverted revision `i`, as the page stands at the end of the window.

        A revert can be undone, and the edit be reverted once more. What counts is the last revert
        that nobody has undone in time.

        Returns
        -------
        fate : int
            `NOBODY`, `PERSON`, `BOT`, `AUTHOR` if the author took the edit back, or `HIDDEN` if
            the name of whoever reverted it was hidden later, so that it may have been the author.
        """
        end_ms, fate = self.at[i] + self.window_ms, NOBODY
        with_it, without_it = {self.version[i]}, set()
        for j in range(i + 1, len(self.page)):
            if self.page[j] != self.page[i] or self.at[j] > end_ms:
                break
            version = self.version[j]
            if fate == NOBODY:
                if self.revision[j] != self.first[i] and version not in without_it:
                    with_it.add(version)
                    continue
                if self.author[j] == 0:
                    fate = HIDDEN
                elif self.author[j] == self.author[i]:
                    fate = AUTHOR
                else:
                    fate = BOT if self.o_bot[j] else PERSON
            elif version in with_it and version != 0:
                fate = NOBODY
                continue
            if version != 0:
                without_it.add(version)
        return fate


# ============= Events =============


@dataclass(frozen=True)
class EditArrays(EventArrays):
    """
    Edits in time order as parallel arrays.

    Attributes
    ----------
    label_time : np.ndarray
        Moment at which each label arrives.
    reverted_by : np.ndarray
        `NOBODY`, `PERSON`, or `BOT` at that moment.
    revision : np.ndarray
        Revision ids, for looking up what other models say about the same edits.
    """

    label_time: np.ndarray
    reverted_by: np.ndarray
    revision: np.ndarray


def _inputs(rows: pd.DataFrame, new_account: dict[str, float]) -> pd.DataFrame:
    """The inputs of the model for these edits, by name."""

    def days_since(began: str) -> np.ndarray:
        since = (rows["at"] - rows[began]) / DAY_MS
        return np.where(since.isna(), UNKNOWN, np.maximum(since, 0))

    def before(count: str) -> np.ndarray:
        """The dump counts an edit itself."""
        return np.where(rows[count] > 0, rows[count] - 1, UNKNOWN)

    age, edits = days_since("author_began"), before("author_count")
    o_new = (edits < float(new_account["edits"])) | (age < float(new_account["days"]))
    at = pd.to_datetime(rows["at"], unit="ms", utc=True)
    inputs = {
        # in the order of the vocabulary: IP address, temporary, new, older account
        "author_kind": np.select([rows["o_ip"], rows["o_temporary"], o_new], [0, 1, 2], 3),
        # an IP address does not say who somebody is, nor how long they have been there
        "author_age_days": np.where(rows["o_ip"], UNKNOWN, age),
        "author_edits": np.where(rows["o_ip"], UNKNOWN, edits),
        "author_pause_s": np.where(rows["o_ip"], UNKNOWN, rows["author_pause"]),
        "author_groups": rows["groups"],
        "page_age_days": days_since("page_began"),
        "page_edits": before("page_count"),
        "page_pause_s": rows["page_pause"],
        "bytes_after": rows["bytes"],
        "bytes_added": np.maximum(rows["change"], 0),
        "bytes_removed": np.maximum(-rows["change"], 0),
        "minor": rows["o_minor"],
        "comment_length": rows["comment_length"],
        "restores": rows["o_restores"],
        "device": rows["o_mobile"],
        "editor": rows["o_visual"],
        "hour": at.dt.hour,
        "weekday": at.dt.weekday,
    }
    return pd.DataFrame(inputs, index=rows.index).astype("float32")


def to_edits(
    rows: pd.DataFrame, end_ms: int, until_ms: int, config: LoadedConfig
) -> tuple[EditArrays, dict[str, Any]]:
    """
    Turn revisions into labelled edits.

    Parameters
    ----------
    rows : pd.DataFrame
        Result of `read_history`.
    end_ms : int
        First moment whose edits do not count any more.
    until_ms : int
        Moment up to which the rows are complete. An edit whose label would arrive later has none.
    config : LoadedConfig
        `configs/data/wikipedia.yaml`.

    Returns
    -------
    edits : EditArrays
        Edits by people to existing articles whose label is known.
    report : dict
        How many revisions were left out for each reason, in the order in which it is asked, and how
        many edits have which label.
    """
    window_ms = int(config["labels"]["after_hours"]) * HOUR_MS
    label_time = rows["at"] + window_ms
    reasons = {
        "outside of the articles": rows["namespace"] != ARTICLES,
        "page not known": rows["page"] == 0,
        "by a bot": rows["o_bot"],
        "first version of a page": rows["parent"] == 0,
        # what was hidden later cannot be read as it was, and that it is hidden says too much
        "author, comment, or text hidden later": rows["o_hidden"],
        "size not known": rows["bytes"] < 0,
        "after the period, or no label yet": (rows["at"] >= end_ms) | (label_time > until_ms),
        "page deleted before the label": rows["o_deleted"] & ~(rows["deleted_at"] > label_time),
        # the dump keeps less about these: no comment, and for some of them no age of the page. An
        # input that is missing for this reason would tell the model that the page has no future
        "page deleted later": rows["o_deleted"],
    }
    left, report = np.ones(len(rows), dtype=bool), {"revisions": len(rows), "left_out": {}}
    for reason, applies in reasons.items():
        report["left_out"][reason] = int((left & applies).sum())
        left &= ~applies.to_numpy(bool)
    own, pages = np.flatnonzero(left), Pages(rows, window_ms)
    fate = np.zeros(len(own), dtype=np.int8)
    for n in np.flatnonzero(pages.first[own]):
        fate[n] = pages.fate(int(own[n]))
    report["left_out"]["name of the one who reverted hidden later"] = int((fate == HIDDEN).sum())
    own, fate = own[fate != HIDDEN], fate[fate != HIDDEN]
    report["taken_back_by_the_author"] = int((fate == AUTHOR).sum())
    fate[fate == AUTHOR] = NOBODY
    names, chosen = [spec["name"] for spec in config["features"]], rows.iloc[own]
    order = np.lexsort((chosen["revision"], chosen["at"]))
    edits = EditArrays(
        features=names,
        x=_inputs(chosen, config["new_account"])[names].to_numpy(np.float32)[order],
        label=(fate != NOBODY).astype(np.int8)[order],
        event_time=chosen["at"].to_numpy()[order],
        label_time=label_time.to_numpy()[own][order],
        reverted_by=fate[order],
        revision=chosen["revision"].to_numpy()[order],
    )
    report |= {
        "edits": len(own),
        "reverted_by_people": int((fate == PERSON).sum()),
        "reverted_by_bots": int((fate == BOT).sum()),
    }
    return edits, report


# ============= Loading =============


def load_edits(
    first_ms: int,
    end_ms: int,
    until_ms: int,
    config: LoadedConfig | None = None,
    o_run_from_scratch: bool = False,
) -> tuple[EditArrays, dict[str, Any]]:
    """
    Edits from `first_ms` until before `end_ms`, from a cache if there is one.

    No line from `until_ms` on is kept, so an evaluation that must not see later years passes the
    first moment of these. The cache folder carries the digests of the config and of this module, so
    a changed rule never meets old arrays.
    """
    config = config or dataset_config(DATASET)
    digest = f"{config.sha256[:12]}_{file_sha256(__file__)[:12]}"
    folder = REPO_ROOT / config["processed_dir"] / f"arrays_{digest}"
    stem = "_".join(_text(at)[:13].replace(" ", "T") for at in (first_ms, end_ms, until_ms))
    path, report_path = folder / f"{stem}.npz", folder / f"{stem}.json"
    names = [spec["name"] for spec in config["features"]]
    arrays = [item.name for item in fields(EditArrays) if item.name != "features"]
    if o_run_from_scratch or not (path.exists() and report_path.exists()):
        source = REPO_ROOT / config["raw_dir"] / config["archive"]
        rows = read_history(source, first_ms, until_ms, config)
        edits, report = to_edits(rows, end_ms, until_ms, config)
        folder.mkdir(parents=True, exist_ok=True)
        partial = folder / f"{stem}.partial.npz"
        np.savez_compressed(partial, **{name: getattr(edits, name) for name in arrays})
        partial.replace(path)
        report_path.write_text(json.dumps(report, indent=2))
        logger.info("wikipedia_loaded", **{k: v for k, v in report.items() if k != "left_out"})
    with np.load(path) as saved:
        edits = EditArrays(features=names, **{name: saved[name] for name in arrays})
    return edits, json.loads(report_path.read_text())
