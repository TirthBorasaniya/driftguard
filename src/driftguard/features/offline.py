"""Date-partitioned parquet offline store shared by the consumer sinks and the training window."""

import time
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from driftguard.data.registry import feature_names, stream_features_enabled

# ============= Constants =============

TABLES = ("flow_features", "labels", "flow_behavior")
TIMESTAMP_COLUMN = {
    "flow_features": "event_timestamp",
    "labels": "label_timestamp",
    "flow_behavior": "event_timestamp",
}


# ============= Store =============


def offline_tables(dataset: str) -> dict[str, list[str]]:
    """Offline table to the model inputs it holds, in the order of the model's columns."""
    tables = {"flow_features": feature_names(dataset)}
    if stream_features_enabled(dataset):
        from driftguard.streamfeatures.windows import BEHAVIOR_FEATURES

        tables["flow_behavior"] = list(BEHAVIOR_FEATURES)
    return tables


def file_name() -> str:
    """
    Unique name for a new file; names sort in the order in which the files were written.

    The `t` puts a file behind those of earlier versions, which have random hexadecimal names.
    """
    return f"part-t{time.time_ns():020d}-{uuid.uuid4().hex}.parquet"


class OfflineStore:
    """
    Append-only parquet tables partitioned by UTC date: `<root>/<dataset>/<table>/date=<d>/`.

    Each append writes new files and never rewrites existing ones, so writes are O(batch). An event
    that is delivered twice has two rows, and the rows of a date come back in the order in which
    they were appended. A reader that keeps the first one therefore agrees with the decision log.
    The same directories are registered as Feast `FileSource` batch sources.

    Parameters
    ----------
    root : str or Path
        Offline store root (`data/offline`).
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def table_path(self, dataset: str, table: str) -> Path:
        """Return the directory of one table."""
        if table not in TABLES:
            raise ValueError(f"unknown offline table {table!r}")
        return self.root / dataset / table

    def append(self, dataset: str, table: str, frame: pd.DataFrame) -> list[Path]:
        """
        Append rows, one file per date present in the frame.

        Parameters
        ----------
        dataset : str
            Dataset name.
        table : str
            Table name from TABLES.
        frame : pd.DataFrame
            Rows including the table's timestamp column (tz-aware UTC datetimes).

        Returns
        -------
        written : list of Path
            Files created by this call.
        """
        if frame.empty:
            return []
        ts_col = TIMESTAMP_COLUMN[table]
        dates = frame[ts_col].dt.strftime("%Y-%m-%d")
        written = []
        for date, part in frame.groupby(dates, sort=True):
            directory = self.table_path(dataset, table) / f"date={date}"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / file_name()
            temp = path.with_suffix(".tmp")
            pq.write_table(pa.Table.from_pandas(part, preserve_index=False), temp)
            temp.rename(path)
            written.append(path)
        return written

    def read(
        self,
        dataset: str,
        table: str,
        columns: list[str] | None = None,
        filter_expression: ds.Expression | None = None,
        dates: tuple[str, str] | None = None,
    ) -> pd.DataFrame:
        """
        Read a table (optionally a column subset and a pyarrow filter); empty if absent.

        `dates` limits the read to the partitions from the first to the last date, both included.
        """
        path = self.table_path(dataset, table)
        folders = sorted(path.glob("date=*")) if path.exists() else []
        if dates is not None:
            first, last = (f"date={date}" for date in dates)
            folders = [folder for folder in folders if first <= folder.name <= last]
        files = [file for folder in folders for file in sorted(folder.glob("*.parquet"))]
        if not files:
            return pd.DataFrame(columns=columns or [])
        dataset_obj = ds.dataset([str(f) for f in files], format="parquet")
        return dataset_obj.to_table(columns=columns, filter=filter_expression).to_pandas()

    def inputs(
        self,
        dataset: str,
        tables: Mapping[str, list[str]],
        day_ms: int,
        names: Iterable[str] = (),
        filter_expression: ds.Expression | None = None,
    ) -> pd.DataFrame:
        """
        Inputs of the model for every event of a day, one row per event.

        Parameters
        ----------
        dataset : str
            Dataset name.
        tables : mapping
            Table to the inputs that it holds, see `offline_tables`.
        day_ms : int
            Any moment of the UTC day.
        names : iterable of str
            Inputs to read; all of them by default.
        filter_expression : pyarrow.dataset.Expression or None
            Limits the events by a column that every table has.

        Returns
        -------
        frame : pd.DataFrame
            `event_id` and the inputs in the order of the tables; without rows if nothing is stored.
        """
        date = pd.Timestamp(day_ms, unit="ms", tz="UTC").strftime("%Y-%m-%d")
        wanted, frame = set(names), None
        for table, held in tables.items():
            columns = [name for name in held if not wanted or name in wanted]
            if not columns:
                continue
            chosen = ["event_id", *columns]
            part = self.read(dataset, table, chosen, filter_expression, (date, date))
            part = part.drop_duplicates("event_id")
            frame = part if frame is None else frame.merge(part, on="event_id")
        if frame is None:
            raise ValueError(f"no table holds any of {sorted(wanted)}")
        return frame
