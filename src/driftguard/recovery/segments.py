"""Segments: named groups of events built from columns that each source chooses."""

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np

# ============= Constants =============

UNKNOWN = "unknown"


# ============= Columns =============


@dataclass(frozen=True)
class SegmentColumn:
    """
    One segment column: either listed values, or ranges split at `edges`.

    Attributes
    ----------
    feature : str
        Feature the column reads.
    index : int
        Position of the feature in the matrix.
    labels : tuple of str
        Name of each group.
    values : tuple of float or None
        Value of each group; anything else falls into the last group, `unknown`.
    edges : tuple of float or None
        Ascending split points; group i holds values in [edges[i - 1], edges[i]).
    """

    feature: str
    index: int
    labels: tuple[str, ...]
    values: tuple[float, ...] | None = None
    edges: tuple[float, ...] | None = None

    def groups(self, x: np.ndarray) -> np.ndarray:
        """Group number of every row, shape (n,)."""
        column = x[:, self.index]
        if self.edges is not None:
            return np.searchsorted(np.asarray(self.edges), column, side="right")
        out = np.full(len(column), len(self.labels) - 1, dtype=np.int64)
        for group, value in enumerate(self.values):
            out[column == value] = group
        return out


def _column(entry: dict[str, Any], specs: dict[str, dict], vocabularies: dict) -> dict[str, Any]:
    """Resolve one `segments` entry of a dataset config to labels plus values or edges."""
    if "edges" in entry:
        edges = tuple(float(edge) for edge in entry["edges"])
        if list(edges) != sorted(set(edges)) or not edges:
            raise ValueError(f"segment edges must be ascending: {entry['feature']}")
        names = [f"{edge:g}" for edge in edges]
        inner = [f"{low}-{high}" for low, high in zip(names, names[1:], strict=False)]
        return {"labels": (f"<{names[0]}", *inner, f">={names[-1]}"), "edges": edges}
    if "values" in entry:
        known = {float(value): str(label) for value, label in entry["values"].items()}
    else:
        # a categorical feature is stored as its position in the configured vocabulary
        vocabulary = vocabularies[specs[entry["feature"]]["vocabulary"]]
        known = {float(i): str(label) for i, label in enumerate(vocabulary)}
    return {"labels": (*known.values(), UNKNOWN), "values": tuple(known)}


# ============= Segmenter =============


class Segmenter:
    """
    Maps feature rows to segments, one per combination of the configured columns.

    Parameters
    ----------
    columns : list of SegmentColumn
        Columns in display order.
    """

    def __init__(self, columns: list[SegmentColumn]):
        if not columns:
            raise ValueError("a source needs at least one segment column")
        self.columns = columns
        self.names = ["/".join(parts) for parts in product(*(c.labels for c in columns))]

    @classmethod
    def from_config(cls, config: dict[str, Any], features: list[str]) -> "Segmenter":
        """
        Build the segmenter from a dataset config's `segments` list.

        Parameters
        ----------
        config : dict
            Dataset config with `segments`, `features`, and optionally `vocabularies`. An entry
            names a `feature` and gives `values` (value to label) or `edges` (split points); a
            categorical feature needs neither.
        features : list of str
            Column order of the matrices passed to `codes`.
        """
        specs = {spec["name"]: spec for spec in config["features"]}
        vocabularies = config.get("vocabularies", {})
        return cls(
            [
                SegmentColumn(
                    entry["feature"],
                    features.index(entry["feature"]),
                    **_column(entry, specs, vocabularies),
                )
                for entry in config["segments"]
            ]
        )

    def codes(self, x: np.ndarray) -> np.ndarray:
        """Segment code of every row (an index into `names`), int16, shape (n,)."""
        code = np.zeros(len(x), dtype=np.int64)
        for column in self.columns:
            code = code * len(column.labels) + column.groups(x)
        return code.astype(np.int16)
