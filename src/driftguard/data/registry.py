"""Dataset registry: config paths, feature lists, and adapter dispatch."""

from functools import lru_cache
from pathlib import Path
from typing import Any

from driftguard.common.config import LoadedConfig, load_config
from driftguard.common.settings import REPO_ROOT

# ============= Constants =============

# sources that the live stack can serve, and sources that are only replayed from a file
DATASETS = ("cicids2017", "kyoto")
REPLAYED = ("wikipedia",)
CONFIG_DIR = REPO_ROOT / "configs" / "data"


# ============= Registry =============


def dataset_config_path(dataset: str) -> Path:
    """Return the adapter config path for a dataset."""
    if dataset not in (*DATASETS, *REPLAYED):
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {(*DATASETS, *REPLAYED)}")
    return CONFIG_DIR / f"{dataset}.yaml"


@lru_cache(maxsize=8)
def dataset_config(dataset: str) -> LoadedConfig:
    """Load and cache a dataset adapter config."""
    return load_config(dataset_config_path(dataset))


def feature_specs(dataset: str, source: str | None = None) -> list[dict]:
    """
    Return the feature specs available for a dataset and source.

    Parameters
    ----------
    dataset : str
        Dataset name.
    source : str or None
        CICIDS2017 source (`improved` or `original`); defaults to the configured source.
        Features absent from the selected source are dropped.

    Returns
    -------
    specs : list of dict
        Each dict has `name`, the source column, `min`, and `max`.
    """
    config = dataset_config(dataset)
    specs = config["features"]
    if dataset != "cicids2017":
        return list(specs)
    source = source or config["source"]
    return [spec for spec in specs if spec.get(source)]


def feature_names(dataset: str, source: str | None = None) -> list[str]:
    """Return the ordered model feature names for a dataset."""
    return [spec["name"] for spec in feature_specs(dataset, source)]


def stream_features_enabled(dataset: str) -> bool:
    """Return True if stream-computed behavioral features are enabled for the dataset."""
    return bool(dataset_config(dataset).get("stream_features", {}).get("enabled", False))


def group_rule(dataset: str) -> dict[str, Any] | None:
    """
    The `groups` block of a source that has switched groups on, None for every other source.

    Groups are off by default. A wrong answer counts for every event of its group, so a source has
    to show first that shared answers hold for its events (DECISIONS D-060).
    """
    groups = dataset_config(dataset)["reviews"].get("groups", {})
    return groups if groups.get("enabled", False) else None


def named_values(dataset: str) -> dict[str, dict[str, float]]:
    """
    Values of an input that stand for something, by input and by name.

    These are the categories of a vocabulary, and the values that a segment column names, such as 6
    for TCP.
    """
    config = dataset_config(dataset)
    vocabularies = config.get("vocabularies", {})
    named = {
        spec["name"]: {
            str(name): float(i) for i, name in enumerate(vocabularies[spec["vocabulary"]])
        }
        for spec in config["features"]
        if spec.get("vocabulary")
    }
    for column in config["segments"]:
        if "values" in column:
            values = {str(name): float(value) for value, name in column["values"].items()}
            named[column["feature"]] = values
    return named
