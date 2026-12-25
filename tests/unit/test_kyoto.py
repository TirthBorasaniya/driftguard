"""Tests for the Kyoto adapter: leakage exclusions, labels, bins, categories, month windows."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from driftguard.data import kyoto
from driftguard.data.registry import dataset_config, feature_names, stream_features_enabled
from driftguard.monitor.windows import month_id

pytestmark = pytest.mark.unit


def raw_frame(n=6):
    rows = {
        "0": ["c00", "c015", "c0100", "c01", "c02", "c03"][:n],
        "1": ["http", "dns", "brand-new-service", "ssh", "other", "smtp"][:n],
        "2": ["c20"] * n,
        "3": ["c30", "c357", "c31", "c32", "c33", "c34"][:n],
        "4": ["4"] * n,
        "5": ["1.0"] * n,
        "6": ["0.0"] * n,
        "7": ["0.0"] * n,
        "8": ["90"] * n,
        "9": ["100"] * n,
        "10": ["0.0"] * n,
        "11": ["0.0"] * n,
        "12": ["1.0"] * n,
        "13": ["SF", "S0", "REJ", "SF", "SF", "XX"][:n],
        "14": [
            "20061226 22:44:18",
            "20061229 03:40:01",
            "20061203 21:33:14",
            "20061101 00:00:14",
            "not-a-time",
            "20061231 23:57:23",
        ][:n],
        "15": ["21192(1)"] * n,
        "16": ["Win.Worm(1)"] * n,
        "17": ["130(1)"] * n,
        "18": ["1", "-1", "-2", "1", "1", "-1"][:n],
        "19": ["tcp", "udp", "icmp", "tcp", "tcp", "tcp"][:n],
    }
    return pd.DataFrame(rows)


def test_feature_list_excludes_detectors_ips_ports():
    config = dataset_config("kyoto")
    columns = {spec["column"] for spec in config["features"]}
    assert not columns & {"15", "16", "17", "14", "18"}
    names = set(feature_names("kyoto"))
    assert not names & {
        "src_ip",
        "dst_ip",
        "src_port",
        "dst_port",
        "IDS_detection",
        "Malware_detection",
        "Ashula_detection",
        "label",
    }
    with pytest.raises(ValueError):
        kyoto.check_no_leakage(["4", "15"], config)
    assert not stream_features_enabled("kyoto")


def test_transform_labels_bins_categories_and_ids():
    frame, report = kyoto.transform(raw_frame(), "2006_subset.parquet", dataset_config("kyoto"))
    assert report["rows_read"] == 6 and report["dropped_invalid"] == 1 and len(frame) == 5
    assert frame["label"].tolist() == [0, 1, 1, 0, 1]
    assert frame["label_family"].tolist() == ["normal", "known", "unknown", "normal", "known"]
    assert frame["duration_bin"].tolist() == [0, 15, 100, 1, 3]
    assert frame["service"].iloc[2] == -1 and report["unseen_categories"]["service"] == 1
    assert frame["flag"].iloc[-1] == -1
    assert frame["month"].iloc[0] == "2006-12"
    assert (
        frame["event_id"].iloc[0]
        == kyoto.make_event_ids("kyoto", "2006_subset.parquet", np.array([0]))[0]
    )
    assert frame[feature_names("kyoto")].dtypes.unique().tolist() == [np.float32]
    assert not {"15", "16", "17"} & set(frame.columns)


def test_bad_bins_and_labels_rejected():
    with pytest.raises(ValueError):
        kyoto.parse_bins(pd.Series(["c20"]), "0")
    with pytest.raises(ValueError):
        kyoto.map_labels(pd.Series(["0"]), dataset_config("kyoto")["labels"])


def test_month_id_boundaries():
    assert month_id(1_199_145_599_000) == "2007-12"  # 2007-12-31 23:59:59 UTC
    assert month_id(1_199_145_600_000) == "2008-01"


def test_non_contiguous_input_index_does_not_misalign_columns():
    """Regression: yearly parquet files after 2006 have a non-range index."""
    raw = raw_frame()
    shuffled_index = raw.copy()
    shuffled_index.index = [900, 7, 31, 12, 5, 44]
    frame, report = kyoto.transform(shuffled_index, "2009_subset.parquet", dataset_config("kyoto"))
    reference, _ = kyoto.transform(raw, "2009_subset.parquet", dataset_config("kyoto"))
    assert len(frame) == len(reference) == 5 and report["dropped_invalid"] == 1
    assert frame["label"].tolist() == reference["label"].tolist()
    assert frame["duration_bin"].tolist() == reference["duration_bin"].tolist()
    assert frame["event_id"].tolist() == reference["event_id"].tolist()


def test_arrays_hold_the_same_rows_in_the_same_order_as_the_frame(tmp_path):
    base = dataset_config("kyoto")
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    folders = {"raw_dir": str(raw), "member_dir": "", "processed_dir": str(processed)}
    config = replace(base, data={**base.data, **folders})
    raw.mkdir()
    for year in (2006, 2007):
        frame = raw_frame()
        # equal times within a file keep their row order
        frame["14"] = (
            frame["14"]
            .str.replace("2006", str(year))
            .replace(f"{year}1229 03:40:01", f"{year}1226 22:44:18")
        )
        frame.to_parquet(raw / f"{year}_subset.parquet")
    arrays = kyoto.load_arrays([2006, 2007], config)
    frame = kyoto.load_years([2006, 2007], config)
    assert arrays.features == feature_names("kyoto") and len(arrays.label) == len(frame) == 10
    np.testing.assert_array_equal(arrays.x, frame[arrays.features].to_numpy(np.float32))
    np.testing.assert_array_equal(arrays.label, frame["label"])
    np.testing.assert_array_equal(arrays.event_time, frame["event_time"])

    # both years are cached now, so neither a second load nor another range reads this file again
    (raw / "2006_subset.parquet").write_bytes(b"")
    np.testing.assert_array_equal(kyoto.load_arrays([2006, 2007], config).x, arrays.x)
    np.testing.assert_array_equal(kyoto.load_arrays([2006], config).x, arrays.x[:5])
    edited = replace(config, sha256="0" * 64)
    with pytest.raises(Exception, match="(?i)parquet"):
        kyoto.load_arrays([2006, 2007], edited)
