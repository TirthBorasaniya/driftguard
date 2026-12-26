"""Tests for the ONNX export: any batch size without a warning, and no telemetry."""

import os
import re
import subprocess
import sys

import lightgbm as lgb
import numpy as np
import onnx
import pytest
from onnxmltools import convert_lightgbm

from driftguard.training.export import (
    BATCH_AXIS,
    INPUT_NAME,
    onnx_scores,
    onnx_session,
    to_onnx_bytes,
)

pytestmark = pytest.mark.unit

N_FEATURES = 12
BATCH_SIZES = (1, 1000, 4000)


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, N_FEATURES)).astype(np.float32)
    y = (x[:, 0] + rng.normal(size=2000) > 0).astype(int)
    model = lgb.LGBMClassifier(n_estimators=30, verbose=-1, n_jobs=1).fit(x, y)
    return model, to_onnx_bytes(model, N_FEATURES)


def test_the_same_model_always_gives_the_same_file(fitted, monkeypatch):
    """
    So the checksum of a registered model says whether two of them are the same.

    The converter takes the opsets from a set, so another process can list them the other way round.
    """
    model, payload = fitted
    assert to_onnx_bytes(model, N_FEATURES) == payload

    def other_order(*args, **kwargs):
        converted = convert_lightgbm(*args, **kwargs)
        opsets = list(converted.opset_import)[::-1]
        del converted.opset_import[:]
        converted.opset_import.extend(opsets)
        return converted

    monkeypatch.setattr("driftguard.training.export.convert_lightgbm", other_order)
    assert to_onnx_bytes(model, N_FEATURES) == payload


def test_every_input_and_output_has_a_dynamic_batch_dimension(fitted):
    graph = onnx.load_from_string(fitted[1]).graph
    assert [v.name for v in graph.output] == ["label", "probabilities"]
    for value in [*graph.input, *graph.output]:
        first = value.type.tensor_type.shape.dim[0]
        assert first.dim_param == BATCH_AXIS and first.dim_value == 0, value.name
    assert graph.input[0].name == INPUT_NAME


def test_scoring_batches_of_any_size_emits_no_shape_warning(fitted, capfd):
    """Regression: the `label` output was declared with shape 1, so batches of 1000 and 4000 rows
    made ONNX Runtime log `Expected shape from model of {1} does not match actual shape`."""
    model, payload = fitted
    session = onnx_session(payload)
    rng = np.random.default_rng(1)
    capfd.readouterr()
    for n in BATCH_SIZES:
        x = rng.normal(size=(n, N_FEATURES)).astype(np.float32)
        scores = onnx_scores(session, x)
        assert scores.shape == (n,)
        assert np.max(np.abs(scores - model.predict_proba(x)[:, 1])) < 1e-5
    captured = capfd.readouterr()
    output = captured.out + captured.err
    assert "VerifyOutputSizes" not in output and "does not match actual shape" not in output


def test_a_value_on_a_split_takes_the_same_branch_in_both_models():
    """
    Regression: the converter rounded split thresholds to the nearest float32.

    A threshold between two neighbouring float32 values became the upper one half of the time, and
    the events with that value then took the other branch.
    """
    steps = np.float32(1) + np.arange(8, dtype=np.float32) * np.finfo(np.float32).eps
    x = np.column_stack([np.tile(steps, 200), np.zeros(1600, dtype=np.float32)])
    y = np.tile(np.arange(8) % 2, 200)  # every pair of neighbours needs a split between them
    model = lgb.LGBMClassifier(n_estimators=20, min_child_samples=5, verbose=-1, n_jobs=1)
    model.fit(x, y)
    native = model.predict_proba(x)[:, 1]
    assert len(np.unique(native)) > 1
    exported = onnx_scores(onnx_session(to_onnx_bytes(model, 2)), x)
    assert np.max(np.abs(exported - native)) < 1e-6


def test_the_package_turns_the_telemetry_off_before_onnx_runtime_is_imported():
    code = """
import os, sys
import driftguard
print(os.environ["ORT_DISABLE_TELEMETRY"], "onnxruntime" in sys.modules)
"""
    env = {name: value for name, value in os.environ.items() if name != "ORT_DISABLE_TELEMETRY"}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.stdout.split() == ["1", "False"], done.stderr


def test_only_the_package_imports_onnx_runtime(repo_root):
    """A script that did could import it before the package has turned the telemetry off."""
    imports = re.compile(r"^\s*(import|from) onnxruntime", re.M)
    files = [p for name in ("scripts", "flows", "tests") for p in (repo_root / name).rglob("*.py")]
    assert len(files) > 50 and not [path for path in files if imports.search(path.read_text())]
