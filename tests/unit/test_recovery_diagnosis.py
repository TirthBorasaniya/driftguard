"""Tests for segments, quality measures, the segment explanation, and the ranking gate."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from driftguard.data.registry import dataset_config, feature_names
from driftguard.recovery.explain import describe, explain_change
from driftguard.recovery.quality import (
    ErrorTable,
    Rate,
    budget_threshold,
    recall_at_budget,
)
from driftguard.recovery.segments import Segmenter
from driftguard.training.gate import ranking_gate, shadow_gate

pytestmark = pytest.mark.unit


# ----- segments -----


def test_kyoto_segments_come_from_the_dataset_config():
    features = feature_names("kyoto")
    segmenter = Segmenter.from_config(dataset_config("kyoto"), features)
    x = np.zeros((3, len(features)), dtype=np.float32)
    protocol, service = features.index("protocol"), features.index("service")
    services = dataset_config("kyoto")["vocabularies"]["service"]
    x[0, [protocol, service]] = 1, services.index("smtp")
    x[1, [protocol, service]] = 2, services.index("dns")
    x[2, [protocol, service]] = -1, services.index("other")  # a protocol outside the vocabulary
    assert [segmenter.names[c] for c in segmenter.codes(x)] == [
        "tcp/smtp",
        "udp/dns",
        "unknown/other",
    ]


def test_any_source_can_define_segments_by_values_and_ranges():
    config = {
        "features": [{"name": "size"}, {"name": "editor"}],
        "segments": [
            {"feature": "editor", "values": {0: "bot", 1: "registered"}},
            {"feature": "size", "edges": [10, 1000]},
        ],
    }
    segmenter = Segmenter.from_config(config, ["size", "editor"])
    x = np.array([[5, 0], [10, 1], [999, 1], [1000, 7]], dtype=np.float32)
    assert [segmenter.names[c] for c in segmenter.codes(x)] == [
        "bot/<10",
        "registered/10-1000",
        "registered/10-1000",
        "unknown/>=1000",
    ]
    assert len(segmenter.names) == 9
    with pytest.raises(ValueError):
        Segmenter.from_config(
            {**config, "segments": [{"feature": "size", "edges": [5, 1]}]}, ["size"]
        )


def test_cicids_segments_split_the_port_ranges():
    features = feature_names("cicids2017")
    segmenter = Segmenter.from_config(dataset_config("cicids2017"), features)
    x = np.zeros((2, len(features)), dtype=np.float32)
    x[:, features.index("protocol")] = 6, 17
    x[:, features.index("dst_port")] = 443, 50000
    assert [segmenter.names[c] for c in segmenter.codes(x)] == ["tcp/<1024", "udp/>=49152"]


# ----- quality -----


def test_rate_bounds_match_known_wilson_values():
    rate = Rate(5, 100)
    assert (rate.low, rate.high) == pytest.approx((0.0215, 0.1118), abs=1e-4)
    assert (Rate(0, 0).low, Rate(0, 0).high) == (0.0, 1.0)


@pytest.mark.parametrize("budget", [0.0, 0.01, 0.1])
def test_budget_threshold_never_exceeds_the_budget_even_with_ties(budget):
    rng = np.random.default_rng(0)
    for scores in (rng.random(1000), np.round(rng.random(1000), 1), np.ones(50)):
        threshold = budget_threshold(scores, budget)
        assert (scores >= threshold).mean() <= budget
    scores = rng.random(1000)  # without ties it uses the whole budget
    assert (scores >= budget_threshold(scores, budget)).sum() == round(1000 * budget)


def test_recall_at_budget():
    label = np.array([0] * 100 + [1] * 4)
    score = np.concatenate([np.arange(100) / 100, [0.5, 0.985, 0.995, 1.0]])
    assert recall_at_budget(label, score, 0.01) == 0.75  # one normal row may alarm: 0.99


# ----- explanation -----


def _table(rows, errors):
    return ErrorTable(np.array(rows), np.array(errors))


def test_effects_add_up_to_the_change():
    rng = np.random.default_rng(1)
    for _ in range(50):
        rows_0, rows_1 = rng.integers(0, 50, 6), rng.integers(0, 50, 6)
        before = _table(rows_0, rng.binomial(rows_0, 0.2))
        after = _table(rows_1, rng.binomial(rows_1, 0.6))
        out = explain_change(before, after, list("abcdef"), top=6)
        assert out["from_mix"] + out["from_model"] == pytest.approx(out["change"])
        assert sum(s["effect"] for s in out["segments"]) == pytest.approx(out["change"])


def test_a_new_segment_is_named_as_a_change_of_mix():
    names = ["tcp/smtp", "udp/dns"]
    out = explain_change(_table([100, 0], [1, 0]), _table([10, 90], [0, 88]), names)
    assert out["segments"][0]["segment"] == "udp/dns"
    assert out["segments"][0]["effect"] == pytest.approx(0.88)
    assert out["from_mix"] > 0.87 and abs(out["from_model"]) < 0.01
    text = describe(out, "false alarms")
    assert "1.0% to 88.0%" in text and "udp/dns accounts for 88 of 87 points" in text


def test_a_worse_model_on_the_same_mix_is_not_a_change_of_mix():
    out = explain_change(_table([50, 50], [0, 1]), _table([50, 50], [0, 31]), ["a", "b"])
    assert out["from_mix"] == 0.0 and out["from_model"] == pytest.approx(0.30)
    assert explain_change(_table([0, 0], [0, 0]), _table([1, 0], [0, 0]), ["a", "b"]) == {}


# ----- ranking gate -----


def _shadow(n_normal, n_attack, quality, seed=0):
    rng = np.random.default_rng(seed)
    label = np.r_[np.zeros(n_normal, int), np.ones(n_attack, int)]
    return label, rng.normal(size=len(label)) + quality * label


def test_ranking_gate_tells_better_equal_and_worse_apart():
    label, old = _shadow(400, 400, 1.0)
    _, better = _shadow(400, 400, 3.0, seed=1)
    _, same = _shadow(400, 400, 1.0, seed=2)
    gate = ranking_gate(label, old, better, n_resamples=300)
    assert gate.verdict == "better" and gate.roc_auc_low > 0
    assert gate.new_roc_auc == pytest.approx(roc_auc_score(label, better))
    assert gate.new_recall == pytest.approx(recall_at_budget(label, better, 0.01))
    assert ranking_gate(label, old, old, n_resamples=300).reason == "no measured difference"
    assert ranking_gate(label, old, same, n_resamples=300).verdict == "unclear"
    worse = ranking_gate(label, better, old, n_resamples=300)
    assert worse.verdict == "worse" and worse.reason.startswith("worse on")
    wider = ranking_gate(label, old, better, n_resamples=300, confidence=0.99)
    assert wider.roc_auc_low < gate.roc_auc_low and wider.roc_auc_high > gate.roc_auc_high


def test_ranking_gate_sees_what_pr_auc_hides_when_almost_every_event_is_an_attack():
    """With 99% attacks PR-AUC reads 0.99 for a model that ranks no better than chance."""
    label, old = _shadow(200, 19_800, 0.0)
    _, better = _shadow(200, 19_800, 4.0, seed=1)
    index = np.random.default_rng(2).permutation(len(label))
    keep = np.r_[index[label[index] == 0][:200], index[label[index] == 1][:1000]]
    assert shadow_gate(label, old, better, n_resamples=50).decision == "decline"
    gate = ranking_gate(label[keep], old[keep], better[keep], n_resamples=300)
    assert gate.verdict == "better" and gate.new_roc_auc - gate.old_roc_auc > 0.4


def test_ranking_gate_rarely_prefers_an_equal_model():
    preferred = 0
    for seed in range(60):
        label, old = _shadow(200, 200, 1.5, seed=2 * seed)
        _, new = _shadow(200, 200, 1.5, seed=2 * seed + 1)
        preferred += ranking_gate(label, old, new, n_resamples=200).verdict == "better"
    assert preferred <= 8  # about 5 percent by construction


def test_ranking_gate_needs_both_classes():
    with pytest.raises(ValueError):
        ranking_gate(np.ones(5, int), np.arange(5.0), np.arange(5.0))
