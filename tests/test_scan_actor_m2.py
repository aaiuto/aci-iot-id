"""Tests for the scan-actor M2 subtype head helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ablation.scan_actor_m2 import SUBTYPES, _align, _metrics, _pool
from data_prep.scan_actor import rule_verdict  # keep import path covered


def test_align_maps_integer_and_string_class_orders():
    p = np.array([[0.1, 0.7, 0.2],
                  [0.6, 0.1, 0.3]])
    out = _align(p, [2, 0, 1])
    np.testing.assert_allclose(out[:, 2], p[:, 0])
    np.testing.assert_allclose(out[:, 0], p[:, 1])
    np.testing.assert_allclose(out[:, 1], p[:, 2])

    out2 = _align(p, ["Ping Sweep", "Port Scan", "OS Scan"])
    assert out2.shape == (2, len(SUBTYPES))
    assert out2[0, SUBTYPES.index("Port Scan")] == 0.7


def test_pool_averages_actor_probabilities_per_pcap():
    bag = pd.DataFrame({
        "pcap": ["a", "a", "b"],
        "subtype": ["Port Scan", "Port Scan", "Ping Sweep"],
    })
    probs = np.array([[0.9, 0.1, 0, 0, 0],
                      [0.7, 0.3, 0, 0, 0],
                      [0.2, 0.8, 0, 0, 0]])
    truth, pooled = _pool(bag, probs)
    assert list(truth) == [SUBTYPES.index("Port Scan"), SUBTYPES.index("Ping Sweep")]
    np.testing.assert_allclose(pooled[0, 0], 0.8)
    np.testing.assert_allclose(pooled[1, 1], 0.8)


def test_metrics_reports_support_and_confusion():
    truth = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])
    m = _metrics(truth, pred)
    assert m["accuracy"] == 0.75
    assert m["per_class"]["Port Scan"]["support"] == 2
    assert m["per_class"]["Port Scan"]["recall"] == 0.5
    assert [row[:2] for row in m["confusion"][:2]] == [[1, 1], [0, 2]]


def test_rule_verdict_on_empty_actor_frame():
    from data_prep.scan_actor import ACTOR_OUTPUT_COLS
    empty = pd.DataFrame(columns=ACTOR_OUTPUT_COLS)
    out = rule_verdict(empty)
    assert len(out) == 0
    assert "rule_family" in out.columns
