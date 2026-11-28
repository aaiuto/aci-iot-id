"""Tests for the opt-in M3 scan-actor routing module."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ablation.scan_actor_m1 import FEATURES
from data_prep.scan_actor_route import load_scan_actor_config, pcap_verdict


def test_config_requires_all_keys(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"detector": "x"}))
    with pytest.raises(ValueError, match="missing keys"):
        load_scan_actor_config(bad)


def test_config_rejects_unknown_subtypes(tmp_path):
    cfg = {
        "detector": "d", "subtype_head": "h",
        "allowed_subtypes": ["Port Scan", "Banana"],
        "min_confidence": 0.75, "min_gated_actors": 1,
    }
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="unknown allowed_subtypes"):
        load_scan_actor_config(p)


def test_v14_config_loads(tmp_path):
    cfg = load_scan_actor_config("Datasets/archive/experiments/routing_v14.json")
    assert cfg["allowed_subtypes"] == ["Port Scan", "Ping Sweep"]
    assert cfg["min_confidence"] >= 0.7


def test_v15_config_is_recovery_only():
    cfg = load_scan_actor_config("Datasets/archive/experiments/routing_v15.json")
    assert cfg["only_when_base_not_scan"] is True


def test_recovery_only_blocks_scan_to_scan_renaming(monkeypatch, tmp_path):
    """Recovery mode must not rename a pcap that already has a scan class."""
    class Detector:
        def predict_proba(self, X):
            return np.tile([0.05, 0.95], (len(X), 1))

    class Head:
        classes_ = [0, 1, 2, 3, 4]

        def predict_proba(self, X):
            p = np.zeros((len(X), 5))
            p[:, 1] = 1.0  # Ping Sweep
            return p

    arts = {
        "detector_model": Detector(), "gate_threshold": 0.5,
        "head": Head(), "subtypes": ["Port Scan", "Ping Sweep", "OS Scan",
                                     "Vulnerability Scan", "Host Discovery"],
        "features": FEATURES,
    }
    actors = pd.DataFrame({c: [1.0] for c in FEATURES})
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr("data_prep.scan_actor_route.build_actors",
                        lambda *a, **k: actors)
    cfg = {
        "horizon_s": 60.0, "min_actor_flows": 5, "min_gated_actors": 1,
        "min_confidence": 0.75, "allowed_subtypes": ["Ping Sweep"],
        "only_when_base_not_scan": True,
    }
    frag = tmp_path / "x.parquet"
    assert pcap_verdict(frag, arts, cfg, base_class="OS Scan")["subtype"] is None
    assert pcap_verdict(frag, arts, cfg, base_class="Benign")["subtype"] == "Ping Sweep"
    cfg["only_when_base_not_scan"] = False
    assert pcap_verdict(frag, arts, cfg, base_class="OS Scan")["subtype"] == "Ping Sweep"
