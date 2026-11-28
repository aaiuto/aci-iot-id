"""Tests for the suffixed retraining and routing pipeline."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import eval_pcap_flows as E  # noqa: E402
from data_prep.heldout_sampling import (  # noqa: E402
    holdout_pcap_set, internal_split, load_holdout, train_entries,
    train_pcap_set,
)
from data_prep.train_window_pcap_mirror import (  # noqa: E402
    FRAG_COLS_MIRROR,
)
from taxonomy import CARDINALITY_CLASSES, TAXONOMY_13  # noqa: E402


def _scapy_trainer_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "scapy_full_train", ROOT / "ablation" / "scapy_full_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_macro13_accepts_int_codes_and_string_labels():
    mod = _scapy_trainer_module()
    codes = np.array([0, 1, 2])
    assert mod.macro13(codes, codes) == pytest.approx(3.0 / 13)
    assert mod.macro13(codes, np.zeros(3, dtype=int)) == pytest.approx(0.5 / 13)
    names = np.array(["Benign", "SYN Flood"])
    assert mod.macro13(names, names) == pytest.approx(2.0 / 13)


def test_shared_taxonomy_is_identical():
    """One canonical 13-class taxonomy across eval, tuning and the frontend."""
    expected = {
        "Benign", "DNS Flood", "Dictionary Attack", "ICMP Flood", "OS Scan",
        "Ping Sweep", "Port Scan", "SYN Flood", "Slowloris",
        "Vulnerability Scan", "Host Discovery", "ARP Spoofing", "UDP Flood",
    }
    assert E.TAXONOMY_13 == TAXONOMY_13
    assert set(TAXONOMY_13) == expected
    assert set(CARDINALITY_CLASSES) <= expected


def test_holdout_exclusion_helpers(tmp_path):
    doc = {
        "files": {
            "a.pcap": {"pcap": "a.pcap", "split": "holdout", "label": "Benign", "fragment": "x"},
            "b.pcap": {"pcap": "b.pcap", "split": "train", "label": "Benign", "fragment": "y"},
            "c.pcap": {"pcap": "c.pcap", "split": "train", "label": "UDP Flood", "fragment": "z"},
        }
    }
    p = tmp_path / "h.json"
    p.write_text(json.dumps(doc))
    loaded = load_holdout(p)
    assert holdout_pcap_set(loaded) == {"a.pcap"}
    assert train_pcap_set(loaded) == {"b.pcap", "c.pcap"}
    assert [e["pcap"] for e in train_entries(loaded)] == ["b.pcap", "c.pcap"]


def test_real_holdout_side_is_disjoint():
    h = load_holdout()
    assert holdout_pcap_set(h).isdisjoint(train_pcap_set(h))
    assert len(holdout_pcap_set(h)) == h["counts"]["holdout_pcaps"]
    assert len(train_pcap_set(h)) == h["counts"]["train_pcaps"]


def test_internal_validation_slice_is_train_side_and_deterministic():
    """Tuning must score pcaps the retrained models never trained on."""
    h = load_holdout()
    val = internal_split(h, 0.10, "tune-v13")
    assert val, "empty validation slice"
    assert val <= train_pcap_set(h)
    assert val.isdisjoint(holdout_pcap_set(h))
    assert val == internal_split(h, 0.10, "tune-v13")
    assert val != internal_split(h, 0.10, "a-different-seed-label")


def test_mirror_fragment_columns_include_window_inputs():
    for c in ("Src IP", "Dst IP", "Src Port", "Dst Port", "_t0", "Label"):
        assert c in FRAG_COLS_MIRROR


def test_harmonized_macro13_counts_unnameable_classes_as_zero(tmp_path):
    true = np.array(["Benign"] * 10 + ["UDP Flood"] * 10)
    pred = np.array(["Benign"] * 20)  # a one-class model
    m = E.score_row("one_class", true, pred, ["Benign"], tmp_path, {})
    # score_row excludes OOT-true rows, leaving one nameable class at F1=1.
    assert m["harmonized_macro13"] == pytest.approx(1.0 / 13)
    assert m["coverage"]["out_of_taxonomy_true"] == {"UDP Flood": 10}
    assert m["harmonized_macro13"] < m["macro"]["f1"]


def test_sequence_stack_defaults_are_unchanged_without_config(monkeypatch):
    """Passing no routing config must actually construct the deployed arbiter defaults."""
    from data_prep.routing import (
        MIRROR_OVERRIDE_THRESHOLD, TRUSTED_OVERRIDE_CLASSES_MIRROR,
    )

    captured = {}

    class FakeArbiter:
        def __init__(self, trusted, mirror_threshold):
            captured["trusted"] = set(trusted)
            captured["threshold"] = mirror_threshold

        def route(self, *args, **kwargs):
            return {"final_class": "Benign", "final_conf": 0.1,
                    "final_source": "per_flow"}

    class FakeWindower:
        def __init__(self, model):
            pass

        def reset(self):
            pass

        def add_flow_token(self, flow):
            return None

        def predict_batch(self, pending):
            return [], []

    class FakeGate:
        def __init__(self, config):
            captured["gate"] = config

        def reset(self):
            pass

        def update(self, flow, flow_id):
            pass

        def is_flagged(self, flow_id):
            return False

    monkeypatch.setattr(E, "RouteArbiter", FakeArbiter)
    monkeypatch.setattr(E, "MirrorWindower", FakeWindower)
    monkeypatch.setattr(E, "FloodGate", FakeGate)

    df = pd.DataFrame({"_pcap": ["a.pcap"], "_t0": [0.0], "_row_id": [0]})
    E.run_sequence_stack(df, np.array(["Benign"], dtype=object),
                         np.array([0.9]), {"mirror": {"model": object()}}, None)

    assert captured["trusted"] == TRUSTED_OVERRIDE_CLASSES_MIRROR
    assert captured["threshold"] == MIRROR_OVERRIDE_THRESHOLD == 0.85
    assert captured["gate"].window_s == 30.0
    assert captured["gate"].min_flows == 50


def test_apply_scan_family_final_is_a_separate_opt_in_row():
    """The family verdict must not mutate the baseline routed arrays."""
    from data_prep.routing import SCAN_DISPLAY_CLASS

    cfg = {"trusted_classes": ["Port Scan"], "mirror_threshold": 0.85,
           "scan_family": {"enabled": True, "threshold": 0.5,
                           "require_no_competing_call": True}}
    sc = np.array(["Benign", "Benign", "Slowloris"], dtype=object)
    mc = np.array(["Vulnerability Scan", "OS Scan", "Port Scan"], dtype=object)
    mconf = np.array([0.96, 0.44, 0.90])
    fc = np.array(["Benign", "Benign", "Slowloris"], dtype=object)
    fconf = np.array([0.12, 0.11, 0.15])
    fs = np.array(["per_flow", "per_flow", "per_flow"], dtype=object)

    nfc, nfconf, nfs, fired = E.apply_scan_family_final(
        sc, mc, mconf, fc, fconf, fs, cfg)

    assert fired == 1  # only the 0.96 untrusted scan over a Benign flow
    assert nfc[0] == SCAN_DISPLAY_CLASS and nfc[0] != fc[0]
    assert nfconf[0] == 0.96 and nfs[0] == "scan_family"
    assert nfc[1] == "Benign" and nfc[2] == "Slowloris"
    assert list(fc) == ["Benign", "Benign", "Slowloris"]
    assert list(fs) == ["per_flow"] * 3


def test_apply_scan_family_final_disabled_returns_none():
    sc = np.array(["Benign"], dtype=object)
    assert E.apply_scan_family_final(sc, sc, np.array([0.9]), sc,
                                     np.array([0.1]), sc, None) is None
    assert E.apply_scan_family_final(sc, sc, np.array([0.9]), sc,
                                     np.array([0.1]), sc,
                                     {"scan_family": {"enabled": False}}) is None


def test_batched_path_routes_flows_without_tokens(monkeypatch):
    """Flows whose token build fails must still get a final verdict (per-flow fallback).

    Regression: the batched path used to skip routing entirely for flows whose
    windower produced no token, dropping them from the routing score instead of
    falling back to the per-flow verdict.
    """
    routed = []

    class FakeArbiter:
        def __init__(self, trusted, mirror_threshold):
            pass

        def route(self, pf_class, pf_conf, win, flag):
            routed.append({"win": win, "pf_class": pf_class, "pf_conf": pf_conf})
            return {"final_class": "Benign", "final_conf": 0.5,
                    "final_source": "per_flow"}

    class FakeWindower:
        def __init__(self, model):
            pass

        def reset(self):
            pass

        def add_flow_token(self, flow):
            # Second flow: non-unicast dst / missing fields — no token.
            return None if flow["_row_id"] == 1 else {
                "token": np.zeros((4, 4), dtype=np.float32),
                "payload": None,
                "group": {"key": "dst:1.1.1.1", "scope": "dst", "dst": "1.1.1.1",
                           "n_flows": 1, "n_srcs": 1, "pkt_rate": 1.0, "span": 5.0},
                "ts": 0.0,
                "dst": "1.1.1.1",
            }

        def predict_batch(self, pending):
            return ["Benign"] * len(pending), [0.9] * len(pending)

    class FakeGate:
        def __init__(self, config):
            pass

        def reset(self):
            pass

        def update(self, flow, flow_id):
            pass

        def is_flagged(self, flow_id):
            return False

    monkeypatch.setattr(E, "RouteArbiter", FakeArbiter)
    monkeypatch.setattr(E, "MirrorWindower", FakeWindower)
    monkeypatch.setattr(E, "FloodGate", FakeGate)

    df = pd.DataFrame({
        "_pcap": ["a.pcap", "a.pcap"],
        "_t0": [0.0, 0.1],
        "_row_id": [0, 1],
    })
    sc = np.array(["Benign", "Benign"], dtype=object)
    sf = np.array([0.9, 0.9])
    E.run_sequence_stack(df, sc, sf, {"mirror": {"model": object()}}, None)

    # Both flows routed; exactly one falls back to win=None (the tokenless flow).
    assert len(routed) == 2
    assert sum(1 for r in routed if r["win"] is None) == 1
    assert sum(1 for r in routed if r["win"] is not None) == 1
