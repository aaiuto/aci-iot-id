"""The promoted 44-feature model (artifacts/scapy_cnn_v44_relabel) is the
serving default: it loads, excludes the Dictionary Attack gate feature
(Flow Duration), carries its own holdout-fit isotonic calibrator, and
predicts with calibration applied. Shadow fallback is the per-file model."""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_prep"))

import run_live_flows as RLF  # noqa: E402

try:
    from scapy.all import IP, UDP, Raw, wrpcap  # noqa: E402
except ImportError:  # scapy is optional ([pcap] extra)
    pytest.skip("scapy not installed", allow_module_level=True)

from gui.app import App  # noqa: E402
from taxonomy import TAXONOMY_13  # noqa: E402

V44_DIR = ROOT / "artifacts/scapy_cnn_v44_relabel"
V2_DIR = ROOT / "artifacts/scapy_cnn_v2"
V44_PERFILE_DIR = ROOT / "artifacts/scapy_cnn_v44_perfile"
pytestmark = pytest.mark.skipif(
    not (V44_DIR / "model.pth").exists() or not (V2_DIR / "model.pth").exists()
    or not (V44_PERFILE_DIR / "model.pth").exists(),
    reason="promoted v44 / per-file artifacts not present")


def _load(model_dir):
    args = argparse.Namespace(scapy_model_dir=str(model_dir))
    model, label_mapping, scaler, vocab_sizes, cat_cols, numeric_cols = \
        RLF.load_scapy_artifacts(args)
    cat_mappings = joblib.load(RLF._scapy_layout(str(model_dir)) / "cat_mappings.pkl")
    return model, label_mapping, scaler, cat_cols, numeric_cols, cat_mappings


def _make_flows(tmp_path):
    pcap = tmp_path / "flows.pcap"
    t = 1700000000.0
    for i in range(6):
        pkt = IP(src="192.168.1.10", dst="192.168.1.20") / \
            UDP(sport=40000 + i, dport=53) / Raw(load=b"query" * 8)
        pkt.time = t + i * 0.01
        wrpcap(str(pcap), [pkt], append=bool(i))
    return pd.DataFrame(RLF.flows_from_pcap(str(pcap), include_payload_bytes=True))


def test_default_is_v44_without_gate_feature():
    assert RLF.SCAPY_MODEL_DIR.name == "scapy_cnn_v44_relabel"
    model, label_mapping, scaler, cat_cols, numeric_cols, _ = _load(RLF.SCAPY_MODEL_DIR)
    assert len(numeric_cols) == 44
    assert "Flow Duration" not in numeric_cols
    assert sorted(label_mapping.values()) == sorted(TAXONOMY_13)


def test_default_calibrator_is_v44_isotonic_fit():
    cal = RLF.load_scapy_calibrator()
    assert cal.get("type") == "isotonic"
    assert cal.get("source") == "fit_v44_calibrator.py"
    assert cal.get("fit_rows") == 82850
    assert set(cal["isotonic_classes"]) == set(TAXONOMY_13)


def test_predict_with_promoted_calibrator(tmp_path):
    df = _make_flows(tmp_path)
    served = _load(RLF.SCAPY_MODEL_DIR)
    model, label_mapping, scaler, cat_cols, numeric_cols, cat_mappings = served
    recs = RLF.predict_chunk(
        df, model, label_mapping, scaler, cat_cols, numeric_cols,
        quiet=True, cat_mappings=cat_mappings, coded_inputs=False,
        neutral_cols=RLF.SCAPY_NEUTRAL_COLS, clip_z=RLF.SCAPY_CLIP_Z,
        calibrator=RLF.load_scapy_calibrator())
    assert recs, "expected predictions from the promoted model"
    for r in recs:
        assert r["class"] in TAXONOMY_13
        assert 0.0 < r["conf"] <= 1.0
        assert r["calibrated"] is True


def test_shadow_fallback_is_44_feature_per_file():
    # Shadow default is the 44-feature per-file model, so shadow
    # comparisons against the served model differ only in labeling.
    app = App.__new__(App)
    app.state = {}
    app._load_shadow(SimpleNamespace(shadow=True))  # no shadow_model_dir
    assert app.shadow_enabled is True
    assert app.shadow["dir"] == str(V44_PERFILE_DIR)
    assert len(app.shadow["numeric_cols"]) == 44
    assert "Flow Duration" not in app.shadow["numeric_cols"]
