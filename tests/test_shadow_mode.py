"""Shadow mode is observational: served predictions are byte-identical with
shadow on or off, and the ARP override is applied identically to both models
in the comparison log only."""

import argparse
import json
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

V3_DIR = ROOT / "artifacts/scapy_cnn_v44_relabel"
pytestmark = pytest.mark.skipif(
    not (V3_DIR / "model.pth").exists() or not RLF.ARP_GATE_PATH.exists(),
    reason="shadow artifacts (scapy_cnn_v44_relabel / arp_gate.pkl) not present")


def _make_pcap(path):
    pkts = []
    t = 1700000000.0
    for i in range(6):
        pkts.append(IP(src="192.168.1.10", dst="192.168.1.20") /
                    UDP(sport=40000 + i, dport=53) / Raw(load=b"query" * 8))
        pkts[-1].time = t + i * 0.01
    wrpcap(str(path), pkts)


def _load_scapy(model_dir):
    args = argparse.Namespace(scapy_model_dir=str(model_dir))
    model, label_mapping, scaler, vocab_sizes, cat_cols, numeric_cols = \
        RLF.load_scapy_artifacts(args)
    cat_mappings = joblib.load(RLF._scapy_layout(str(model_dir)) / "cat_mappings.pkl")
    return model, label_mapping, scaler, cat_cols, numeric_cols, cat_mappings


def _served_recs(df, served):
    model, label_mapping, scaler, cat_cols, numeric_cols, cat_mappings = served
    return RLF.predict_chunk(df, model, label_mapping, scaler, cat_cols, numeric_cols,
                             quiet=True, cat_mappings=cat_mappings, coded_inputs=False,
                             neutral_cols=RLF.SCAPY_NEUTRAL_COLS, clip_z=RLF.SCAPY_CLIP_Z,
                             calibrator=None)


def _bare_app(shadow_args):
    app = App.__new__(App)
    app.state = {}
    app._load_shadow(shadow_args)
    return app


class TestShadowLoad:
    def test_shadow_off_by_default(self):
        app = _bare_app(SimpleNamespace(shadow=False))
        assert app.shadow_enabled is False
        assert app.state["shadow"]["enabled"] is False

    def test_shadow_on_loads_v3_and_gate(self):
        app = _bare_app(SimpleNamespace(shadow=True,
                                        shadow_model_dir=str(V3_DIR)))
        assert app.shadow_enabled is True
        assert app.shadow["dir"] == str(V3_DIR)
        assert app._arp_gate is not None
        assert app._arp_acc is not None


class TestShadowCompare:
    def test_served_recs_unchanged_and_counters_move(self, tmp_path):
        pcap = tmp_path / "flows.pcap"
        _make_pcap(pcap)
        flows = RLF.flows_from_pcap(str(pcap), include_payload_bytes=True)
        df = pd.DataFrame(flows)
        served = _load_scapy(RLF.SCAPY_MODEL_DIR)
        recs = _served_recs(df, served)
        assert recs, "expected served predictions on synthetic flows"
        before = [r["class"] for r in recs]

        app = _bare_app(SimpleNamespace(shadow=True, shadow_model_dir=str(V3_DIR)))
        app._shadow_compare(df, recs, RLF.SCAPY_NEUTRAL_COLS, RLF.SCAPY_CLIP_Z)

        assert [r["class"] for r in recs] == before, "shadow must not mutate served recs"
        sh = app.state["shadow"]
        assert sh["compared"] == len(recs)
        assert sh["gate_evals"] == 1
        assert len(app._shadow_log) == len(recs)
        assert sh["agree"] + sum(n for subs in sh["disagreements"].values()
                                 for n in subs.values()) == len(recs)

    def test_override_applies_identically_to_both(self, tmp_path):
        class StubGate:
            def __init__(self, prob):
                self.prob = prob

            def predict_proba(self, X):
                return [[1.0 - self.prob, self.prob]]

        pcap = tmp_path / "flows.pcap"
        _make_pcap(pcap)
        df = pd.DataFrame(RLF.flows_from_pcap(str(pcap), include_payload_bytes=True))
        served = _load_scapy(RLF.SCAPY_MODEL_DIR)
        recs = _served_recs(df, served)

        app = _bare_app(SimpleNamespace(shadow=True, shadow_model_dir=str(V3_DIR)))
        app._arp_gate = StubGate(0.9)  # fires
        app._shadow_compare(df, recs, RLF.SCAPY_NEUTRAL_COLS, RLF.SCAPY_CLIP_Z)
        assert app.state["shadow"]["override_fired"] == 1
        assert all(e["served"] == "ARP Spoofing" and e["shadow"] == "ARP Spoofing"
                   and e["fired"] for e in app._shadow_log)

        app2 = _bare_app(SimpleNamespace(shadow=True, shadow_model_dir=str(V3_DIR)))
        app2._arp_gate = StubGate(0.1)  # does not fire
        app2._shadow_compare(df, recs, RLF.SCAPY_NEUTRAL_COLS, RLF.SCAPY_CLIP_Z)
        assert app2.state["shadow"]["override_fired"] == 0
        assert all(not e["fired"] for e in app2._shadow_log)
        assert [e["served"] for e in app2._shadow_log] == [r["class"] for r in recs]
