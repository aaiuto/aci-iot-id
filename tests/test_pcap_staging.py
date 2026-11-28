"""Staging a selected pcap switches source/model without starting playback."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import gui.server as GUI

PCAP = b"\xd4\xc3\xb2\xa1" + b"\x00" * 64
CLASSES = [f"c{i}" for i in range(13)]


@pytest.fixture
def staged_server(tmp_path, monkeypatch):
    """A default csv/tshark app with the heavy artifact loads stubbed out."""
    calls = []
    state = SimpleNamespace(
        args=SimpleNamespace(
            source="csv", model_set="tshark", _cli_model_set="auto",
            rag=True, kg=True,
            scapy_model_dir=str(tmp_path / "scapy"), num_flows=0,
        ),
        state={"source": "csv", "staged_file": None, "num_flows": 1000},
        params={"source": "csv", "file": None, "num_flows": 1000},
        model_set="tshark", model=object(), label_mapping={0: "Benign"},
        scaler=None, vocab_sizes={}, cat_cols=[], numeric_cols=[],
        calibrator={"temperature": 1.0},
        enricher=None, kg_graph=None,
        # Skip the hybrid-ICMP tshark reload (already loaded at startup).
        tshark_model=object(), tshark_label_mapping={0: "Benign"},
        tshark_vocab_sizes={}, _load_kg=lambda sw: None,
        _home_args_source="csv", _home_model_set="tshark",
        _home_params={"source": "csv", "file": None},
        _thread=None, _stop=SimpleNamespace(is_set=lambda: False),
        start=lambda: calls.append(True) or True,
        stop=lambda: None,
    )
    monkeypatch.setattr(GUI.RLF, "load_model_artifacts",
                        lambda sw: (object(), {0: "Benign"}, None, {}, [], []))
    monkeypatch.setattr(GUI.RLF, "_scapy_layout", lambda d: Path(d))
    monkeypatch.setattr(GUI.RLF, "load_scapy_calibrator",
                        lambda d: {"temperature": 0.7,
                                   "temperatures": [0.5] * 13,
                                   "temperature_classes": CLASSES})
    monkeypatch.setattr(GUI.RLF, "make_enricher", lambda sw: object())
    updir = GUI.STATIC_DIR.parent / "uploaded"
    before = set(updir.glob("*.pcap*")) if updir.exists() else set()
    yield TestClient(GUI.build_app(state)), state, calls
    for leftover in (set(updir.glob("*.pcap*")) - before if updir.exists() else set()):
        leftover.unlink(missing_ok=True)


class TestStageOnlyUpload:
    def test_selecting_pcap_switches_source_and_model_without_starting(self, staged_server):
        client, state, calls = staged_server
        with client:
            resp = client.post(
                "/api/run_pcap?stage_only=1&num_flows=37",
                files={"file": ("wire.pcap", PCAP, "application/octet-stream")},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["staged"] == "wire.pcap"
        assert "started" not in body

        assert state.state["source"] == "pcap"
        assert state.params["source"] == "pcap"
        assert state.args.source == "pcap"
        assert state.model_set == "scapy"
        assert state.args.model_set == "scapy"
        assert state.state["staged_file"] == "wire.pcap"
        assert state.state["num_flows"] == 37
        assert Path(state.params["file"]).is_file()
        assert calls == [], "staging must not start playback"

        # Play still restores the home csv/tshark source.
        assert state._home_args_source == "csv"
        assert state._home_model_set == "tshark"

        with client:
            h = client.get("/api/health").json()
        assert h["source"] == "pcap"
        assert h["model_set"] == "scapy"
        assert h["staged_file"] == "wire.pcap"
        assert h["calibrated_temperatures"] == [0.5] * 13

    def test_run_button_reuses_staged_bytes(self, staged_server):
        client, state, calls = staged_server
        with client:
            client.post(
                "/api/run_pcap?stage_only=1&num_flows=37",
                files={"file": ("wire.pcap", PCAP, "application/octet-stream")},
            )
            resp = client.post("/api/run_staged_pcap?num_flows=12")
        assert resp.json() == {"started": True, "file": "wire.pcap"}
        assert calls == [True]
        assert state.state["source"] == "pcap"
        assert state.state["num_flows"] == 12

    def test_full_upload_still_starts_immediately(self, staged_server):
        client, state, calls = staged_server
        with client:
            resp = client.post(
                "/api/run_pcap?num_flows=0",
                files={"file": ("wire.pcap", PCAP, "application/octet-stream")},
            )
        assert resp.json() == {"started": True, "file": "wire.pcap"}
        assert calls == [True]
        assert state.model_set == "scapy"
        assert state.state["source"] == "pcap"
        assert state.state["num_flows"] == 1000  # 0 keeps the server-held cap
