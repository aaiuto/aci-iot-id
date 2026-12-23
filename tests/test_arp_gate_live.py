"""Streaming ArpGateAccumulator must reproduce the file-based arp_features
math exactly, and the persisted gate must load and score."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "artifacts/phase0a_validation/external_handoff"))

import run_live_flows as RLF  # noqa: E402

try:
    from scapy.all import Ether, ARP, wrpcap  # noqa: E402
except ImportError:  # scapy is optional ([pcap] extra)
    pytest.skip("scapy not installed", allow_module_level=True)

from arp_gate import arp_features  # noqa: E402


def _arp(hwsrc, psrc, hwdes, pdst, op, t):
    pkt = Ether(src=hwsrc, dst=hwdes) / ARP(hwtype=1, ptype=0x0800, hwlen=6, plen=4,
                                             op=op, hwsrc=hwsrc, psrc=psrc,
                                             hwdst=hwdes, pdst=pdst)
    pkt.time = t
    return pkt


def _synthetic_arp_pcap(path):
    """Requests, solicited replies, gratuitous replies, and IP/MAC conflicts."""
    pkts = [
        # Request for .5 from .1, then a solicited reply.
        _arp("aa:00:00:00:00:01", "192.168.1.1", "ff:ff:ff:ff:ff:ff", "192.168.1.5", 1, 1000.0),
        _arp("aa:00:00:00:00:05", "192.168.1.5", "aa:00:00:00:00:01", "192.168.1.1", 2, 1000.1),
        # Gratuitous (psrc == pdst) + unsolicited (never requested).
        _arp("aa:00:00:00:00:09", "192.168.1.9", "ff:ff:ff:ff:ff:ff", "192.168.1.9", 2, 1001.0),
        _arp("aa:00:00:00:00:09", "192.168.1.10", "ff:ff:ff:ff:ff:ff", "192.168.1.10", 2, 1001.1),
        # IP .5 claimed by a second MAC -> ip_mac_conflict; MAC .09 owns 2 IPs.
        _arp("aa:00:00:00:00:77", "192.168.1.5", "ff:ff:ff:ff:ff:ff", "192.168.1.5", 2, 1002.0),
        # Malformed ARP (bad plen) must be ignored by both paths.
        Ether(src="aa:00:00:00:00:01", dst="ff:ff:ff:ff:ff:ff") / ARP(op=1, plen=3,
         hwsrc="aa:00:00:00:00:01", psrc="192.168.1.1", pdst="192.168.1.5"),
    ]
    pkts[-1].time = 1002.1  # keep the time window comparable across paths
    wrpcap(str(path), pkts)


class TestAccumulatorParity:
    def test_features_match_file_reader(self, tmp_path):
        pcap = tmp_path / "synth_arp.pcap"
        _synthetic_arp_pcap(pcap)
        expected = arp_features(pcap)
        acc = RLF.ArpGateAccumulator()
        for pkt in RLF.iter_packets(str(pcap)):
            acc.observe(pkt)
        got = acc.features()
        assert set(got) == set(expected)
        for k in expected:
            assert got[k] == pytest.approx(expected[k], abs=1e-9), f"{k}: {got[k]} != {expected[k]}"

    def test_reset_clears_window(self, tmp_path):
        pcap = tmp_path / "synth_arp.pcap"
        _synthetic_arp_pcap(pcap)
        acc = RLF.ArpGateAccumulator()
        for pkt in RLF.iter_packets(str(pcap)):
            acc.observe(pkt)
        assert acc.features()["n_arp"] > 0
        acc.reset()
        assert acc.features()["n_arp"] == 0

    def test_non_arp_packets_ignored(self):
        from scapy.all import IP, UDP
        acc = RLF.ArpGateAccumulator()
        acc.observe(IP(src="1.1.1.1", dst="2.2.2.2") / UDP(sport=1, dport=2))
        assert acc.features()["n_arp"] == 0


class TestPersistedGate:
    def test_load_arp_gate_scores(self):
        if not RLF.ARP_GATE_PATH.exists():
            pytest.skip("artifacts/arp_gate.pkl not fitted")
        gate = RLF.load_arp_gate()
        assert gate is not None
        import json
        feats = json.load(open(RLF.ARP_GATE_PATH.with_name("arp_gate_manifest.json")))["features"]
        proba = gate.predict_proba([[0.0] * len(feats)])[0]
        assert len(proba) == 2 and 0.0 <= proba[1] <= 1.0
