"""``max_open_flows`` of 0/None means unbounded; eviction force-flushes the oldest flows at 2x the mark."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from run_live_flows import (  # noqa: E402
    FlowReassembler,
    DEFAULT_MAX_OPEN_FLOWS,
)
try:
    from scapy.all import IP, UDP, Raw  # noqa: E402
except ImportError:  # scapy is optional ([pcap] extra)
    pytest.skip("scapy not installed", allow_module_level=True)


class TestMaxOpenFlowsConfig:

    def test_default_is_bounded(self):
        r = FlowReassembler()
        assert r.max_open_flows == DEFAULT_MAX_OPEN_FLOWS
        assert r.max_open_flows > 0

    def test_zero_means_unbounded(self):
        """``0`` opts out of the bound (legacy unbounded behavior)."""
        r = FlowReassembler(max_open_flows=0)
        assert r.max_open_flows is None

    def test_none_means_unbounded(self):
        """``None`` opts out of the bound (legacy unbounded behavior)."""
        r = FlowReassembler(max_open_flows=None)
        assert r.max_open_flows is None

    def test_negative_means_unbounded(self):
        """A negative mark is treated as unbounded, not a crash."""
        r = FlowReassembler(max_open_flows=-5)
        assert r.max_open_flows is None

    def test_explicit_mark_is_kept(self):
        r = FlowReassembler(max_open_flows=5)
        assert r.max_open_flows == 5


def _udp(src, dst, sport, dport, t):
    """One UDP packet with an explicit, monotonically-increasing timestamp."""
    pkt = IP(src=src, dst=dst) / UDP(sport=sport, dport=dport) / Raw(load=b"x" * 20)
    pkt.time = t
    return pkt


class TestHighWaterEviction:

    def test_flood_is_bounded_to_mark(self):
        """A pooled flood is capped at the high-water mark; with a large timeout eviction is the only bound."""
        flushed = []
        r = FlowReassembler(timeout_s=1000.0, max_open_flows=2,
                            on_flush=flushed.append)
        n = 60
        for i in range(n):
            r.handle(_udp(f"10.0.0.{i}", "8.8.8.8", 1000 + i, 53, float(i)))
        # The dict is allowed to grow to 2*mark before evicting back to mark,
        # so the peak is in (mark, 2*mark] and it never approaches n.
        assert 2 < len(r.open_flows) <= 4
        assert len(r.open_flows) < n / 2  # bounded, not 60

    def test_unbounded_grows_without_limit(self):
        """With the bound disabled (``0``), every distinct 5-tuple stays open."""
        r = FlowReassembler(timeout_s=1000.0, max_open_flows=0)
        n = 30
        for i in range(n):
            r.handle(_udp(f"10.0.0.{i}", "8.8.8.8", 1000 + i, 53, float(i)))
        assert len(r.open_flows) == n

    def test_eviction_flushes_oldest(self):
        """Eviction force-flushes the oldest flows by ``t0``; survivors are the newest."""
        flushed = []
        r = FlowReassembler(timeout_s=1000.0, max_open_flows=2,
                            on_flush=flushed.append)
        for i in range(20):
            r.handle(_udp(f"10.0.0.{i}", "8.8.8.8", 1000 + i, 53, float(i)))
        assert flushed
        flushed_min_t0 = min(f["_t0"] for f in flushed)
        assert flushed_min_t0 <= 2.0
        open_srcs = {int(f["src"].rsplit(".", 1)[1]) for f in r.open_flows.values()}
        assert open_srcs, "expected surviving flows"
        assert min(open_srcs) >= 10
        assert max(open_srcs) == 19


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
