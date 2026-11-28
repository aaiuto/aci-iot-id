"""Rule-based sliding-window flood/scan gate applied after per-flow classification.

Population counts, protocol/payload uniformity and endpoint fan-out flag floods
and scans without relying on model confidence, which is OOD on real data.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class FloodGateConfig:
    window_s: float = 10.0          # sliding window length (seconds)
    min_flows: int = 50             # minimum flows in window to trigger
    proto_uniformity: float = 0.85  # fraction of flows that must be same protocol
    payload_uniformity: float = 0.90  # fraction of flows with same payload length
    min_distinct_dst: int = 20      # for scan: min distinct destination IPs
    min_distinct_port: int = 20     # for scan: min distinct destination ports
    enabled: bool = True


@dataclass
class _EndpointState:
    """Sliding-window state for one endpoint (source or destination IP)."""
    flows: list = field(default_factory=list)  # list of (ts, proto, plen, payload_hash)

    def add(self, ts: float, proto: int, plen: float, payload_hash: int) -> None:
        self.flows.append((ts, proto, plen, payload_hash))

    def prune(self, now: float, window_s: float) -> None:
        cutoff = now - window_s
        self.flows = [f for f in self.flows if f[0] >= cutoff]

    def stats(self) -> dict:
        if not self.flows:
            return {"count": 0}
        n = len(self.flows)
        protos = [f[1] for f in self.flows]
        plens = [f[2] for f in self.flows]

        # Protocol uniformity: fraction of flows with the most common protocol
        proto_counts = pd.Series(protos).value_counts()
        proto_uniform = float(proto_counts.iloc[0] / n) if n else 0.0

        # Payload uniformity: fraction of flows with the most common payload length
        plen_r = np.round(plens)
        plen_counts = pd.Series(plen_r).value_counts()
        payload_uniform = float(plen_counts.iloc[0] / n) if n else 0.0

        return {
            "count": n,
            "proto_uniform": proto_uniform,
            "payload_uniform": payload_uniform,
        }


class FloodGate:
    """Sliding-window flood/scan gate over per-endpoint flow populations."""

    def __init__(self, config: FloodGateConfig | None = None):
        self.config = config or FloodGateConfig()
        self._src_state: dict[str, list] = defaultdict(list)  # src_ip -> [(ts, proto, plen, phash, dst, port)]
        self._dst_state: dict[str, list] = defaultdict(list)  # dst_ip -> [(ts, proto, plen, phash, src, port)]
        self._flagged: set[int] = set()
        self._now: float = 0.0

    def update(self, flow: dict, flow_id: int = -1) -> None:
        if not self.config.enabled:
            return

        ts = float(flow.get("_t0", flow.get("_ts", self._now)))
        self._now = max(self._now, ts)

        src = flow.get("Src IP", "")
        dst = flow.get("Dst IP", "")
        proto = int(flow.get("Protocol", 0))
        plen = float(flow.get("payload_len_mean", 0.0))
        sport = int(flow.get("Src Port", 0) or 0)
        dport = int(flow.get("Dst Port", 0) or 0)

        # Rounded payload length stands in for content: raw bytes are unavailable
        # at the flow level.
        phash = int(round(plen))

        self._src_state[src].append((ts, proto, plen, phash, dst, dport))
        self._dst_state[dst].append((ts, proto, plen, phash, src, sport))

        self._prune()
        self._check(src, dst, flow_id)

    def _prune(self) -> None:
        cutoff = self._now - self.config.window_s
        for state in (self._src_state, self._dst_state):
            for key in list(state.keys()):
                state[key] = [f for f in state[key] if f[0] >= cutoff]
                if not state[key]:
                    del state[key]

    def _check(self, src: str, dst: str, flow_id: int) -> None:
        cfg = self.config

        # Source side: outbound flood or scan.
        src_flows = self._src_state.get(src, [])
        if len(src_flows) >= cfg.min_flows:
            n = len(src_flows)
            protos = [f[1] for f in src_flows]
            plens = [f[2] for f in src_flows]
            dsts = set(f[4] for f in src_flows)
            ports = set(f[5] for f in src_flows)

            proto_counts = pd.Series(protos).value_counts()
            proto_uniform = float(proto_counts.iloc[0] / n)

            plen_r = np.round(plens)
            plen_counts = pd.Series(plen_r).value_counts()
            payload_uniform = float(plen_counts.iloc[0] / n) if n else 0.0

            is_flood = (
                proto_uniform >= cfg.proto_uniformity
                and payload_uniform >= cfg.payload_uniformity
            )

            is_scan = (
                len(dsts) >= cfg.min_distinct_dst
                or len(ports) >= cfg.min_distinct_port
            )

            if is_flood or is_scan:
                if flow_id >= 0:
                    self._flagged.add(flow_id)

        # Destination side: flood at dst.
        dst_flows = self._dst_state.get(dst, [])
        if len(dst_flows) >= cfg.min_flows:
            n = len(dst_flows)
            protos = [f[1] for f in dst_flows]
            plens = [f[2] for f in dst_flows]
            srcs = set(f[4] for f in dst_flows)

            proto_counts = pd.Series(protos).value_counts()
            proto_uniform = float(proto_counts.iloc[0] / n)

            plen_r = np.round(plens)
            plen_counts = pd.Series(plen_r).value_counts()
            payload_uniform = float(plen_counts.iloc[0] / n) if n else 0.0

            is_flood = (
                proto_uniform >= cfg.proto_uniformity
                and payload_uniform >= cfg.payload_uniformity
            )

            # Many distinct sources targeting one dst is also a flood.
            is_flood_many_src = len(srcs) >= cfg.min_distinct_dst

            if is_flood or is_flood_many_src:
                if flow_id >= 0:
                    self._flagged.add(flow_id)

    def is_flagged(self, flow_id: int) -> bool:
        return flow_id in self._flagged

    def flag_count(self) -> int:
        return len(self._flagged)

    def reset(self) -> None:
        self._src_state.clear()
        self._dst_state.clear()
        self._flagged.clear()
        self._now = 0.0

    def summary(self) -> dict:
        n_src = len(self._src_state)
        n_dst = len(self._dst_state)
        max_src = max((len(v) for v in self._src_state.values()), default=0)
        max_dst = max((len(v) for v in self._dst_state.values()), default=0)
        return {
            "enabled": self.config.enabled,
            "window_s": self.config.window_s,
            "active_src_endpoints": n_src,
            "active_dst_endpoints": n_dst,
            "max_flows_per_src": max_src,
            "max_flows_per_dst": max_dst,
            "flagged_flows": len(self._flagged),
        }
