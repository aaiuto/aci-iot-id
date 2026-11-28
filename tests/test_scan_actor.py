"""Tests for the source-keyed scan-actor feature builder."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_prep.scan_actor import (
    ACTOR_READ_COLS,
    build_actors,
    rule_verdict,
)


def _frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for col in ACTOR_READ_COLS:
        if col not in df.columns:
            if col in ("Src IP", "Dst IP", "Label", "_file"):
                df[col] = "x"
            else:
                df[col] = 0.0
    return df[ACTOR_READ_COLS]


def _flow(t, src, dst, port, proto=6, syn=1, ack=0, label="Port Scan",
          fwd_plen=0.0, payload=0.0):
    return {
        "_t0": t, "Src IP": src, "Dst IP": dst, "Dst Port": port,
        "Protocol": proto, "SYN Flag Count": syn, "ACK Flag Count": ack,
        "Fwd Packet Length Mean": fwd_plen, "payload_len_mean": payload,
        "Label": label, "_file": "cap.pcap",
    }


def test_build_actors_counts_cardinality_and_applies_port_scan_rule():
    rows = [_flow(i, "10.0.0.1", f"10.0.0.{2 + i % 2}", 1000 + i)
            for i in range(30)]
    rows += [_flow(i, "10.0.0.9", "10.0.1.1", 80) for i in range(5)]
    actors = rule_verdict(build_actors(_frame(rows), horizon_s=None))
    scanner = actors[actors["Src IP"] == "10.0.0.1"].iloc[0]
    assert scanner["n_flows"] == 30
    assert scanner["n_port"] == 30
    assert scanner["n_dst"] == 2
    assert scanner["rule_family"] == "port_scan"
    background = actors[actors["Src IP"] == "10.0.0.9"].iloc[0]
    assert background["rule_family"] == "none"


def test_sweep_rule_catches_high_fan_out_small_payload():
    rows = [_flow(i * 2.0, "10.0.0.1", f"10.0.1.{i}", 0, proto=1)
            for i in range(60)]
    actors = rule_verdict(build_actors(_frame(rows), horizon_s=None))
    assert actors.iloc[0]["rule_family"] == "sweep"
    assert actors.iloc[0]["n_dst"] == 60
    assert actors.iloc[0]["flows_per_dst"] == 1.0


def test_flood_control_is_not_a_sweep():
    # Many destinations on one port, but heavy payloads: a flood shape, not a
    # shallow sweep. The payload/fwd-plen intent filter is what excludes it.
    rows = [_flow(i * 0.01, "10.0.0.1", f"10.0.1.{i % 60}", 53, proto=17,
                  fwd_plen=250.0, payload=300.0)
            for i in range(1200)]
    actors = rule_verdict(build_actors(_frame(rows), horizon_s=None))
    assert actors.iloc[0]["n_dst"] == 60
    assert actors.iloc[0]["payload_len_mean"] > 100
    assert actors.iloc[0]["rule_family"] == "none"


def test_benign_many_host_browsing_is_not_flagged():
    # 110 destinations but large payloads: ordinary client traffic.
    rows = [_flow(i * 0.5, "10.0.0.1", f"10.0.1.{i % 110}", 443,
                  proto=6, payload=400.0, fwd_plen=150.0)
            for i in range(220)]
    actors = rule_verdict(build_actors(_frame(rows), horizon_s=None))
    assert actors.iloc[0]["n_dst"] == 110
    assert actors.iloc[0]["rule_family"] == "none"


def test_horizon_drops_old_flows():
    rows = [_flow(0.0, "10.0.0.1", "10.0.0.2", p) for p in range(10)]
    rows += [_flow(100.0, "10.0.0.1", "10.0.0.2", 1000 + i) for i in range(10)]
    full = build_actors(_frame(rows), horizon_s=None)
    trailing = build_actors(_frame(rows), horizon_s=60.0)
    assert full.iloc[0]["n_flows"] == 20
    assert trailing.iloc[0]["n_flows"] == 10
    assert trailing.iloc[0]["n_port"] == 10


def test_intent_features_distinguish_syn_only_from_acknowledged():
    rows = [_flow(i, "10.0.0.1", f"10.0.0.{2 + i}", 1000 + i, syn=1, ack=0)
            for i in range(20)]
    rows += [_flow(100 + i, "10.0.0.1", f"10.0.1.{i}", 2000 + i, syn=1, ack=1)
             for i in range(20)]
    actors = build_actors(_frame(rows), horizon_s=None)
    assert np.isclose(actors.iloc[0]["syn_only_frac"], 0.5)
    assert np.isclose(actors.iloc[0]["ack_frac"], 0.5)
