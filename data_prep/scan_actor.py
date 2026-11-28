"""Source-keyed actor features for scan/sweep detection.

Scans are bursty and concentrated in a few sources, so the prediction unit is
one (Src IP, Protocol) actor over a trailing horizon, not a flow or short cohort.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ACTOR_READ_COLS = [
    "_t0", "Src IP", "Dst IP", "Dst Port", "Protocol",
    "Flow Duration", "SYN Flag Count", "ACK Flag Count", "RST Flag Count",
    "Total Fwd Packet", "Total Bwd packets", "Fwd Packet Length Mean",
    "Flow IAT Mean", "Flow Bytes/s", "payload_len_mean", "entropy_mean",
    "http_frac", "dns_frac", "Idle Mean", "Label", "_file",
]

ACTOR_KEYS = ["Src IP", "Protocol"]

ACTOR_OUTPUT_COLS = ACTOR_KEYS + [
    "n_flows", "span_s", "n_dst", "n_port", "syn_only_frac", "ack_frac",
    "rst_frac", "bwd_frac", "mean_duration", "mean_iat", "std_iat",
    "mean_bytes_s", "mean_fwd_plen", "payload_len_mean", "entropy_mean",
    "http_frac", "dns_frac", "idle_mean", "n_fwd", "n_bwd", "label", "pcap",
    "entropy_port", "top_port_share", "longest_port_run", "entropy_dst",
    "top_dst_share", "n_pair", "rate", "flows_per_dst", "iat_cv", "actor_id",
]


def _longest_port_run(values: pd.Series) -> int:
    ports = pd.to_numeric(values, errors="coerce").dropna().astype(np.int64).unique()
    if ports.size == 0:
        return 0
    ports.sort()
    best = run = 1
    for a, b in zip(ports[:-1], ports[1:]):
        run = run + 1 if b == a + 1 else 1
        best = max(best, run)
    return int(best)


def build_actors(fragment: pd.DataFrame, horizon_s: float | None = 60.0,
                 min_actor_flows: int = 5) -> pd.DataFrame:
    """Turn one pcap's flows into one row per (Src IP, Protocol) actor.

    horizon_s limits actors to trailing flows (None = whole capture); one-flow
    sources are dropped because spoofed floods create millions that cannot meet
    the cardinality rules.
    """
    missing = [c for c in ACTOR_READ_COLS if c not in fragment.columns]
    if missing:
        raise ValueError(f"fragment missing columns: {missing}")
    df = fragment
    if horizon_s is not None:
        last = df.groupby(ACTOR_KEYS, sort=False)["_t0"].transform("max")
        df = df[df["_t0"] >= last - float(horizon_s)]
    if df.empty:
        return pd.DataFrame(columns=ACTOR_OUTPUT_COLS)
    if min_actor_flows > 1:
        sizes = df.groupby(ACTOR_KEYS, sort=False)["_t0"].transform("size")
        df = df[sizes >= int(min_actor_flows)]
    if df.empty:
        return pd.DataFrame(columns=ACTOR_OUTPUT_COLS)
    work = df.copy()
    work["_syn_only"] = ((work["SYN Flag Count"].fillna(0) > 0) &
                         (work["ACK Flag Count"].fillna(0) == 0)).astype(float)
    work["_ack"] = (work["ACK Flag Count"].fillna(0) > 0).astype(float)
    work["_rst"] = (work["RST Flag Count"].fillna(0) > 0).astype(float)
    work["_bwd"] = (work["Total Bwd packets"].fillna(0) > 0).astype(float)
    grouped = work.groupby(ACTOR_KEYS, sort=False)
    base = grouped.agg(
        n_flows=("_t0", "size"),
        t_min=("_t0", "min"),
        t_max=("_t0", "max"),
        n_dst=("Dst IP", "nunique"),
        n_port=("Dst Port", "nunique"),
        syn_only_frac=("_syn_only", "mean"),
        ack_frac=("_ack", "mean"),
        rst_frac=("_rst", "mean"),
        bwd_frac=("_bwd", "mean"),
        mean_duration=("Flow Duration", "mean"),
        mean_iat=("Flow IAT Mean", "mean"),
        std_iat=("Flow IAT Mean", "std"),
        mean_bytes_s=("Flow Bytes/s", "mean"),
        mean_fwd_plen=("Fwd Packet Length Mean", "mean"),
        payload_len_mean=("payload_len_mean", "mean"),
        entropy_mean=("entropy_mean", "mean"),
        http_frac=("http_frac", "mean"),
        dns_frac=("dns_frac", "mean"),
        idle_mean=("Idle Mean", "mean"),
        n_fwd=("Total Fwd Packet", "sum"),
        n_bwd=("Total Bwd packets", "sum"),
        label=("Label", "first"),
        pcap=("_file", "first"),
    )
    base["span_s"] = base["t_max"] - base["t_min"]
    base = base.drop(columns=["t_min", "t_max"])

    # Entropy/dominant share use the distinct-value table, not every flow.
    parts = [base]
    for value_col, prefix in (("Dst Port", "port"), ("Dst IP", "dst")):
        vc = work.groupby(ACTOR_KEYS + [value_col], sort=False).size().reset_index(name="c")
        total = vc.groupby(ACTOR_KEYS, sort=False)["c"].transform("sum")
        p = vc["c"] / total
        vc["_ent"] = -p * np.log2(np.maximum(p, 1e-12))
        gvc = vc.groupby(ACTOR_KEYS, sort=False)
        parts.append(gvc["_ent"].sum().rename(f"entropy_{prefix}"))
        parts.append((gvc["c"].max() / base["n_flows"]).rename(f"top_{prefix}_share"))
        if value_col == "Dst Port":
            parts.append(gvc[value_col].apply(_longest_port_run).rename("longest_port_run"))
    pairs = (work.drop_duplicates(ACTOR_KEYS + ["Dst IP", "Dst Port"])
             .groupby(ACTOR_KEYS, sort=False).size().rename("n_pair"))
    parts.append(pairs)
    actors = pd.concat(parts, axis=1)
    actors["rate"] = actors["n_flows"] / actors["span_s"].clip(lower=1.0)
    actors["flows_per_dst"] = actors["n_flows"] / actors["n_dst"].clip(lower=1)
    actors["iat_cv"] = (actors["std_iat"].fillna(0.0) /
                        actors["mean_iat"].clip(lower=1e-6)).fillna(0.0)
    actors = actors.reset_index()
    actors["label"] = actors["label"].astype(str)
    actors["pcap"] = actors["pcap"].astype(str)
    actors["actor_id"] = (
        actors["pcap"] + "|" + actors["Src IP"].astype(str) + "|" +
        actors["Protocol"].astype(str)
    )
    return actors


#: M0 rule thresholds from train-packet quantiles, not the holdout. Small-packet
#: filters separate scans from floods and benign many-host browsing.
DEFAULT_MIN_PORTS = 20
DEFAULT_MAX_SCAN_HOSTS = 100
DEFAULT_MAX_FWD_PLEN = 100.0
DEFAULT_MAX_PAYLOAD = 100.0
DEFAULT_MIN_DSTS = 50
DEFAULT_MAX_SWEEP_DSTS = 1000
DEFAULT_MAX_SWEEP_PAYLOAD = 50.0


def rule_verdict(actors: pd.DataFrame,
                 min_ports: int = DEFAULT_MIN_PORTS,
                 max_scan_hosts: int = DEFAULT_MAX_SCAN_HOSTS,
                 max_fwd_plen: float = DEFAULT_MAX_FWD_PLEN,
                 max_payload: float = DEFAULT_MAX_PAYLOAD,
                 min_dsts: int = DEFAULT_MIN_DSTS,
                 max_sweep_dsts: int = DEFAULT_MAX_SWEEP_DSTS,
                 max_sweep_payload: float = DEFAULT_MAX_SWEEP_PAYLOAD) -> pd.DataFrame:
    """Return actor rows with a coarse port_scan/sweep rule verdict.

    Both rules require small packets; port scans add bounded host fan-out, while
    sweeps require many destinations on one dominant port.
    """
    out = actors.copy()
    small = ((out["mean_fwd_plen"].fillna(0) < max_fwd_plen) &
             (out["payload_len_mean"].fillna(0) < max_payload))
    port_hit = (
        (out["n_port"] >= min_ports) &
        (out["n_dst"] <= max_scan_hosts) &
        (out["top_port_share"] < 0.5) & small
    )
    sweep_hit = (
        (out["n_dst"] >= min_dsts) &
        (out["n_dst"] <= max_sweep_dsts) &
        (out["top_port_share"] >= 0.8) &
        (out["payload_len_mean"].fillna(0) < max_sweep_payload) &
        (out["mean_fwd_plen"].fillna(0) < max_fwd_plen)
    )
    out["rule_port_scan"] = port_hit
    out["rule_sweep"] = sweep_hit
    out["rule_family"] = np.where(port_hit, "port_scan",
                                  np.where(sweep_hit, "sweep", "none"))
    return out
