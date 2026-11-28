"""Sliding-window token builder with cardinality, distributional, and payload dims.

Train and inference share these functions; input rows may carry payload features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_prep.payload_features import FLOW_PAYLOAD_COLS

DEFAULT_WINDOW_S = 5.0
DEFAULT_N_BUCKETS = 64

SRC = "Src IP"
DST = "Dst IP"
PORT = "Dst Port"
TS = "_ts"
LABEL = "Label"

_US_TO_S = {"Flow Duration", "Flow IAT Mean"}
_RATE_CAP = 3.4e8

_RICH_COLS = {
    "Flow Duration":         ["w_dur_mean", "w_dur_max", "w_dur_std"],
    "Flow IAT Mean":         ["w_iat_mean", "w_iat_max", "w_iat_std"],
    "Flow Bytes/s":          ["w_bytes_s_mean", "w_bytes_s_max", "w_bytes_s_std"],
    "Total Fwd Packet":      ["w_fwd_pk_mean", "w_fwd_pk_max", "w_fwd_pk_std"],
    "Total Bwd packets":     ["w_bwd_pk_mean", "w_bwd_pk_max", "w_bwd_pk_std"],
    "Fwd Packet Length Mean": ["w_fwd_plen_mean", "w_fwd_plen_max", "w_fwd_plen_std"],
    "Bwd Packet Length Mean": ["w_bwd_plen_mean", "w_bwd_plen_max", "w_bwd_plen_std"],
}

_DIR_COLS = {
    ("Total Fwd Packet", "Total Bwd packets"): "w_dir_pkt",
    ("Total Length of Fwd Packet", "Total Length of Bwd Packet"): "w_dir_byte",
}

_PROTO_CLASSES = [("TCP", 6), ("UDP", 17), ("ICMP", 1)]

# Per-flow payload stats aggregated per window (mean over each flow's packets).
_PAYLOAD_RICH_COLS = {
    "payload_len_mean":  ["w_plen_mean", "w_plen_max", "w_plen_std"],
    "entropy_mean":      ["w_pent_mean", "w_pent_max", "w_pent_std"],
    "repeated_byte_ratio_mean": ["w_prept_mean", "w_prept_max", "w_prept_std"],
    "ascii_ratio_mean":  ["w_pascii_mean", "w_pascii_max", "w_pascii_std"],
}

# Protocol signature fractions (per-flow) → window-level mean
_PROTO_SIG_COLS = [
    "http_frac", "https_frac", "dns_frac",
    "ssh_frac", "telnet_frac", "smtp_frac", "irc_frac",
]

def _as_seconds(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with a numeric _ts (epoch seconds) column."""
    if TS in df.columns and pd.api.types.is_numeric_dtype(df[TS]):
        return df
    if "Timestamp" in df.columns:
        t = pd.to_datetime(df["Timestamp"], format="mixed", errors="coerce")
        if t.isna().all():
            raise ValueError("Timestamp column is present but fully unparseable")
        out = df.copy()
        out[TS] = (t.astype("int64") // 10**9).where(t.notna(), np.nan)
        return out
    raise ValueError(f"need a numeric '{TS}' or a parseable 'Timestamp' column")


BUCKET_PLEN = "b_plen"        # mean payload length in bucket (bytes)
BUCKET_PENT = "b_pent"        # mean payload entropy in bucket (bits/byte)
BUCKET_PREPT = "b_prept"      # mean repeated-byte ratio in bucket (0..1)
BUCKET_PUNIF = "b_punif"      # payload uniformity in bucket (0..1)
BUCKET_HTTP = "b_http"        # HTTP signature fraction in bucket
BUCKET_DNS = "b_dns"          # DNS signature fraction in bucket

BUCKET_DIMS = [
    "b_flows", "b_ddst", "b_dport",
    "b_dur", "b_iat", "b_bytes_s",
    "b_fwd_pk", "b_bwd_pk", "b_fwd_plen", "b_bwd_plen",
    "b_dir_pkt", "b_dir_byte",
    "b_tcp", "b_udp", "b_icmp",
    BUCKET_PLEN, BUCKET_PENT, BUCKET_PREPT, BUCKET_PUNIF,
    BUCKET_HTTP, BUCKET_DNS,
]

# Heavy-tailed dims get log1p in the RNN.
BUCKET_LOG = {
    "b_flows", "b_ddst", "b_dport",
    "b_dur", "b_iat", "b_bytes_s",
    "b_fwd_pk", "b_bwd_pk", "b_fwd_plen", "b_bwd_plen",
    BUCKET_PLEN,
}

BUCKET_CAP = {
    "b_dur": 60.0, "b_iat": 60.0, "b_bytes_s": 3.4e8,
    "b_fwd_pk": 1e6, "b_bwd_pk": 1e6,
    "b_fwd_plen": 1e6, "b_bwd_plen": 1e6,
    "b_flows": 1e6, "b_ddst": 1e6, "b_dport": 1e6,
    BUCKET_PLEN: 1e6,
}


def window_tokens(df: pd.DataFrame, window_s: float = DEFAULT_WINDOW_S,
                  key: str = SRC, n_buckets: int = DEFAULT_N_BUCKETS) -> pd.DataFrame:
    """Emit one row per flow with its trailing window as an ordered token sequence.

    Returns a ``tok`` column (n_buckets × len(BUCKET_DIMS) float32, zero-padded)
    plus Label/_key/_ts.
    """
    df = _as_seconds(df)
    n_tokens = n_buckets
    out = []
    for _, host in df.groupby(key, sort=False):
        host = host.sort_values(TS).reset_index(drop=True)
        ts = host[TS].to_numpy(dtype=np.float64)
        lo = ts - window_s
        dst_arr = host[DST].to_numpy() if DST in host.columns else None
        port_arr = host[PORT].to_numpy() if PORT in host.columns else None

        def _prep_col_arr(vals: pd.Series, colname: str) -> np.ndarray:
            v = vals.to_numpy(dtype=np.float64)
            if colname in _US_TO_S:
                v = v / 1e6
            elif colname == "Flow Bytes/s":
                v = np.nan_to_num(v, posinf=_RATE_CAP, neginf=0.0)
                v = np.clip(v, 0.0, _RATE_CAP)
            else:
                v = np.nan_to_num(v, posinf=0.0, neginf=0.0)
            return v

        def _mean_col(c: str) -> np.ndarray | None:
            if c not in host.columns:
                return None
            return _prep_col_arr(host[c].fillna(0.0), c)

        m_dur = _mean_col("Flow Duration")
        m_iat = _mean_col("Flow IAT Mean")
        m_byt = _mean_col("Flow Bytes/s")
        m_fpk = _mean_col("Total Fwd Packet")
        m_bpk = _mean_col("Total Bwd packets")
        m_fpl = _mean_col("Fwd Packet Length Mean")
        m_bpl = _mean_col("Bwd Packet Length Mean")
        tfp = host["Total Fwd Packet"].fillna(0).to_numpy(float) if "Total Fwd Packet" in host.columns else None
        tbp = host["Total Bwd packets"].fillna(0).to_numpy(float) if "Total Bwd packets" in host.columns else None
        tlfp = host["Total Length of Fwd Packet"].fillna(0).to_numpy(float) if "Total Length of Fwd Packet" in host.columns else None
        tlbp = host["Total Length of Bwd Packet"].fillna(0).to_numpy(float) if "Total Length of Bwd Packet" in host.columns else None
        proto = host["Protocol"].fillna(0).astype(int).to_numpy() if "Protocol" in host.columns else None

        m_plen = _mean_col("payload_len_mean")
        m_pent = _mean_col("entropy_mean")
        m_prept = _mean_col("repeated_byte_ratio_mean")
        m_http = _mean_col("http_frac")
        m_dns = _mean_col("dns_frac")

        dim_idx = {d: j for j, d in enumerate(BUCKET_DIMS)}

        for i in range(len(host)):
            idx = np.where((ts > lo[i]) & (ts <= ts[i]))[0]
            tok = np.zeros((n_tokens, len(BUCKET_DIMS)), dtype=np.float32)
            if idx.size:
                wspan = ts[i] - lo[i]
                if wspan <= 0:
                    bi = np.zeros(idx.size, dtype=np.int64)
                else:
                    fr = (ts[idx] - lo[i]) / wspan
                    bi = np.minimum((fr * n_buckets).astype(np.int64), n_tokens - 1)
                for b in range(n_tokens):
                    inb = idx[bi == b]
                    if inb.size == 0:
                        continue
                    tok[b, dim_idx["b_flows"]] = inb.size
                    tok[b, dim_idx["b_ddst"]] = (pd.Series(dst_arr[inb]).nunique() if dst_arr is not None else 0.0)
                    tok[b, dim_idx["b_dport"]] = (pd.Series(port_arr[inb]).nunique() if port_arr is not None else 0.0)
                    for dim, arr in (("b_dur", m_dur), ("b_iat", m_iat),
                                     ("b_bytes_s", m_byt), ("b_fwd_pk", m_fpk),
                                     ("b_bwd_pk", m_bpk), ("b_fwd_plen", m_fpl),
                                     ("b_bwd_plen", m_bpl)):
                        if arr is not None:
                            tok[b, dim_idx[dim]] = np.nanmean(arr[inb])
                    tf = tfp[inb].sum() if tfp is not None else 0.0
                    tb = tbp[inb].sum() if tbp is not None else 0.0
                    tot = tf + tb
                    tok[b, dim_idx["b_dir_pkt"]] = (tf / tot) if tot > 0 else 0.5
                    lf = tlfp[inb].sum() if tlfp is not None else 0.0
                    lb = tlbp[inb].sum() if tlbp is not None else 0.0
                    totl = lf + lb
                    tok[b, dim_idx["b_dir_byte"]] = 1.0 if totl == 0 else (lf / totl)
                    if proto is not None:
                        p = proto[inb]
                        tok[b, dim_idx["b_tcp"]] = (p == 6).mean()
                        tok[b, dim_idx["b_udp"]] = (p == 17).mean()
                        tok[b, dim_idx["b_icmp"]] = (p == 1).mean()
                    if m_plen is not None:
                        tok[b, dim_idx[BUCKET_PLEN]] = np.nanmean(m_plen[inb])
                    if m_pent is not None:
                        tok[b, dim_idx[BUCKET_PENT]] = np.nanmean(m_pent[inb])
                    if m_prept is not None:
                        tok[b, dim_idx[BUCKET_PREPT]] = np.nanmean(m_prept[inb])
                    # Payload uniformity: fraction of flows in bucket with same plen
                    if m_plen is not None and inb.size > 1:
                        plen_r = np.round(m_plen[inb])
                        counts = pd.Series(plen_r).value_counts()
                        tok[b, dim_idx[BUCKET_PUNIF]] = float(counts.iloc[0] / inb.size) if len(counts) else 0.0
                    elif m_plen is not None:
                        tok[b, dim_idx[BUCKET_PUNIF]] = 1.0  # single flow = trivially uniform
                    if m_http is not None:
                        tok[b, dim_idx[BUCKET_HTTP]] = np.nanmean(m_http[inb])
                    if m_dns is not None:
                        tok[b, dim_idx[BUCKET_DNS]] = np.nanmean(m_dns[inb])
            cur = host.iloc[i]
            row = {"tok": tok}
            if LABEL in host.columns:
                row[LABEL] = cur[LABEL]
            elif "label" in host.columns:
                row["Label"] = cur["label"]
            row["_key"] = cur[key]
            row["_ts"] = ts[i]
            out.append(row)
    return pd.DataFrame(out).reset_index(drop=True)
