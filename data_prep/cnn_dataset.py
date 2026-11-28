"""Dataset adapter that combines CSV features with raw payload byte sequences.

This module provides a PyTorch Dataset that loads:
  1. Preprocessed numeric + categorical features from a CSV (like CSVDataset)
  2. Raw packet payloads from the ACI-IoT Payload CSV, converted to byte tensors

The payload bytes are aggregated per flow (5-tuple), padded/truncated to a
fixed length, and returned alongside the tabular features so a combined
CNN + MLP model can train end-to-end.

Usage:
    from cnn_dataset import CNNPayloadDataset, build_payload_dict
    payload_dict = build_payload_dict("Datasets/ACI-IoT/ACI-IoT-2023-Payload.csv")
    ds = CNNPayloadDataset(df, payload_dict, numeric_cols, cat_cols,
                           label_col, ip_cols, seq_len=512)
    # Returns: (numeric_x, cat_indices, label, ips, payload_tensor)
    # payload_tensor: (seq_len,) byte values, padded with zeros
"""

import os
import multiprocessing as _mp

import torch
from pathlib import Path
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd


def _hex_to_bytes(hex_str: str) -> bytes:
    """Decode a hex payload string to raw bytes.

    Returns empty bytes for invalid / missing input.
    """
    if not hex_str or len(hex_str) < 2:
        return b""
    try:
        return bytes.fromhex(hex_str)
    except ValueError:
        return b""



def bytes_to_tensor(raw, seq_len: int) -> torch.Tensor:
    """Convert a raw payload byte string to a zero-padded (seq_len,) uint8 tensor.

    Same contract as _aggregate_one_flow (first seq_len bytes, zero-padded),
    used when the corpus persists raw payloads in the _payload_bytes column.
    """
    if raw is None:
        return torch.zeros(seq_len, dtype=torch.uint8)
    b = bytes(raw)[:seq_len]
    if len(b) < seq_len:
        b = b + b"\x00" * (seq_len - len(b))
    return torch.tensor(list(b), dtype=torch.uint8)


# Mapping from the payload CSV's string protocol_m to the integer protocol
# used in the ACI-IoT CSV's Flow ID format.
_PROTOCOL_MAP = {
    "tcp": 6,
    "udp": 17,
    "icmp": 1,
    "other": 0,
}


def _construct_flow_ids(df: pd.DataFrame) -> pd.Series:
    """Vectorised construction of 5-tuple flow IDs.

    Format: srcip-dstip-sport-dsport-protocol
    e.g. 192.168.1.7-54.230.163.60-33344-443-6

    The payload CSV stores the protocol as a string (protocol_m); this maps it
    to the integer protocol used in the main CSV's Flow ID.
    """
    protocol_int = df["protocol_m"].astype(str).str.lower().map(_PROTOCOL_MAP).fillna(0).astype(int)
    return (
        df["srcip"].astype(str) + "-" +
        df["dstip"].astype(str) + "-" +
        df["sport"].astype(str) + "-" +
        df["dsport"].astype(str) + "-" +
        protocol_int.astype(str)
    )


def _aggregate_one_flow(payload_series: pd.Series, seq_len: int) -> torch.Tensor:
    """Decode + concatenate one flow's hex payloads into a (seq_len,) tensor.

    Truncates to ``seq_len`` bytes *during* accumulation (not after), so
    high-packet flows (flood attacks with tens of thousands of packets) cost
    O(seq_len) instead of O(total_flow_len), and the bytes buffer never grows
    past ~seq_len. Packets are concatenated in original (temporal) order.
    """
    parts = []
    acc = 0
    for hex_str in payload_series.dropna().astype(str):
        b = _hex_to_bytes(hex_str)
        if not b:
            continue
        parts.append(b)
        acc += len(b)
        if acc >= seq_len:
            break
    all_bytes = b"".join(parts)
    if len(all_bytes) < seq_len:
        all_bytes = all_bytes + b"\x00" * (seq_len - len(all_bytes))
    return torch.tensor(list(all_bytes[:seq_len]), dtype=torch.uint8)


# Module-level state shared with forked aggregation workers via copy-on-write.
# Populated in the parent *before* the Pool is created so children inherit it
# without the large payload DataFrame being pickled across process boundaries.
_SHARED = {"df": None, "col": "payload", "seq_len": 512}


def _agg_probe() -> int:
    """Trivial task used to verify a forked worker can run without hanging."""
    return 1


def _agg_worker(flow_ids):
    """Aggregate a subset of flows (read from the COW-shared DataFrame).

    Runs inside a forked child. Only the ``flow_ids`` list is pickled in and
    the per-flow tensor dict is pickled out; the payload bytes themselves are
    inherited from the parent via copy-on-write.
    """
    df = _SHARED["df"]
    col = _SHARED["col"]
    seq_len = _SHARED["seq_len"]
    sub = df[df["flow_id"].isin(flow_ids)]
    out = {}
    for flow_id, group in sub.groupby("flow_id", sort=False):
        out[flow_id] = _aggregate_one_flow(group[col], seq_len)
    return out


def _aggregate_payload_to_flow_serial(
    payload_df: pd.DataFrame,
    payload_col: str,
    seq_len: int,
) -> dict:
    """Single-process fallback used when forking is unavailable or unsafe."""
    flow_payloads = {}
    for flow_id, group in payload_df.groupby("flow_id"):
        flow_payloads[flow_id] = _aggregate_one_flow(group[payload_col], seq_len)
    return flow_payloads


def _aggregate_payload_to_flow_parallel(
    payload_df: pd.DataFrame,
    payload_col: str,
    seq_len: int,
    n_jobs: int,
) -> dict:
    """Aggregate payloads across processes using a ``fork`` context.

    Forking lets every worker see ``_SHARED["df"]`` (the 5.2G payload frame)
    without re-pickling it. Flow IDs are split evenly across workers. A short
    probe first confirms the fork works in this (torch-imported) process; on
    any failure we fall back to the serial path rather than hanging.
    """
    flow_id_lists = [
        list(group)
        for _, group in zip(
            range(n_jobs),
            np.array_split(payload_df["flow_id"].unique(), n_jobs),
        )
    ]

    _SHARED["df"] = payload_df
    _SHARED["col"] = payload_col
    _SHARED["seq_len"] = seq_len

    try:
        ctx = _mp.get_context("fork")
    except ValueError:
        return _aggregate_payload_to_flow_serial(payload_df, payload_col, seq_len)

    pool = ctx.Pool(processes=n_jobs)
    try:
        # Probe: catch a fork-in-multithreaded-process deadlock early.
        if pool.apply_async(_agg_probe).get(timeout=8) != 1:
            raise RuntimeError("fork probe failed")
        results = pool.map(_agg_worker, flow_id_lists)
    except Exception as exc:  # noqa: BLE001 - fall back to serial on any failure
        pool.terminate()
        pool.join()
        print(f"  [cnn_dataset] parallel aggregation failed ({exc!r}); "
              f"falling back to serial")
        return _aggregate_payload_to_flow_serial(payload_df, payload_col, seq_len)
    finally:
        if pool._state != "Terminated":
            pool.close()
            pool.join()

    flow_payloads = {}
    for partial in results:
        flow_payloads.update(partial)
    return flow_payloads


def _aggregate_payload_to_flow(
    payload_df: pd.DataFrame,
    payload_col: str = "payload",
    seq_len: int = 512,
    n_jobs: int = None,
) -> dict:
    """Aggregate raw packet payloads per flow into a single byte tensor.

    Constructs flow IDs from the 5-tuple columns (srcip, dstip, sport, dsport,
    protocol_m) matching the ACI-IoT CSV's Flow ID format. Aggregates in
    parallel across processes (see ``_aggregate_payload_to_flow_parallel``),
    falling back to a single process when multiprocessing is unavailable.

    Parameters
    ----------
    payload_df : pd.DataFrame
        Raw payload CSV with srcip/dstip/sport/dsport/protocol_m columns.
    payload_col : str
        Column name for the hex-encoded payload.
    seq_len : int
        Fixed output length for padding/truncation.
    n_jobs : int, optional
        Worker process count. Defaults to 1 (serial), which is fastest for this
        workload: after the O(seq_len) early-truncation fix the per-flow cost is
        small, so fork + copy-on-write + pickle overhead makes parallel slower
        (measured 8.7s parallel vs 6.5s serial on an 18-core machine). Pass an
        int > 1 to opt into multi-process aggregation on hardware where it wins.

    Returns
    -------
    dict
        Mapping flow_id -> torch.Tensor of shape (seq_len,) with values in [0, 255].
    """
    # Vectorised flow_id construction
    payload_df = payload_df.copy()
    payload_df["flow_id"] = _construct_flow_ids(payload_df)

    if n_jobs is None:
        n_jobs = 1

    if n_jobs <= 1 or len(payload_df) < 10_000:
        return _aggregate_payload_to_flow_serial(payload_df, payload_col, seq_len)
    return _aggregate_payload_to_flow_parallel(
        payload_df, payload_col, seq_len, n_jobs
    )


class CNNPayloadDataset(Dataset):
    """Dataset combining tabular features with raw payload byte sequences.

    Inherits from CSVDataset's structure but adds a payload tensor per sample.
    Payloads are pre-loaded into a dict for fast random access.

    Parameters
    ----------
    dataframe : pd.DataFrame
        Preprocessed flow data (same format as CSVDataset expects).
    payload_dict : dict
        Mapping flow_id -> torch.Tensor of byte values.
    numeric_cols : list[str]
        Numeric feature column names.
    cat_cols : list[str]
        Categorical column names.
    label_col : str
        Target column name.
    ip_cols : list[str]
        IP columns (returned but not fed to the model).
    seq_len : int
        Expected byte-sequence length (must match payload_dict).
    scaler : StandardScaler, optional
        Pre-fitted scaler for numeric features.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        payload_dict: dict,
        numeric_cols: list,
        cat_cols: list,
        label_col: str,
        ip_cols: list = None,
        seq_len: int = 512,
        scaler: StandardScaler = None,
    ):
        self.dataframe = dataframe.reset_index(drop=True)
        self.numeric_cols = numeric_cols
        self.cat_cols = cat_cols
        self.label_col = label_col
        self.ip_cols = ip_cols or ["Src IP", "Dst IP"]
        self.seq_len = seq_len
        self.payload_dict = payload_dict
        self.scaler = scaler

        # Standardise numeric features
        if self.scaler is None:
            self.scaler = StandardScaler()
            self.numeric_cols_df = pd.DataFrame(
                self.scaler.fit_transform(self.dataframe[self.numeric_cols]),
                columns=numeric_cols,
                index=self.dataframe.index,
            )
        else:
            self.numeric_cols_df = pd.DataFrame(
                self.scaler.transform(self.dataframe[self.numeric_cols]),
                columns=numeric_cols,
                index=self.dataframe.index,
            )

        self.cat_data = self.dataframe[self.cat_cols].values
        self.labels = self.dataframe[self.label_col].values
        self.ip_data = self.dataframe[self.ip_cols].values

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, idx: int):
        numeric_features = torch.tensor(
            self.numeric_cols_df.iloc[idx].to_numpy(),
            dtype=torch.float32,
        )

        cat_features = {}
        for i, col in enumerate(self.cat_cols):
            cat_features[col] = torch.tensor(
                self.cat_data[idx, i], dtype=torch.long
            )

        label = torch.tensor(self.labels[idx], dtype=torch.long)

        ips = {}
        for i, col in enumerate(self.ip_cols):
            ips[col] = self.ip_data[idx, i]

        # Get payload bytes for this flow
        # The "Flow ID" column is kept during preprocessing so it can be
        # matched against the payload_dict built from the raw payload CSV.
        flow_id = self.dataframe.iloc[idx].get("Flow ID", None)
        if flow_id is None:
            # Fallback: construct from raw IP/port/protocol columns
            row = self.dataframe.iloc[idx]
            flow_id = (
                f"{row['Src IP']}-{row['Dst IP']}-"
                f"{row['Src Port']}-{row['Dst Port']}-{row['Protocol']}"
            )
        payload = self.payload_dict.get(flow_id, None)
        if payload is None:
            # Fallback: all-zero tensor (flow had no payload data)
            payload = torch.zeros(self.seq_len, dtype=torch.uint8)

        return numeric_features, cat_features, label, ips, payload


def build_payload_dict(
    payload_csv_path: str,
    flow_ids: list = None,
    seq_len: int = 512,
    sample_nrows: int = None,
    n_jobs: int = None,
) -> dict:
    """Build a flow_id -> byte_tensor mapping from the ACI-IoT Payload CSV.

    This is a convenience function that loads the payload CSV, aggregates
    per flow, and returns a dict suitable for CNNPayloadDataset.

    Parameters
    ----------
    payload_csv_path : str
        Path to ACI-IoT-2023-Payload.csv.
    flow_ids : list, optional
        If provided, only load payloads for these flow IDs.
    seq_len : int
        Fixed byte-sequence length.
    sample_nrows : int, optional
        Limit rows read (for quick prototyping).
    n_jobs : int, optional
        Worker process count for aggregation. Defaults to 1 (serial, fastest
        for this workload). Pass an int > 1 to opt into multi-process aggregation.

    Returns
    -------
    dict
        Mapping flow_id -> torch.Tensor (seq_len,).
    """
    payload_df = pd.read_csv(payload_csv_path)
    if sample_nrows:
        payload_df = payload_df.head(sample_nrows)
    if flow_ids:
        payload_df = payload_df.copy()
        payload_df["flow_id"] = _construct_flow_ids(payload_df)
        payload_df = payload_df[payload_df["flow_id"].isin(flow_ids)]

    return _aggregate_payload_to_flow(payload_df, seq_len=seq_len, n_jobs=n_jobs)
