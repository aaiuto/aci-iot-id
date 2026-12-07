"""Shared helpers for excluding eval_holdout pcaps from retraining.

The versioned holdout is authoritative for evaluation and training exclusion;
fragments carry the pcap path in _file as the join key.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOLDOUT = ROOT / "artifacts" / "test_inputs" / "eval_holdout.json"


def load_holdout(path=DEFAULT_HOLDOUT) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Holdout manifest not found: {path}. The deployed holdout is "
            f"Datasets/eval_holdout_v2.json; pass --holdout <path> to use a "
            f"different manifest."
        )
    with open(path) as fh:
        return json.load(fh)


def hash_unit(text: str) -> float:
    """Stable [0,1) hash for reproducible pcap-level splits."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16) / float(1 << 64)


def internal_split(holdout: dict, val_fraction: float, seed_label: str) -> set[str]:
    """Pcap-disjoint validation slice from the train side only.

    Shared by early stopping and routing tuning; keeps >=2 pcaps per class so
    rare classes retain a validation signal.
    """
    by_label: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for rel, e in holdout["files"].items():
        if e.get("split") != "train":
            continue
        by_label[e["label"]].append((hash_unit(f"{seed_label}|{rel}"), rel))
    val = set()
    for _label, rows in by_label.items():
        rows.sort()
        n = int(np.floor(len(rows) * val_fraction))
        val.update(rel for _, rel in rows[:max(2, n)])
    return val


def holdout_pcap_set(holdout: dict) -> set[str]:
    return {p for p, e in holdout["files"].items() if e.get("split") == "holdout"}


def train_pcap_set(holdout: dict) -> set[str]:
    return {p for p, e in holdout["files"].items() if e.get("split") == "train"}


def train_entries(holdout: dict) -> list[dict]:
    return [e for e in holdout["files"].values() if e.get("split") == "train"]


def read_rows(pf: pq.ParquetFile, indices: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """Read selected parquet row indices in bounded batches (no full-table load)."""
    wanted = np.sort(np.asarray(indices, dtype=np.int64))
    if not len(wanted):
        return pd.DataFrame(columns=columns)
    parts = []
    offset = ptr = 0
    for batch in pf.iter_batches(batch_size=100_000, columns=columns):
        lo, hi = offset, offset + batch.num_rows
        while ptr < len(wanted) and wanted[ptr] < lo:
            ptr += 1
        end = ptr
        while end < len(wanted) and wanted[end] < hi:
            end += 1
        if end > ptr:
            local = wanted[ptr:end] - lo
            parts.append(batch.take(pa.array(local, type=pa.int64())).to_pandas())
            ptr = end
        offset = hi
        if ptr >= len(wanted):
            break
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def fragment_file_column(path: Path) -> str:
    """Read one small batch to recover the original pcap path stored in _file."""
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=1, columns=["_file"]):
        return str(batch.column(0).to_pandas().iloc[0])
    raise ValueError(f"no rows in {path}")


def label_index_map(pf: pq.ParquetFile, label_col: str = "Label") -> dict[str, np.ndarray]:
    """Map each label to its row indices, reading only the Label column."""
    out: dict[str, list[np.ndarray]] = defaultdict(list)
    offset = 0
    for batch in pf.iter_batches(batch_size=200_000, columns=[label_col]):
        labs = batch.column(0).to_pandas().to_numpy(dtype=object)
        for lab in np.unique(labs):
            out[str(lab)].append(np.flatnonzero(labs == lab) + offset)
        offset += batch.num_rows
    return {k: np.concatenate(v) for k, v in out.items()}


def sample_fragment(path: Path, read_cols: list[str], keep_labels: set[str],
                   per_label_cap: int, rng: np.random.Generator,
                   label_col: str = "Label") -> pd.DataFrame:
    """Bounded-memory per-label sample of one pcap fragment.

    Pass 1 collects Label row indices; pass 2 reads only those rows' features,
    keeping memory flat on multi-million-flow captures.
    """
    pf = pq.ParquetFile(path)
    idx = label_index_map(pf, label_col)
    chosen: list[np.ndarray] = []
    for lab in sorted(keep_labels):
        ii = idx.get(lab)
        if ii is None or not len(ii):
            continue
        if per_label_cap and len(ii) > per_label_cap:
            ii = rng.choice(ii, size=per_label_cap, replace=False)
        chosen.append(ii)
    if not chosen:
        return pd.DataFrame(columns=read_cols)
    all_idx = np.sort(np.concatenate(chosen))
    return read_rows(pf, all_idx, read_cols)
