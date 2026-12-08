#!/usr/bin/env python3
"""13-class dst-keyed CNN window trainer — the CNN counterpart of the retired
RNN mirror trainer (removed; see git history).

Identical data loading, host split, token building and class weighting as the
deployed trainer; the GRU is replaced by the CNN-augmented variant
(data_prep/window_mirror_cnn.py), which additionally encodes the raw payload
bytes of the flow anchoring each window. Payloads come from the _payload_bytes
column when the corpus persists them (payload-bearing fragments), otherwise
from the ACI-IoT payload CSV joined by 5-tuple flow ID (same source/join as the
per-flow CNN trainers); flows without payload data train on an all-zero
payload tensor.

Writes only under --out / --results-out; the deployed mirror is never touched.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from data_prep.heldout_sampling import (  # noqa: E402
    fragment_file_column, holdout_pcap_set, load_holdout, sample_fragment,
)
from data_prep.window_mirror_cnn import CNNWindowRNNMirror  # noqa: E402
from data_prep.window_mirror import (  # noqa: E402
    window_tokens_mirror, BUCKET_DIMS_MIRROR, _SRC_PORT,
)
from data_prep.windowing_expanded import (  # noqa: E402
    DST, DEFAULT_WINDOW_S, DEFAULT_N_BUCKETS,
)
from data_prep.routing import MAX_WINDOW_FLOWS  # noqa: E402
from data_prep.train_window_pcap import FRAG_COLS, DATA, ARTIFACTS, FRAG_ROOT  # noqa: E402
from data_prep.cnn_dataset import build_payload_dict, bytes_to_tensor  # noqa: E402
from repro import host_split, run_metadata  # noqa: E402
from taxonomy import CARDINALITY_CLASSES, TAXONOMY_13  # noqa: E402

FRAG_COLS_MIRROR = list(dict.fromkeys(FRAG_COLS + [_SRC_PORT]))
DEFAULT_OUT = DATA / "window_pcap_model_dst_cnn.pth"
DEFAULT_RESULTS = DATA / "outputs" / "window_mirror_cnn_results.json"
DEFAULT_PAYLOAD_CSV = DATA / "ACI-IoT" / "ACI-IoT-2023-Payload.csv"


def load_holdout_excluded(frag_root: Path, excluded: set[str], per_class: int,
                          flood_per_class: int, per_pcap: int, seed: int) -> pd.DataFrame:
    """Bounded-memory, density-preserving balanced sample from train pcaps."""
    rng = np.random.default_rng(seed)
    budget = {c: (flood_per_class if c in CARDINALITY_CLASSES else per_class)
              for c in TAXONOMY_13}
    buffers = defaultdict(list)
    totals = defaultdict(int)
    files = sorted(frag_root.glob("*/*.parquet"))
    print(f"[mirror-cnn] {len(files)} fragments, {len(excluded)} holdout pcaps excluded")
    for n_file, path in enumerate(files, 1):
        rel = fragment_file_column(path)
        if rel in excluded:
            continue
        try:
            have = set(pq.read_schema(path).names)
        except Exception:
            continue
        # Payload-bearing fragments persist raw payloads per flow in a binary
        # _payload_bytes column (temporal order, truncated at build time).
        cols = [c for c in FRAG_COLS_MIRROR + ["_file"] if c in have]
        if "_payload_bytes" in have:
            cols.append("_payload_bytes")
        if "Label" not in cols or "_t0" not in cols:
            continue
        part = sample_fragment(path, cols, set(TAXONOMY_13), per_pcap, rng)
        if part.empty:
            continue
        for label, grp in part.groupby("Label"):
            label = str(label)
            if label not in budget:
                continue
            cap = budget[label]
            buffers[label].append(grp.drop(columns=["_file"], errors="ignore"))
            totals[label] += len(grp)
            if totals[label] > cap * 2:
                merged = pd.concat(buffers[label], ignore_index=True)
                pick = rng.choice(len(merged), size=cap, replace=False)
                buffers[label] = [merged.iloc[pick].reset_index(drop=True)]
                totals[label] = cap
        if n_file % 500 == 0:
            print(f"  fragments {n_file}/{len(files)}", flush=True)

    parts = []
    for c in TAXONOMY_13:
        if not buffers[c]:
            print(f"  {c:<22} 0 flows")
            continue
        df = pd.concat(buffers[c], ignore_index=True)
        if len(df) > budget[c]:
            pick = rng.choice(len(df), size=budget[c], replace=False)
            df = df.iloc[pick].reset_index(drop=True)
        print(f"  {c:<22} {len(df):>8,} flows")
        parts.append(df)
    if not parts:
        raise RuntimeError("empty training sample")
    return pd.concat(parts, ignore_index=True)


def _flow_ids(df: pd.DataFrame) -> np.ndarray:
    def _s(col):
        return df[col].astype(str).fillna("<NA>")
    return (_s("Src IP") + "-" + _s("Dst IP") + "-"
            + _s("Src Port") + "-" + _s("Dst Port") + "-"
            + _s("Protocol")).to_numpy()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frag-root", default=str(FRAG_ROOT))
    ap.add_argument("--holdout", default=str(DATA / "eval_holdout_v2.json"))
    ap.add_argument("--payload-csv", default=str(DEFAULT_PAYLOAD_CSV))
    ap.add_argument("--sample-packets", type=int, default=0,
                    help="If >0, only process the first N payload packets")
    ap.add_argument("--per-class", type=int, default=10_000)
    ap.add_argument("--flood-per-class", type=int, default=15_000)
    ap.add_argument("--per-pcap-cap", type=int, default=2_000)
    ap.add_argument("--window", type=float, default=DEFAULT_WINDOW_S)
    ap.add_argument("--buckets", type=int, default=DEFAULT_N_BUCKETS)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=1,
                    help="GRU layer count (default 1; matches the deployed mirror)")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--head-dropout", type=float, default=0.0,
                    help="dropout on the fused GRU+CNN embedding (makes dropout real at n_layers=1)")
    ap.add_argument("--lr-schedule", choices=["none", "cosine"], default="none",
                    help="cosine anneals LR over the run (eta_min = 0.1x base)")
    ap.add_argument("--val-fraction", type=float, default=0.0,
                    help="if >0, hold out a pcap-disjoint slice of the train side "
                         "for early stopping (same protocol as the per-flow trainer)")
    ap.add_argument("--patience", type=int, default=5,
                    help="early-stop patience on the val-side macro13")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cnn-input-len", type=int, default=512)
    ap.add_argument("--cnn-embedding-dim", type=int, default=64)
    ap.add_argument("--cnn-channels", type=str, default="32,64")
    ap.add_argument("--cnn-kernel-sizes", type=str, default="8,5")
    ap.add_argument("--cnn-strides", type=str, default="2,1")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--results-out", default=str(DEFAULT_RESULTS))
    a = ap.parse_args()

    cnn_channels = [int(x) for x in a.cnn_channels.split(",")]
    cnn_kernel_sizes = [int(x) for x in a.cnn_kernel_sizes.split(",")]
    cnn_strides = [int(x) for x in a.cnn_strides.split(",")]

    holdout = load_holdout(a.holdout)
    excluded = holdout_pcap_set(holdout)
    t0 = time.time()
    df = load_holdout_excluded(Path(a.frag_root), excluded, a.per_class,
                               a.flood_per_class, a.per_pcap_cap, a.seed)
    df = df.copy()
    df["_ts"] = df["_t0"]
    df = df.dropna(subset=["_ts", "Src IP", DST]).reset_index(drop=True)
    print(f"[mirror-cnn] sampled {len(df):,} flows ({time.time() - t0:.0f}s)")

    # Payloads: prefer the persisted _payload_bytes column (payload-bearing
    # fragments); fall back to the ACI-IoT payload CSV joined by 5-tuple flow
    # ID (same source/join as the per-flow CNN trainers).
    df["_flow_id"] = _flow_ids(df)
    flow_ids = np.unique(df["_flow_id"])
    print(f"[mirror-cnn] unique flow IDs: {len(flow_ids):,}")
    if "_payload_bytes" in df.columns:
        payload_dict = {}
        for fid, raw in zip(df["_flow_id"].to_numpy(),
                            df["_payload_bytes"].to_numpy()):
            if not raw:
                continue
            payload_dict[fid] = bytes_to_tensor(bytes(raw), a.cnn_input_len)
        print(f"[mirror-cnn] loaded {len(payload_dict):,} payload flow(s) "
              f"from the _payload_bytes column (max seq_len={a.cnn_input_len})")
        df = df.drop(columns=["_payload_bytes"])
    else:
        sample_nrows = a.sample_packets if a.sample_packets > 0 else None
        payload_dict = build_payload_dict(
            a.payload_csv, flow_ids=list(flow_ids), seq_len=a.cnn_input_len,
            sample_nrows=sample_nrows,
        )
        print(f"[mirror-cnn] loaded {len(payload_dict):,} payload flow(s) "
              f"(max seq_len={a.cnn_input_len})")

    payloads = np.zeros((len(df), a.cnn_input_len), dtype=np.uint8)
    n_hits = 0
    for i, fid in enumerate(df["_flow_id"]):
        p = payload_dict.get(fid)
        if p is not None:
            payloads[i] = p.numpy()
            n_hits += 1
    print(f"[mirror-cnn] payload coverage: {n_hits:,}/{len(df):,} "
          f"({100 * n_hits / max(1, len(df)):.1f}%)")
    if not payload_dict:
        print("[mirror-cnn] WARNING: no payloads loaded — CNN branch gets zeros")

    df["_payload"] = list(payloads)
    tr, te = host_split(df, DST, 0.8, a.seed)
    print(f"[mirror-cnn] train {len(tr):,} ({tr[DST].nunique():,} dsts) | "
          f"test {len(te):,} ({te[DST].nunique():,} dsts)")

    val_side = None
    tr_main = tr
    if a.val_fraction > 0:
        tr_main, val_side = host_split(tr, DST, 1.0 - a.val_fraction, a.seed + 1)
        print(f"[mirror-cnn] train-side val: {len(val_side):,} flows "
              f"({val_side[DST].nunique():,} dsts) | train {len(tr_main):,} "
              f"({tr_main[DST].nunique():,} dsts)")

    t0 = time.time()
    tr_tok = window_tokens_mirror(tr_main, window_s=a.window, n_buckets=a.buckets,
                                  key=DST, max_window_flows=MAX_WINDOW_FLOWS,
                                  passthrough=["_payload"])
    te_tok = window_tokens_mirror(te, window_s=a.window, n_buckets=a.buckets,
                                  key=DST, max_window_flows=MAX_WINDOW_FLOWS,
                                  passthrough=["_payload"])
    val_tok = None
    if val_side is not None:
        val_tok = window_tokens_mirror(val_side, window_s=a.window, n_buckets=a.buckets,
                                       key=DST, max_window_flows=MAX_WINDOW_FLOWS,
                                       passthrough=["_payload"])
    print(f"[mirror-cnn] tokenized train {len(tr_tok):,} / test {len(te_tok):,} "
          f"({time.time() - t0:.0f}s)")

    clf = CNNWindowRNNMirror(
        class_names=TAXONOMY_13, hidden=a.hidden, n_layers=a.n_layers,
        n_buckets=a.buckets, dropout=a.dropout, cnn_input_len=a.cnn_input_len,
        cnn_embedding_dim=a.cnn_embedding_dim,
        cnn_channels=cnn_channels, cnn_kernel_sizes=cnn_kernel_sizes,
        cnn_strides=cnn_strides, seed=a.seed,
        head_dropout=a.head_dropout,
    )
    t0 = time.time()
    clf.fit(tr_tok, tr_tok["Label"], epochs=a.epochs, verbose=True,
            val_df=val_tok, val_y=(val_tok["Label"] if val_tok is not None else None),
            patience=(a.patience if val_tok is not None else None),
            lr_schedule=a.lr_schedule)
    print(f"[mirror-cnn] trained in {time.time() - t0:.0f}s")

    probs = clf.predict_proba(te_tok)
    pred = [clf.class_names[i] for i in probs.argmax(1)]
    true = te_tok["Label"].astype(str).to_numpy()
    acc = float(np.mean(np.array(pred) == true))
    per_class = {}
    for c in TAXONOMY_13:
        t = true == c
        p = np.array(pred) == c
        tp = int((t & p).sum())
        pr = tp / int(p.sum()) if p.sum() else 0.0
        rc = tp / int(t.sum()) if t.sum() else 0.0
        per_class[c] = {"precision": round(pr, 4), "recall": round(rc, 4),
                        "f1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0,
                        "support": int(t.sum())}
        print(f"  {c:<22} F1={per_class[c]['f1']:.3f} n={int(t.sum()):,}")

    clf.save(a.out)
    result = {
        "version": 13,
        "holdout": (str(Path(a.holdout).resolve().relative_to(ROOT.resolve()))
               if Path(a.holdout).resolve().is_relative_to(ROOT.resolve())
               else str(a.holdout)),
        "excluded_pcaps": len(excluded),
        "config": {"per_class": a.per_class, "flood_per_class": a.flood_per_class,
                   "per_pcap_cap": a.per_pcap_cap, "window_s": a.window,
                   "n_buckets": a.buckets, "max_window_flows": MAX_WINDOW_FLOWS,
                   "hidden": a.hidden, "n_layers": a.n_layers,
                   "dropout": a.dropout, "head_dropout": a.head_dropout,
                   "epochs": a.epochs,
                   "lr_schedule": a.lr_schedule,
                   "val_fraction": a.val_fraction, "patience": a.patience,
                   "seed": a.seed, "key": DST,
                   "token_dims": len(BUCKET_DIMS_MIRROR),
                   "cnn_input_len": a.cnn_input_len,
                   "cnn_embedding_dim": a.cnn_embedding_dim,
                   "cnn_channels": cnn_channels,
                   "cnn_kernel_sizes": cnn_kernel_sizes,
                   "cnn_strides": cnn_strides},
        "run": run_metadata(model=a.out, data=a.frag_root, seed=a.seed,
                            split="train-pool only; Dst-IP disjoint 80/20; holdout pcaps excluded"),
        "held_out": {"overall_acc": round(acc, 4), "per_class": per_class},
        "payload_coverage": {
            "flows_with_payload": int(n_hits),
            "flows_total": int(len(df)),
            "payload_csv": str(a.payload_csv),
            "sample_packets": a.sample_packets or None,
        },
        "n_train_windows": int(len(tr_tok)), "n_test_windows": int(len(te_tok)),
    }
    Path(a.results_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.results_out).write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"[mirror-cnn] acc={acc:.4f} -> {a.out}\n[results] {a.results_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
