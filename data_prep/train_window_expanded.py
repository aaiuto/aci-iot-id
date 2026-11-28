"""Train the expanded window GRU on a balanced, host-split ACI-IoT sample."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_prep.windowing_expanded import (  # noqa: E402
    window_tokens, BUCKET_DIMS,
    DEFAULT_WINDOW_S, DEFAULT_N_BUCKETS,
    SRC,
)
from data_prep.window_rnn import WindowRNN, _DEVICE  # noqa: E402
from repro import host_split as _shared_host_split, run_metadata  # noqa: E402
from data_prep.window_common import evaluate, eval_pcaps  # noqa: E402

DATA = ROOT / "Datasets"
AUG_CSV = DATA / "ACI-IoT" / "ACI-IoT-2023-with-payload.csv"
PCAP_DIR = DATA / "ACI-IoT" / "pcap_combined" / "Combined_Pcaps"

# The 10 ACI-IoT classes (must match the window model's class set).
CLASS_NAMES = [
    "Benign", "SYN Flood", "DNS Flood", "ICMP Flood",
    "Port Scan", "OS Scan", "Vulnerability Scan",
    "Ping Sweep", "Slowloris", "Dictionary Attack",
]

# Columns needed for the window feature builder.
WINDOW_COLS = [
    "Src IP", "Dst IP", "Dst Port", "Timestamp",
    "Flow Duration", "Flow IAT Mean", "Flow Bytes/s",
    "Total Fwd Packet", "Total Bwd packets",
    "Total Length of Fwd Packet", "Total Length of Bwd Packet",
    "Fwd Packet Length Mean", "Bwd Packet Length Mean",
    "Protocol", "Label",
    "payload_len_mean", "payload_len_max", "payload_len_min", "payload_len_std",
    "http_frac", "https_frac", "dns_frac",
    "ssh_frac", "telnet_frac", "smtp_frac", "irc_frac",
    "entropy_mean", "ascii_ratio_mean", "null_ratio_mean",
    "repeated_byte_ratio_mean",
]


def load_sampled(path: Path, class_names: list[str], max_rows: int, seed: int) -> pd.DataFrame:
    """Balanced per-class sample from the augmented CSV."""
    cols = [c for c in WINDOW_COLS if c in _csv_columns(path)]
    print(f"  loading {len(cols)} columns from {path.name}...")
    t0 = time.time()
    df = pd.read_csv(path, usecols=cols)
    print(f"  loaded {len(df):,} rows in {time.time() - t0:.1f}s")

    df = df[df["Label"].isin(class_names)]
    df = df.dropna(subset=["Timestamp", "Src IP", "Dst IP"])
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], format="mixed", errors="coerce")
    df = df[df["Timestamp"].notna()]
    print(f"  after filter: {len(df):,} rows, {df['Src IP'].nunique():,} hosts")

    counts = df["Label"].value_counts()
    per_class = max(500, min(max_rows // len(class_names), int(counts.min())))
    print(f"  per-class cap: {per_class:,} (smallest class has {counts.min():,})")

    parts = []
    for c in class_names:
        sub = df[df["Label"] == c]
        if len(sub) > per_class:
            sub = sub.sample(n=per_class, random_state=seed)
        parts.append(sub)
    sample = pd.concat(parts).reset_index(drop=True)
    print(f"  sampled: {len(sample):,} rows, {sample['Src IP'].nunique():,} hosts")
    return sample


def _csv_columns(path: Path) -> set[str]:
    """Read just the header of a CSV to get column names."""
    with open(path) as f:
        header = f.readline().strip()
    return set(header.split(","))


def host_split(df: pd.DataFrame, train_frac: float, seed: int):
    """Src-host-disjoint 80/20 split with the shared rare-class holdout check."""
    return _shared_host_split(df, SRC, train_frac, seed)


def main():
    ap = argparse.ArgumentParser(description="Train the expanded window model")
    ap.add_argument("--max-rows", type=int, default=80000,
                    help="Total sample size (divided across classes)")
    ap.add_argument("--window", type=float, default=DEFAULT_WINDOW_S,
                    help="Window length in seconds")
    ap.add_argument("--buckets", type=int, default=DEFAULT_N_BUCKETS,
                    help="Number of time buckets per window")
    ap.add_argument("--epochs", type=int, default=8,
                    help="GRU training epochs")
    ap.add_argument("--hidden", type=int, default=128,
                    help="GRU hidden size")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-pcaps", action="store_true",
                    help="Skip the real-PCAP evaluation")
    ap.add_argument("--out", type=str, default=str(DATA / "window_expanded_model.pth"),
                    help="Output model path")
    ap.add_argument("--results-out", type=str, default="/tmp/window_expanded_results.json",
                    help="Results JSON path")
    args = ap.parse_args()

    print(f"=== Expanded Window Model Training ===")
    print(f"  window={args.window}s, buckets={args.buckets}, "
          f"hidden={args.hidden}, epochs={args.epochs}")
    print(f"  token dims: {len(BUCKET_DIMS)} ({BUCKET_DIMS})")
    print(f"  device: {_DEVICE}")
    print()

    print("[1/5] Loading and sampling training data...")
    sample = load_sampled(AUG_CSV, CLASS_NAMES, args.max_rows, args.seed)
    print()

    print("[2/5] Host split (80/20)...")
    tr, te = host_split(sample, 0.8, args.seed)
    print(f"  train: {len(tr):,} flows, {tr['Src IP'].nunique():,} hosts")
    print(f"  test:  {len(te):,} flows, {te['Src IP'].nunique():,} hosts")
    print()

    print("[3/5] Tokenizing...")
    t0 = time.time()
    tr_t = window_tokens(tr, window_s=args.window, n_buckets=args.buckets)
    print(f"  train tokenized: {len(tr_t):,} windows in {time.time() - t0:.1f}s")
    t0 = time.time()
    te_t = window_tokens(te, window_s=args.window, n_buckets=args.buckets)
    print(f"  test tokenized:  {len(te_t):,} windows in {time.time() - t0:.1f}s")
    print()

    print("[4/5] Training GRU...")
    clf = WindowRNN(class_names=CLASS_NAMES, hidden=args.hidden,
                    n_buckets=args.buckets, seed=args.seed)
    t0 = time.time()
    clf.fit(tr_t, tr_t["Label"], epochs=args.epochs, verbose=True)
    print(f"  training complete in {time.time() - t0:.1f}s")
    print()

    print("[5/5] Evaluating...")
    held_out = evaluate(clf, te_t, CLASS_NAMES)
    print(f"  overall accuracy: {held_out['overall_accuracy']:.1%}")
    print(f"  per-class recall:")
    for c in CLASS_NAMES:
        info = held_out["per_class"][c]
        if info["recall"] is None:
            print(f"    {c:25s} — (no test windows)")
        else:
            print(f"    {c:25s} {info['recall']:6.1%}  (n={info['n']:,})")
    print()

    clf.save(args.out)
    print(f"  model saved to {args.out}")

    pcap_results = {}
    if not args.skip_pcaps:
        print()
        print("  Evaluating on real PCAPs...")
        pcap_results = eval_pcaps(clf, args.window, args.buckets,
                                  ["DoS_Pcaps", "Recon Pcaps", "Brute Force Pcaps",
                                   "Spoofing Pcaps", "Benign Pcaps"],
                                  PCAP_DIR)

    results = {
        "config": {
            "max_rows": args.max_rows,
            "window_s": args.window,
            "n_buckets": args.buckets,
            "hidden": args.hidden,
            "epochs": args.epochs,
            "seed": args.seed,
            "token_dims": len(BUCKET_DIMS),
            "token_dim_names": BUCKET_DIMS,
        },
        "run": run_metadata(model=args.out, data=str(AUG_CSV), seed=args.seed,
                            split="host-disjoint Src IP 80/20 (rare-class fallback logged at runtime)"),
        "held_out": held_out,
        "pcap_eval": pcap_results,
    }
    with open(args.results_out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  results written to {args.results_out}")


if __name__ == "__main__":
    main()
