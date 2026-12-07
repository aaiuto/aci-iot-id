"""Train the window GRU from the reassembled ``window-training`` fragments.

Fragments are read in row-groups with a per-class reservoir so the huge flood
pools never load whole; training and inference share the scapy wire shape.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_prep.windowing_expanded import (  # noqa: E402
    window_tokens, BUCKET_DIMS, DEFAULT_WINDOW_S, DEFAULT_N_BUCKETS,
    TS,
)
from data_prep.window_rnn import WindowRNN, _DEVICE  # noqa: E402
from repro import host_split, run_metadata  # noqa: E402
from data_prep.window_common import evaluate, eval_pcaps  # noqa: E402

DATA = ROOT / "Datasets"
ARTIFACTS = ROOT / "artifacts"
FRAG_ROOT = DATA / "real-data" / "window-training" / "flows"
PCAP_DIR = DATA / "ACI-IoT" / "pcap_combined" / "Combined_Pcaps"

# The 10 classes the window model trains on (must match the ACI-IoT model set).
CLASS_NAMES = [
    "Benign", "SYN Flood", "DNS Flood", "ICMP Flood",
    "Port Scan", "OS Scan", "Vulnerability Scan",
    "Ping Sweep", "Slowloris", "Dictionary Attack",
]

# _t0 (not Timestamp) is the reassembler's flow-start time; mapped to TS below.
FRAG_COLS = [
    "Src IP", "Dst IP", "Dst Port", "Protocol",
    "Flow Duration", "Flow IAT Mean", "Flow Bytes/s",
    "Total Fwd Packet", "Total Bwd packets",
    "Total Length of Fwd Packet", "Total Length of Bwd Packet",
    "Fwd Packet Length Mean", "Bwd Packet Length Mean",
    "_t0", "Label",
    "payload_len_mean", "payload_len_max", "payload_len_min", "payload_len_std",
    "http_frac", "https_frac", "dns_frac",
    "ssh_frac", "telnet_frac", "smtp_frac", "irc_frac",
    "entropy_mean", "ascii_ratio_mean", "null_ratio_mean",
    "repeated_byte_ratio_mean",
]


def load_balanced(frag_root: Path, class_names: list[str], per_class: int,
                  seed: int) -> pd.DataFrame:
    """Memory-bounded balanced reservoir sample read from fragments in row-groups."""
    rng = np.random.default_rng(seed)
    # Flood classes saturate their cap early; `done` then stops reading their rows,
    # bounding memory and scan time. A random subset of near-identical one-packet
    # flood flows is a valid balanced sample.
    kept: dict[str, list[pd.DataFrame]] = {c: [] for c in class_names}
    kept_n: dict[str, int] = {c: 0 for c in class_names}
    seen: dict[str, int] = {c: 0 for c in class_names}
    done: dict[str, bool] = {c: False for c in class_names}
    frags = sorted(glob.glob(str(frag_root / "*" / "*.parquet")))
    print(f"  {len(frags)} fragments under {frag_root}")

    for fp in frags:
        p = Path(fp)
        schema_cols = set(pq.read_schema(p).names)
        cols = [c for c in FRAG_COLS if c in schema_cols]
        if "Label" not in cols or "_t0" not in cols:
            continue
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=100_000, columns=cols):
            df = batch.to_pandas()
            for c in class_names:
                if done[c]:
                    continue
                sub = df[df["Label"] == c]
                n_sub = len(sub)
                if n_sub == 0:
                    continue
                seen[c] += n_sub
                room = per_class - kept_n[c]
                if n_sub <= room:
                    kept[c].append(sub)
                    kept_n[c] += n_sub
                else:
                    take_idx = rng.choice(n_sub, size=room, replace=False)
                    kept[c].append(sub.iloc[take_idx])
                    kept_n[c] += room
                if kept_n[c] >= per_class:
                    done[c] = True

    parts = []
    for c in class_names:
        if kept[c]:
            parts.append(pd.concat(kept[c]))
    if not parts:
        raise SystemExit("No rows sampled — check the fragment paths.")
    df = pd.concat(parts, ignore_index=True)
    print("  sampled per class (seen -> kept):")
    for c in class_names:
        print(f"    {c:22s} {seen[c]:>12,} -> {kept_n[c]:>8,}"
              + ("  [capped]" if done[c] else ""))
    return df


def _prep_for_window(df: pd.DataFrame) -> pd.DataFrame:
    """Map _t0 -> _ts and drop rows without a usable timestamp/key."""
    df = df.copy()
    df[TS] = df["_t0"]
    return df.dropna(subset=[TS, "Src IP", "Dst IP"])


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 9: train the window model on "
                                             "the reassembled window-training corpus.")
    ap.add_argument("--frag-root", default=str(FRAG_ROOT))
    ap.add_argument("--per-class", type=int, default=20_000,
                    help="Balanced sample size per class (default 20000).")
    ap.add_argument("--window", type=float, default=DEFAULT_WINDOW_S)
    ap.add_argument("--buckets", type=int, default=DEFAULT_N_BUCKETS)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-pcaps", action="store_true")
    ap.add_argument("--out", default=str(DATA / "window_pcap_model.pth"),
                    help="NEW model path (the old tshark model is preserved).")
    ap.add_argument("--results-out", default="/tmp/window_pcap_v2_results.json")
    args = ap.parse_args()

    print("=== Phase 9: Window Model on Reassembled PCAPs (v2) ===")
    print(f"  per-class={args.per_class:,}, window={args.window}s, "
          f"buckets={args.buckets}, hidden={args.hidden}, epochs={args.epochs}")
    print(f"  token dims: {len(BUCKET_DIMS)}  device: {_DEVICE}\n")

    print("[1/5] Loading balanced reservoir sample from reassembled fragments...")
    df = load_balanced(Path(args.frag_root), CLASS_NAMES, args.per_class, args.seed)
    df = _prep_for_window(df)
    print(f"  {len(df):,} rows, {df['Src IP'].nunique():,} hosts\n")

    print("[2/5] Host split (80/20, rare-class holdout checked)...")
    tr, te = host_split(df, "Src IP", 0.8, args.seed)
    print(f"  train: {len(tr):,} flows, {tr['Src IP'].nunique():,} hosts")
    print(f"  test:  {len(te):,} flows, {te['Src IP'].nunique():,} hosts\n")

    print("[3/5] Tokenizing...")
    t0 = time.time()
    tr_t = window_tokens(tr, window_s=args.window, n_buckets=args.buckets)
    print(f"  train: {len(tr_t):,} windows in {time.time() - t0:.1f}s")
    t0 = time.time()
    te_t = window_tokens(te, window_s=args.window, n_buckets=args.buckets)
    print(f"  test:  {len(te_t):,} windows in {time.time() - t0:.1f}s\n")

    print("[4/5] Training GRU...")
    clf = WindowRNN(class_names=CLASS_NAMES, hidden=args.hidden,
                    n_buckets=args.buckets, seed=args.seed)
    t0 = time.time()
    clf.fit(tr_t, tr_t["Label"], epochs=args.epochs, verbose=True)
    print(f"  done in {time.time() - t0:.1f}s\n")

    print("[5/5] Evaluating...")
    held_out = evaluate(clf, te_t, CLASS_NAMES, include_conf=True)
    print(f"  overall accuracy: {held_out['overall_accuracy']:.1%}  "
          f"mean conf: {held_out['mean_conf']:.2f}")
    for c in CLASS_NAMES:
        info = held_out["per_class"][c]
        if info["recall"] is None:
            print(f"    {c:22s} — (no test windows)")
        else:
            print(f"    {c:22s} recall {info['recall']:6.1%}  "
                  f"conf {info['mean_conf']:.2f}  (n={info['n']:,})")
    print()

    clf.save(args.out)
    print(f"  model saved to {args.out}\n")

    pcap_results = {}
    if not args.skip_pcaps:
        print("  Evaluating on real PCAPs (the OOD-confidence check)...")
        pcap_results = eval_pcaps(clf, args.window, args.buckets,
                                  ["DoS_Pcaps", "Recon Pcaps", "Brute Force Pcaps",
                                   "Spoofing Pcaps", "Benign Pcaps"],
                                  PCAP_DIR, max_open_flows=200_000,
                                  include_conf=True)

    results = {
        "config": {"per_class": args.per_class, "window_s": args.window,
                   "n_buckets": args.buckets, "hidden": args.hidden,
                   "epochs": args.epochs, "seed": args.seed,
                   "token_dims": len(BUCKET_DIMS), "token_dim_names": BUCKET_DIMS,
                   "source": "scapy-reassembled pcaps (Phase 9, window-training corpus)"},
        "run": run_metadata(model=args.out, data=args.frag_root, seed=args.seed,
                            split="host-disjoint Src IP 80/20 (rare-class fallback logged at runtime)"),
        "held_out": held_out, "pcap_eval": pcap_results,
    }
    with open(args.results_out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  results written to {args.results_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
