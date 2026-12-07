#!/usr/bin/env python3
"""13-class dst-keyed window GRU retrain on train-pool pcaps only.

Evaluation-holdout pcaps are excluded, per-file and per-class caps keep dense
floods from dominating, and the window cap matches inference.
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
from data_prep.window_mirror import (  # noqa: E402
    WindowRNNMirror, window_tokens_mirror, BUCKET_DIMS_MIRROR, _SRC_PORT,
)
from data_prep.windowing_expanded import (  # noqa: E402
    DST, DEFAULT_WINDOW_S, DEFAULT_N_BUCKETS,
)
from data_prep.routing import MAX_WINDOW_FLOWS  # noqa: E402
from data_prep.train_window_pcap import FRAG_COLS, DATA, ARTIFACTS, FRAG_ROOT  # noqa: E402
from repro import host_split, run_metadata  # noqa: E402
from taxonomy import CARDINALITY_CLASSES, TAXONOMY_13  # noqa: E402

FRAG_COLS_MIRROR = list(dict.fromkeys(FRAG_COLS + [_SRC_PORT]))


def load_holdout_excluded(frag_root: Path, excluded: set[str], per_class: int,
                          flood_per_class: int, per_pcap: int, seed: int) -> pd.DataFrame:
    """Bounded-memory, density-preserving balanced sample from train pcaps."""
    rng = np.random.default_rng(seed)
    budget = {c: (flood_per_class if c in CARDINALITY_CLASSES else per_class)
              for c in TAXONOMY_13}
    buffers = defaultdict(list)
    totals = defaultdict(int)
    files = sorted(frag_root.glob("*/*.parquet"))
    print(f"[mirror] {len(files)} fragments, {len(excluded)} holdout pcaps excluded")
    for n_file, path in enumerate(files, 1):
        rel = fragment_file_column(path)
        if rel in excluded:
            continue
        try:
            have = set(pq.read_schema(path).names)
        except Exception:
            continue
        cols = [c for c in FRAG_COLS_MIRROR + ["_file"] if c in have]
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frag-root", default=str(FRAG_ROOT))
    ap.add_argument("--holdout", default=str(DATA / "eval_holdout_v2.json"))
    ap.add_argument("--per-class", type=int, default=10_000)
    ap.add_argument("--flood-per-class", type=int, default=15_000)
    ap.add_argument("--per-pcap-cap", type=int, default=2_000)
    ap.add_argument("--window", type=float, default=DEFAULT_WINDOW_S)
    ap.add_argument("--buckets", type=int, default=DEFAULT_N_BUCKETS)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(DATA / "window_pcap_model_dst.pth"))
    ap.add_argument("--results-out",
                    default=str(ROOT / "Datasets" / "outputs" / "window_mirror_results.json"))
    a = ap.parse_args()

    holdout = load_holdout(a.holdout)
    excluded = holdout_pcap_set(holdout)
    t0 = time.time()
    df = load_holdout_excluded(Path(a.frag_root), excluded, a.per_class,
                               a.flood_per_class, a.per_pcap_cap, a.seed)
    df = df.copy()
    df["_ts"] = df["_t0"]
    df = df.dropna(subset=["_ts", "Src IP", DST])
    print(f"[mirror] sampled {len(df):,} flows ({time.time() - t0:.0f}s)")

    tr, te = host_split(df, DST, 0.8, a.seed)
    print(f"[mirror] train {len(tr):,} ({tr[DST].nunique():,} dsts) | "
          f"test {len(te):,} ({te[DST].nunique():,} dsts)")

    t0 = time.time()
    tr_tok = window_tokens_mirror(tr, window_s=a.window, n_buckets=a.buckets,
                                  key=DST, max_window_flows=MAX_WINDOW_FLOWS)
    te_tok = window_tokens_mirror(te, window_s=a.window, n_buckets=a.buckets,
                                  key=DST, max_window_flows=MAX_WINDOW_FLOWS)
    print(f"[mirror] tokenized train {len(tr_tok):,} / test {len(te_tok):,} "
          f"windows ({time.time() - t0:.0f}s)")

    clf = WindowRNNMirror(class_names=TAXONOMY_13, hidden=a.hidden, n_buckets=a.buckets,
                          dropout=a.dropout, seed=a.seed)
    t0 = time.time()
    clf.fit(tr_tok, tr_tok["Label"], epochs=a.epochs, verbose=True)
    print(f"[mirror] trained in {time.time() - t0:.0f}s")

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
        "holdout": str(Path(a.holdout).relative_to(ROOT)),
        "excluded_pcaps": len(excluded),
        "config": {"per_class": a.per_class, "flood_per_class": a.flood_per_class,
                   "per_pcap_cap": a.per_pcap_cap, "window_s": a.window,
                   "n_buckets": a.buckets, "max_window_flows": MAX_WINDOW_FLOWS,
                   "hidden": a.hidden, "dropout": a.dropout, "epochs": a.epochs,
                   "seed": a.seed, "key": DST,
                   "token_dims": len(BUCKET_DIMS_MIRROR)},
        "run": run_metadata(model=a.out, data=a.frag_root, seed=a.seed,
                            split="train-pool only; Dst-IP disjoint 80/20; holdout pcaps excluded"),
        "held_out": {"overall_acc": round(acc, 4), "per_class": per_class},
        "n_train_windows": int(len(tr_tok)), "n_test_windows": int(len(te_tok)),
    }
    Path(a.results_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.results_out).write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"[mirror] acc={acc:.4f} -> {a.out}\n[results] {a.results_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
