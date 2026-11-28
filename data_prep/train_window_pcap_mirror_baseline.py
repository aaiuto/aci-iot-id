"""Train a dst-keyed window GRU on contiguous, dense within-capture time prefixes.

Random pooled sampling leaves 5 s absolute-time windows sparse, so dense prefixes
are preferred: distributed floods need within-capture density to be learnable.
"""
from __future__ import annotations
import argparse, glob, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_prep.window_mirror import (  # noqa: E402
    window_tokens_mirror, WindowRNNMirror,
    BUCKET_DIMS_MIRROR, _SRC_PORT,
)
from data_prep.windowing_expanded import TS, LABEL, DST, DEFAULT_WINDOW_S, DEFAULT_N_BUCKETS  # noqa: E402
from data_prep.train_window_pcap import (  # noqa: E402
    CLASS_NAMES, FRAG_COLS, DATA, FRAG_ROOT,
)
from repro import host_split, run_metadata  # noqa: E402

FRAG_COLS_MIRROR = list(dict.fromkeys(FRAG_COLS + [_SRC_PORT]))  # add Src Port for b_sport


def _class_frags(frag_root: Path, cls: str):
    """Yield (size, path) for fragments where `cls` is the dominant label, largest first."""
    out = []
    for f in glob.glob(str(frag_root / "*" / "*.parquet")):
        try:
            lab = pq.ParquetFile(f).read(columns=["Label"]).to_pandas()["Label"].value_counts().idxmax()
        except Exception:
            continue
        if lab == cls:
            out.append((os.path.getsize(f), f))
    out.sort(reverse=True)  # densest first
    return out


def load_dense(frag_root: Path, class_names, per_class: int, seed: int) -> pd.DataFrame:
    """Density-preserving balanced sample: contiguous time prefixes, densest first."""
    parts = []
    for c in class_names:
        frags = _class_frags(frag_root, c)
        room = per_class
        got = 0
        for size, f in frags:
            if room <= 0:
                break
            pf = pq.ParquetFile(f)
            have = [k for k in FRAG_COLS_MIRROR if k in pf.schema_arrow.names]
            if "Label" not in have or "_t0" not in have:
                continue
            rows = []
            n = 0
            for b in pf.iter_batches(batch_size=100_000, columns=have):
                d = b.to_pandas()
                d = d[d["Label"] == c]
                if len(d) == 0:
                    continue
                rows.append(d)
                n += len(d)
            if not rows:
                continue
            d = pd.concat(rows)
            d = d.sort_values("_t0")
            d = d.head(room).reset_index(drop=True)
            parts.append(d)
            got += len(d)
            room -= len(d)
        print(f"  {c:20s} took {got:>8,} flows from {len(frags)} candidate captures")
    if not parts:
        raise SystemExit("No rows sampled.")
    return pd.concat(parts, ignore_index=True)


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[TS] = df["_t0"]
    return df.dropna(subset=[TS, "Src IP", DST])


def host_split_dst(df: pd.DataFrame, train_frac: float, seed: int):
    """Dst-disjoint split with the shared rare-class holdout check."""
    return host_split(df, DST, train_frac, seed)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frag-root", default=str(FRAG_ROOT))
    ap.add_argument("--per-class", type=int, default=5_000)
    ap.add_argument("--window", type=float, default=DEFAULT_WINDOW_S)
    ap.add_argument("--buckets", type=int, default=DEFAULT_N_BUCKETS)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(DATA / "window_pcap_model_dst.pth"))
    ap.add_argument("--results-out", default=str(ROOT / "outputs" / "window_mirror_results.json"))
    a = ap.parse_args()

    print("=== MIRRORED (dst-keyed) Window Model ===")
    print(f"  per-class={a.per_class:,} window={a.window}s buckets={a.buckets} "
          f"epochs={a.epochs} token_dims={len(BUCKET_DIMS_MIRROR)} key=Dst IP\n")

    print("[1/4] Density-preserving sample ...")
    df = load_dense(Path(a.frag_root), CLASS_NAMES, a.per_class, a.seed)
    df = _prep(df)
    print(f"  {len(df):,} rows, {df['Src IP'].nunique():,} srcs, {df[DST].nunique():,} dsts\n")

    print("[2/4] Host split by Dst IP (80/20) ...")
    tr, te = host_split_dst(df, 0.8, a.seed)
    print(f"  train {len(tr):,} flows ({tr[DST].nunique():,} dsts) | test {len(te):,} ({te[DST].nunique():,} dsts)\n")

    print("[3/4] Tokenizing (dst-keyed) + training ...")
    t0 = time.time()
    tr_t = window_tokens_mirror(tr, window_s=a.window, n_buckets=a.buckets, key=DST)
    print(f"  train {len(tr_t):,} windows in {time.time()-t0:.1f}s")
    t0 = time.time()
    te_t = window_tokens_mirror(te, window_s=a.window, n_buckets=a.buckets, key=DST)
    print(f"  test  {len(te_t):,} windows in {time.time()-t0:.1f}s")

    clf = WindowRNNMirror(class_names=CLASS_NAMES, hidden=a.hidden, n_buckets=a.buckets, seed=a.seed)
    t0 = time.time()
    clf.fit(tr_t, tr_t["Label"], epochs=a.epochs, verbose=True)
    print(f"  trained in {time.time()-t0:.1f}s\n")

    print("[4/4] Held-out eval (by Dst-IP host split) ...")
    pred = clf.predict(te_t).to_numpy()
    probs = clf.predict_proba(te_t)
    conf = probs.max(axis=1)
    res = pd.DataFrame({"true": te_t["Label"], "pred": pred, "conf": conf})
    print(f"  overall acc {(res['true']==res['pred']).mean():.1%}  mean conf {conf.mean():.2f}")
    per_class = {}
    for c in CLASS_NAMES:
        m = res["true"] == c
        if m.sum() == 0:
            per_class[c] = {"recall": None, "n": 0}
            continue
        per_class[c] = {"recall": round(float((res.loc[m, "pred"] == c).mean()), 4),
                        "n": int(m.sum()), "mean_conf": round(float(res.loc[m, "conf"].mean()), 4)}
        print(f"    {c:20s} recall {per_class[c]['recall']:6.1%}  conf {per_class[c]['mean_conf']:.2f}  (n={per_class[c]['n']:,})")

    clf.save(a.out)
    print(f"\n  saved {a.out}")
    Path(a.results_out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.results_out, "w") as f:
        json.dump({"config": {"per_class": a.per_class, "window_s": a.window, "n_buckets": a.buckets,
                               "hidden": a.hidden, "epochs": a.epochs, "seed": a.seed,
                               "token_dims": len(BUCKET_DIMS_MIRROR), "token_dim_names": BUCKET_DIMS_MIRROR,
                               "key": "Dst IP"},
                   "run": run_metadata(model=a.out, data=a.frag_root, seed=a.seed,
                                       split="host-disjoint Dst IP 80/20 (rare-class fallback logged at runtime)"),
                   "held_out": {"overall_acc": round(float((res['true']==res['pred']).mean()),4),
                                 "per_class": per_class},
                   "n_train": len(tr_t), "n_test": len(te_t)}, f, indent=2, default=str)
    print(f"  results {a.results_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
