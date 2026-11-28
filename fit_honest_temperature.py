"""Fit an honest per-class temperature calibrator for the plain scapy model.

The deployed temperature calibrator (calibrator.pkl) was fit on an earlier eval
sample (row-split inside the calibrator), so its apparent accuracy on the
455-capture holdout is optimistic. This script fits a fresh per-class temperature
vector on the corpus's TRAIN captures (disjoint from the holdout) using the
same sample protocol as the eval, so it can be honestly applied to the holdout.

The calibrator is written to a NEW file under Datasets/outputs/ (the deployed
calibrator.pkl beside the plain artifacts is never touched).
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import eval_pcap_flows as EPF
import run_live_flows as RLF
from calibrate_model import ece, softmax
from taxonomy import TAXONOMY_13

DATA = RLF.DATA
DEFAULT_SCAPY_DIR = DATA / "real-data-idle" / "scapy_model"
DEFAULT_HOLDOUT = DATA / "eval_holdout_v2.json"
DEFAULT_OUT = DATA / "outputs" / "honest_temperature_calibrator.pkl"

DROP_COLS = ["Flow ID", "Timestamp", "Connection Type"]
CLIP_Z = 10.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scapy-model-dir", type=Path, default=DEFAULT_SCAPY_DIR)
    p.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--seed", type=int, default=20261121)
    p.add_argument("--cap-per-class", type=int, default=10_000)
    p.add_argument("--bins", type=int, default=15)
    args = p.parse_args()

    holdout = EPF.load_json(args.holdout)
    train_files = {
        pcap: dict(entry, split="holdout")
        for pcap, entry in holdout["files"].items()
        if entry.get("split") == "train" and Path(entry["fragment"]).exists()
    }
    print(f"train captures: {len(train_files):,} (disjoint from the "
          f"{sum(1 for e in holdout['files'].values() if e.get('split') == 'holdout'):,} holdout captures)")
    train_holdout = {**holdout, "files": train_files}

    arts_args = argparse.Namespace(
        scapy_model_dir=str(args.scapy_model_dir),
        mirror_model=None,
        scapy_cnn_dir=None,
        mirror_cnn=None,
    )
    full_arts = EPF.load_artifacts(arts_args)
    sc = full_arts["scapy"]
    model = sc["model"]
    scaler = sc["scaler"]
    cat_mappings = sc["cat_maps"]
    cat_cols = sc["cat_cols"]
    numeric_cols = sc["numeric_cols"]
    label_mapping = sc["lm"]
    names = list(label_mapping.values())
    n_classes = len(names)
    print(f"plain model: {n_classes} classes, {len(numeric_cols)} numeric, cat cols {cat_cols}")

    sample_args = argparse.Namespace(
        holdout=str(args.holdout),
        out_dir="/tmp/honest_temperature_cache",
        cap_per_class=args.cap_per_class,
        seed=args.seed,
        window_s=5.0,
        max_window_flows=5_000,
        labels=None,
    )
    print("building train sample (same protocol as the eval) ...")
    df, manifest = EPF.build_sample(train_holdout, full_arts, sample_args)
    print(f"train sample: {len(df):,} rows, {df['_pcap'].nunique()} pcaps")

    work = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")
    work = work.replace([np.inf, -np.inf], np.nan)
    if RLF.SRC_PORT_RANGE_COL not in work.columns:
        work = RLF.derive_src_port_range(work)
    for col in cat_cols:
        if col not in work.columns:
            work[col] = np.nan
    for col in cat_cols:
        work[col] = work[col].map(cat_mappings[col]).fillna(0.0).astype(np.int64)

    keep = work.dropna(subset=numeric_cols + cat_cols)
    print(f"  {len(keep):,} usable rows")

    fitted = [c for c in scaler.feature_names_in_ if c in numeric_cols]
    x = np.clip(scaler.transform(keep[numeric_cols].rename(columns=dict(zip(numeric_cols, fitted)))),
                -CLIP_Z, CLIP_Z).astype(np.float32)
    cats = {c: torch.tensor(keep[c].to_numpy(np.int64), dtype=torch.long) for c in cat_cols}
    x_t = torch.tensor(x, dtype=torch.float32)

    with torch.no_grad():
        logits = model(x_t, cats).cpu().numpy().astype(np.float64)

    labels_idx = pd.Categorical(keep["Label"], categories=names).codes
    ok = labels_idx >= 0
    z = logits[ok]
    y = labels_idx[ok]
    print(f"  {ok.sum():,} labeled rows")

    # --- global scalar grid-search + per-class temperature vector ---
    temps = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]
    best_scalar, best_scalar_ece = 1.0, None
    for t in temps:
        probs = softmax(z, t)
        e = ece(y, probs, args.bins)
        if best_scalar_ece is None or e < best_scalar_ece:
            best_scalar, best_scalar_ece = t, e
    print(f"\nglobal scalar T = {best_scalar:.2f} (ECE {best_scalar_ece:.4f})")

    per_class_t = np.ones(n_classes, dtype=np.float64)
    for c in range(n_classes):
        mask = (z.argmax(axis=1) == c)
        if mask.sum() < 5:
            continue
        best_t, best_e = 1.0, None
        for t in temps:
            e = ece(y[mask], softmax(z[mask], t), args.bins)
            if best_e is None or e < best_e:
                best_t, best_e = t, e
        per_class_t[c] = best_t
        print(f"  {names[c]:22s} T={best_t:.2f}  ECE={best_e:.4f}")

    scalar = float(best_scalar)

    # --- honest check on the fit sample (for the record) ---
    tvec = per_class_t * scalar
    zz = z / tvec.reshape(1, -1)
    probs = softmax(zz, 1.0)
    pred = probs.argmax(axis=1)
    acc = float((pred == y).mean())
    print(f"train-sample self-fit: acc {acc:7.3%}  ECE {ece(y, probs, args.bins):.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "type": "temperature",
        "temperature": float(scalar),
        "temperatures": [float(t) for t in per_class_t],
        "temperature_classes": list(names),
        "source": "fit_honest_temperature.py",
        "method": "per_class_temperature",
        "fit_rows": int(ok.sum()),
        "n_fit_pcaps": int(pd.Series(keep["_pcap"]).nunique()),
        "seed": int(args.seed),
        "note": "fit on corpus train captures (disjoint from the eval holdout)",
    }, args.out)
    print(f"\nSaved honest temperature calibrator -> {args.out}")


if __name__ == "__main__":
    main()
