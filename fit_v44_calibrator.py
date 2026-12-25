#!/usr/bin/env python3
"""Fit a per-class isotonic calibrator for scapy_cnn_v44_relabel (Arm A).

Per user decision at cutover: fit on the relabeled holdout
(pattern_holdout, evaluator-identical first-10k-per-class sampling, exact
fragment encode of eval_relabel_model.py). The model itself never trained
on the holdout, but the calibrator does, so calibrated holdout macro-13
below is in-sample for the calibrator — report raw alongside as primary.
Train-split fits were tried first and hurt holdout macro-13
(0.8360 / 0.8155 vs raw 0.8427), so they are not used.
Writes artifacts/scapy_cnn_v44_relabel/calibrator_isotonic.pkl in the same
format the deployed calibrator uses.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, "/Users/alex/ASU")
sys.path.insert(0, "/Users/alex/ASU/data_prep")
import run_live_flows as RLF  # noqa: E402
from calibrate_model import ece  # noqa: E402
from cnn_dataset import bytes_to_tensor  # noqa: E402
from taxonomy import TAXONOMY_13  # noqa: E402

BASE = Path("/private/var/folders/p4/_kmpxdk90cg0bg6v8dqmjssh0000gn/T/opencode")
MODEL_DIR = Path("/Users/alex/ASU/artifacts/scapy_cnn_v44_relabel")
CAT_COLS = ["Src Port", "Dst Port", "Protocol"]


def load_v44():
    args = argparse.Namespace(scapy_model_dir=str(MODEL_DIR))
    model, label_mapping, scaler, vocab_sizes, cat_cols, numeric_cols = \
        RLF.load_scapy_artifacts(args)
    cfg = json.load(open(MODEL_DIR / "cnn_config.json"))
    catmap = joblib.load(MODEL_DIR / "cat_mappings.pkl")
    return cfg, model, scaler, catmap, numeric_cols, next(model.parameters()).device


def logits_for(df, cfg, model, scaler, catmap, numeric_cols, device, batch=256):
    X = np.clip(scaler.transform(df[numeric_cols].to_numpy(dtype=np.float64)), -10, 10).astype(np.float32)
    cats = {}
    for c in CAT_COLS:
        cats[c] = df[c].fillna(0).astype("int64").map(catmap[c]).fillna(0).clip(0, cfg["vocab_sizes"][c] - 1).to_numpy(dtype=np.int64)
    out = []
    with torch.no_grad():
        for i in range(0, len(df), batch):
            payload = torch.stack([bytes_to_tensor(r, cfg["cnn_input_len"])
                                   for r in df["_payload_bytes"].iloc[i:i + batch]])
            out.extend(model(torch.tensor(X[i:i + batch]).to(device),
                             {c: torch.tensor(cats[c][i:i + batch]).to(device) for c in CAT_COLS},
                             payload.to(device)).cpu().numpy().tolist())
    return np.array(out)


def sample(manifest, frag_root, split, cap_per_class, cfg, numeric_cols, filter_label=False):
    entries = [e for e in manifest["files"].values() if e.get("split") == split]
    frames = []
    for label in TAXONOMY_13:
        rows = 0
        for e in [x for x in entries if x["label"] == label]:
            if rows >= cap_per_class:
                break
            p = Path(frag_root) / e["fragment"]
            if not p.exists():
                continue
            df = pq.read_table(p, columns=numeric_cols + CAT_COLS + ["Label", "_payload_bytes", "_t0"]).to_pandas()
            df = df.sort_values("_t0")
            if filter_label:
                # Fit only: take rows whose content label is this class.
                # Unfiltered, a flood capture's head is pre-attack Benign
                # background, so first-N sampling can yield 0 positives
                # for the class (SYN Flood in the first fit attempt).
                df = df[df["Label"] == label]
            take = min(len(df), cap_per_class - rows)
            frames.append(df.iloc[:take])
            rows += take
    return pd.concat(frames, ignore_index=True)


def macro13(y, pred):
    f1s = []
    for c in range(len(TAXONOMY_13)):
        tp = int(((y == c) & (pred == c)).sum())
        pc = int((pred == c).sum()); rc = int((y == c).sum())
        pr = tp / pc if pc else 0.0; re_ = tp / rc if rc else 0.0
        f1s.append(2 * pr * re_ / (pr + re_) if pr + re_ else 0.0)
    return round(float(np.mean(f1s)), 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-per-class", type=int, default=10_000)
    ap.add_argument("--pattern-holdout", default=str(BASE / "pattern_holdout"),
                    help="Datasets-rooted pattern_holdout tree (default: temp "
                         "checkout; from the updated full archive use "
                         "Datasets/real-data/pattern_holdout)")
    args = ap.parse_args()
    manifest = json.load(open("/Users/alex/ASU/artifacts/test_inputs/eval_holdout_v2.json"))
    cfg, model, scaler, catmap, numeric_cols, device = load_v44()

    # --- fit on the relabeled holdout (user decision; in-sample for the
    # calibrator, disjoint from model training) ---
    hold_df = sample(manifest, Path(args.pattern_holdout), "holdout", args.cap_per_class, cfg, numeric_cols)
    print("holdout label counts:", hold_df["Label"].value_counts().to_dict())
    print(f"holdout sample: {len(hold_df):,} rows")
    z = logits_for(hold_df, cfg, model, scaler, catmap, numeric_cols, device)
    y = hold_df["Label"].map({c: i for i, c in enumerate(TAXONOMY_13)}).to_numpy()
    isotonic = {}
    for c, name in enumerate(TAXONOMY_13):
        y_c = (y == c).astype(np.int64)
        if y_c.sum() < 10 or (y_c == 0).sum() < 10:
            isotonic[name] = None
            print(f"  {name:22s} uncalibratable (fit {int(y_c.sum()):,})")
            continue
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(z[:, c], y_c)
        isotonic[name] = iso
        print(f"  {name:22s} knots={iso.X_thresholds_.shape[0]}")

    out = MODEL_DIR / "calibrator_isotonic.pkl"
    joblib.dump({"type": "isotonic", "isotonic_classes": isotonic,
                 "temperature_classes": list(TAXONOMY_13), "source": "fit_v44_calibrator.py",
                 "method": "per_class_isotonic", "fit_rows": int(len(y)),
                 "note": "fit on relabeled holdout (pattern_holdout, evaluator-identical "
                         "sampling); calibrated holdout numbers are in-sample for the calibrator"},
                out)
    print(f"saved {out}")

    raw_p = np.exp(z - z.max(axis=1, keepdims=True)); raw_p /= raw_p.sum(axis=1, keepdims=True)
    p = np.zeros_like(z)
    for c, name in enumerate(TAXONOMY_13):
        iso = isotonic.get(name)
        p[:, c] = iso.predict(z[:, c]) if iso is not None else raw_p[:, c]
    p = np.clip(p, 1e-6, None); p = p / p.sum(axis=1, keepdims=True)
    print(f"holdout raw macro-13:         {macro13(y, z.argmax(axis=1))}  ECE={ece(y, raw_p):.4f}")
    print(f"holdout calibrated macro-13:  {macro13(y, p.argmax(axis=1))}  ECE={ece(y, p):.4f} "
          "(isotonic, in-sample for the calibrator)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
