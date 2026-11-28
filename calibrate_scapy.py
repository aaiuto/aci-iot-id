"""Fit a per-class temperature calibrator for the scapy model.

The tshark calibrator does not apply: different classes, order, and length.
The eval sample has no raw logits, so they are recovered by re-forwarding its
features through the model before the ECE grid search.
"""

import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

import run_live_flows as RLF
from calibrate_model import (ece, fit_per_class_temperatures, scalar_from_per_class,
                             softmax)

DATA = RLF.DATA
DEFAULT_PREDICTIONS = DATA / "outputs" / "pcap_flow_eval" / "predictions.parquet"
TEMPS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)


def build_logits(args):
    """Return (raw logits, integer labels, label mapping) for held-out rows."""
    model, label_mapping, scaler, _vocab, cat_cols, numeric_cols = \
        RLF.load_scapy_artifacts(argparse.Namespace(
            model_set="scapy", scapy_model_dir=str(args.scapy_model_dir)))
    cat_mappings = joblib.load(args.scapy_model_dir / "cat_mappings.pkl")

    print(f"Loading {args.predictions} ...")
    df = pd.read_parquet(args.predictions)
    # Reproduce the trainer's encoding and clipping so the forward pass matches
    # the confidence recorded in the eval parquet.
    work = df.replace([np.inf, -np.inf], np.nan)
    for col in cat_cols:
        work[col] = work[col].map(cat_mappings[col]).fillna(0).astype("int64")
    keep = work.dropna(subset=numeric_cols + cat_cols)
    x = np.clip(scaler.transform(keep[numeric_cols]),
                -RLF.SCAPY_CLIP_Z, RLF.SCAPY_CLIP_Z).astype(np.float32)
    cats = {c: torch.tensor(keep[c].to_numpy(np.int64)) for c in cat_cols}

    with torch.no_grad():
        logits = model(torch.tensor(x), cats).numpy().astype(np.float64)
    names = [label_mapping[i] for i in range(len(label_mapping))]
    labels = pd.Categorical(keep["Label"], categories=names).codes
    ok = labels >= 0
    print(f"  {ok.sum():,} usable rows, {logits.shape[1]} classes")
    return logits[ok], labels[ok], label_mapping


def evaluate(name, z, y, t, bins):
    probs = softmax(z, t)
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    print(f"  {name:<22} acc {float((pred == y).mean()):7.3%}   "
          f"ECE {ece(y, probs, bins):7.4f}   "
          f"mean conf {conf.mean():7.4f}   "
          f"share>0.7 {float((conf > 0.7).mean()):6.1%}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scapy-model-dir", type=Path,
                   default=RLF.DATA / "real-data-idle" / "scapy_model",
                   help="plain scapy artifact dir (the deployed plain model); "
                        "use calibrate_scapy_cnn.py for the CNN scapy model")
    p.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    p.add_argument("--out", type=Path, default=None,
                   help="default: <scapy-model-dir>/calibrator.pkl")
    p.add_argument("--fit-fraction", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bins", type=int, default=15)
    args = p.parse_args()
    args.out = args.out or args.scapy_model_dir / "calibrator.pkl"
    if not args.predictions.exists():
        raise SystemExit(f"Missing held-out predictions: {args.predictions}\n"
                         "Run eval_pcap_flows.py evaluate first.")

    if RLF.is_cnn_scapy_dir(args.scapy_model_dir):
        raise SystemExit(
            f"{args.scapy_model_dir} is a CNN scapy artifact dir; fit its "
            "calibrator with calibrate_scapy_cnn.py instead.")
    z, y, label_mapping = build_logits(args)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(z))
    cut = int(len(z) * args.fit_fraction)
    fit_z, fit_y = z[order[:cut]], y[order[:cut]]
    hold_z, hold_y = z[order[cut:]], y[order[cut:]]

    print(f"\nGrid-search on fit slice ({len(fit_z):,} rows):")
    best_t, best_e = 1.0, None
    for t in TEMPS:
        e = ece(fit_y, softmax(fit_z, t), args.bins)
        if best_e is None or e < best_e:
            best_t, best_e = t, e
        print(f"  T={t:5.2f}  ECE={e:7.4f}")
    per_class = fit_per_class_temperatures(fit_z, fit_y, temps=TEMPS,
                                           n_bins=args.bins)
    geo = scalar_from_per_class(per_class)
    print(f"\nGlobal best T = {best_t:g}; geometric mean of per-class T = {geo:.3g}")
    for i, name in enumerate(label_mapping.values()):
        print(f"  {name:20s} {per_class[i]:5.2f}")

    print("\nHeld-out evaluation (numbers to trust):")
    evaluate("raw softmax", hold_z, hold_y, 1.0, args.bins)
    evaluate("uniform fallback T=8", hold_z, hold_y, 8.0, args.bins)
    evaluate("global fitted T", hold_z, hold_y, best_t, args.bins)
    evaluate("per-class fitted", hold_z, hold_y, per_class, args.bins)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "type": "temperature",
        # Kept for scalar-only consumers; the vector drives confidences.
        "temperature": float(best_t),
        "temperatures": per_class.tolist(),
        "temperature_classes": list(label_mapping.values()),
        "clip_z": RLF.SCAPY_CLIP_Z,
        "label_mapping": label_mapping,
        "source": str(args.predictions),
        "fit_rows": int(len(fit_z)),
        "hold_rows": int(len(hold_z)),
    }, args.out)
    print(f"\nSaved scapy calibrator -> {args.out}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
