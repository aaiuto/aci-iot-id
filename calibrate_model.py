"""Fit a temperature-scaling confidence calibrator for the ACI-IoT model.

The model's softmax is near-saturated, so scaling the logits spreads borderline
verdicts without lowering confident in-distribution ones. Weights are untouched.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from model import (SimpleNN, derive_src_port_range, bucket_src_port,
                     SRC_PORT_RANGE_COL, validate_feature_profile)  # noqa: E402

DATA = ROOT / "Datasets"
ARTIFACTS = ROOT / "artifacts"

DROP_COLS = ["Flow ID", "Timestamp", "Connection Type"]
IP_COLS = ["Src IP", "Dst IP"]
CAT_COLS = ["Src Port", "Dst Port", "Protocol"]
LABEL_COL = "Label"
CLIP_Z = 10.0  # matches the clip used in training and at inference


def load_model_artifacts(args):
    """Rebuild the SimpleNN with the configuration used in training."""
    label_mapping = joblib.load(args.label_mapping)
    scaler = joblib.load(args.scaler)
    vocab_sizes = joblib.load(args.vocab)
    cat_cols = list(CAT_COLS)
    # The data columns are checked against the scaler in main(), not against
    # this list derived from the scaler itself.
    numeric_cols = list(scaler.feature_names_in_)
    embedding_dims = {col: min(50, (size + 1) // 2) for col, size in vocab_sizes.items()}
    model = SimpleNN(num_numeric_features=len(numeric_cols),
                     num_classes=len(label_mapping),
                     vocab_sizes=vocab_sizes,
                     embedding_dims=embedding_dims)
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.eval()
    return model, label_mapping, scaler, vocab_sizes, cat_cols, numeric_cols


def build_inputs(df, model, scaler, cat_cols, numeric_cols, clip_z=CLIP_Z):
    """Mirror predict_chunk and return raw logits so temperature can be applied later."""
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")
    df = df.replace([np.inf, -np.inf], np.nan)
    # Training and inference both feed this derived column to the model.
    if SRC_PORT_RANGE_COL not in df.columns:
        df = derive_src_port_range(df)
    for col in cat_cols:
        if col not in df.columns:
            df[col] = np.nan
    keep = df.dropna(subset=numeric_cols + cat_cols + [LABEL_COL])
    scaled = scaler.transform(keep[numeric_cols].to_numpy(dtype=np.float64))
    scaled = np.clip(scaled, -clip_z, clip_z)
    numeric_x = torch.tensor(scaled, dtype=torch.float32)
    cat_idx = {c: torch.tensor(keep[c].to_numpy(dtype=np.int64), dtype=torch.long)
               for c in cat_cols}
    labels = keep[LABEL_COL].to_numpy(dtype=np.int64)
    with torch.no_grad():
        logits = model(numeric_x, cat_idx).numpy().astype(np.float64)
    return numeric_x, cat_idx, labels, logits


def softmax(z, temperature=1.0):
    """Stable softmax for (N, K) logits with a scalar or per-class temperature.

    A vector divides each class's column by its own temperature; all-equal
    entries are equivalent to the scalar path for older calibrators.
    """
    if np.ndim(temperature) == 0:          # scalar (legacy)
        z = z / max(float(temperature), 1e-6)
    else:
        t = np.asarray(temperature, dtype=np.float64).reshape(1, -1)
        z = z / np.clip(t, 1e-6, None)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_per_class_temperatures(z, y, temps=(0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0,
                                            6.0, 8.0, 12.0, 16.0),
                             n_bins=15):
    """Fit one temperature per class by grid-searching top-1 ECE.

    Greedy per-class fitting approximates a joint search, which is combinatorial
    and overfits on a sample. Returns a length-K vector.
    """
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y).ravel()
    n, k = z.shape
    ts = np.ones(k, dtype=np.float64)
    for c in range(k):
        mask = (z.argmax(axis=1) == c)
        if mask.sum() < 5:        # too few top-1 rows to fit a stable T
            continue
        best_t, best_e = 1.0, None
        for t in temps:
            e = ece(y[mask], softmax(z[mask], t), n_bins)
            if best_e is None or e < best_e:
                best_t, best_e = t, e
        ts[c] = best_t
    return ts


def scalar_from_per_class(temperatures):
    """Geometric mean of the per-class temperatures, for scalar-only consumers.

    It preserves the vector's average logit scale; an all-equal vector maps to
    that shared value.
    """
    import math
    return float(math.exp(np.mean(np.log(np.clip(temperatures, 1e-6, None)))))


def ece(y_true, probs, n_bins=15):
    """Expected calibration error on the top-1 (float, 0..1)."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)
    edges = np.linspace(0, 1, n_bins + 1)
    n = len(conf)
    e = 0.0
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            e += (m.sum() / n) * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(ARTIFACTS / "flow_model" / "intrusion_detection_model.pth"))
    parser.add_argument("--scaler", default=str(ARTIFACTS / "flow_model" / "scaler.pkl"))
    parser.add_argument("--vocab", default=str(ARTIFACTS / "flow_model" / "vocab_sizes.pkl"))
    parser.add_argument("--label-mapping", default=str(ARTIFACTS / "flow_model" / "label_mapping.pkl"))
    parser.add_argument("--test-data", default=str(DATA / "test_data.csv"))
    parser.add_argument("--out", default=str(ARTIFACTS / "flow_model" / "calibrator.pkl"))
    parser.add_argument("--fit-fraction", type=float, default=0.5,
                        help="Fraction of the test split used to fit T; the rest "
                             "is held out to report raw vs. calibrated ECE/acc.")
    parser.add_argument("--max-rows", type=int, default=250_000,
                        help="Cap on rows read (0 = all); keeps memory bounded.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bins", type=int, default=15, help="ECE bin count.")
    args = parser.parse_args()

    model, label_mapping, scaler, vocab_sizes, cat_cols, numeric_cols = \
        load_model_artifacts(args)
    n_classes = len(label_mapping)

    print(f"Loading {args.test_data} ...")
    df = pd.read_csv(args.test_data)
    validate_feature_profile(
        scaler, df.columns, cat_cols=cat_cols, ip_cols=IP_COLS,
        label_col=LABEL_COL, context="scaler.pkl vs calibration data",
    )
    if args.max_rows and len(df) > args.max_rows:
        df = df.iloc[:args.max_rows]
    print(f"  {len(df):,} rows, {len(numeric_cols)} numeric features, "
          f"{n_classes} classes")

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(df))
    n_fit = int(len(df) * args.fit_fraction)
    fit_df, hold_df = df.iloc[order[:n_fit]], df.iloc[order[n_fit:]]

    print(f"\nBuilding model inputs  (fit {len(fit_df):,} / hold {len(hold_df):,}) ...")
    _, _, fit_y, fit_z = build_inputs(fit_df, model, scaler, cat_cols, numeric_cols)
    _, _, hold_y, hold_z = build_inputs(hold_df, model, scaler, cat_cols, numeric_cols)

    # T = 1 is the identity; T > 1 flattens a saturated distribution.
    temps = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]
    best_t, best_ece = 1.0, None
    print("\nGrid-searching temperature on the fit slice (ECE of top-1):")
    for t in temps:
        probs = softmax(fit_z, t)
        e = ece(fit_y, probs, args.bins)
        mark = ""
        if best_ece is None or e < best_ece:
            best_ece, best_t = e, t
            mark = "  <- best"
        print(f"  T={t:5.2f}   ECE={e:7.4f}   mean conf={probs.max(1).mean():7.4f}{mark}")

    print(f"\nFitted temperature T = {best_t}")

    # Keep the global T alongside the per-class vector for older consumers.
    per_class_t = fit_per_class_temperatures(fit_z, fit_y, temps=tuple(temps),
                                             n_bins=args.bins)
    scalar_from_vector = scalar_from_per_class(per_class_t)
    print(f"\nFitted per-class temperatures (geo-mean scalar = {scalar_from_vector:.3g}):")
    print("  " + ", ".join(f"{label_mapping[c]}={per_class_t[c]:.2f}" for c in range(n_classes)))

    print("\nHeld-out evaluation (the number to trust):")
    for name, t in (("raw", 1.0),
                    ("calibrated (global T)", best_t),
                    ("calibrated (per-class)", per_class_t)):
        probs = softmax(hold_z, t)
        pred = probs.argmax(axis=1)
        acc = float((pred == hold_y).mean())
        conf = probs.max(axis=1)
        e = ece(hold_y, probs, args.bins)
        print(f"  {name:<24} top-1 acc {acc:8.3%}   ECE {e:8.4f}   "
              f"mean conf {conf.mean():7.4f}   min conf {conf.min():7.4f}   "
              f"share>0.7 {(conf > 0.7).mean():7.1%}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "type": "temperature",
        # Kept so scalar-only consumers keep working when the vector is present.
        "temperature": float(best_t),
        # predict_chunk prefers this when its length matches the class count.
        "temperatures": per_class_t.tolist(),
        "temperature_classes": [label_mapping[c] for c in range(n_classes)],
        "clip_z": CLIP_Z,
        "label_mapping": label_mapping,
        "source": "test_data.csv",
        "fit_rows": int(len(fit_df)),
        "hold_rows": int(len(hold_df)),
    }, out)
    print(f"\nSaved calibrator -> {out}")


if __name__ == "__main__":
    main()
