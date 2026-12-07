"""Fit a per-class temperature calibrator for the CNN scapy model.

Same protocol as calibrate_scapy.py: replay the held-out eval predictions
through the CNN model to recover raw logits, split fit/hold by rows,
grid-search ECE over the fit slice, then fit per-class temperatures.
Payload bytes are re-derived from the ACI-IoT payload CSV (same join as the
trainer). Writes a calibrator.pkl beside the CNN artifacts; the deployed
scapy_model directory is never touched.
"""
import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

import run_live_flows as RLF
from calibrate_model import ece, fit_per_class_temperatures, scalar_from_per_class, softmax
from data_prep.cnn_dataset import build_payload_dict, bytes_to_tensor
from eval_pcap_flows import _flow_ids_from_df, load_cnn_scapy_artifacts

DATA = RLF.DATA
ARTIFACTS = RLF.ARTIFACTS
DEFAULT_PREDICTIONS = DATA / "outputs" / "pcap_flow_eval_cnn_ab" / "predictions.parquet"
DEFAULT_PAYLOAD_CSV = DATA / "ACI-IoT" / "ACI-IoT-2023-Payload.csv"
TEMPS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)


def build_logits(args):
    """Return (raw logits, integer labels, label mapping) for held-out rows."""
    arts = load_cnn_scapy_artifacts(args.scapy_model_dir)
    model = arts["model"]
    scaler = arts["scaler"]
    cat_mappings = arts["cat_maps"]
    numeric_cols = arts["numeric_cols"]
    cat_cols = arts["cat_cols"]
    labels = arts["labels"]
    seq_len = arts["cnn_input_len"]
    device = next(model.parameters()).device

    print(f"Loading {args.predictions} ...")
    df = pd.read_parquet(args.predictions)
    fids = pd.Series(_flow_ids_from_df(df), index=df.index)
    if "_payload_bytes" in df.columns:
        payload_dict = {}
        for fid, raw in zip(fids, df["_payload_bytes"].to_numpy()):
            if not raw:
                continue
            payload_dict[fid] = bytes_to_tensor(bytes(raw), seq_len)
        print(f"  {len(payload_dict):,} payload flows (from _payload_bytes)")
    else:
        payload_dict = build_payload_dict(
            args.payload_csv, flow_ids=list(np.unique(fids)), seq_len=seq_len,
            sample_nrows=(args.sample_packets or None))
        print(f"  {len(payload_dict):,} payload flows")

    # Reproduce the trainer/eval preprocessing so the forward pass matches.
    work = df.replace([np.inf, -np.inf], np.nan)
    if RLF.SRC_PORT_RANGE_COL not in work.columns:
        work = RLF.derive_src_port_range(work)
    for col in cat_cols:
        work[col] = work[col].map(cat_mappings[col]).fillna(0).astype("int64")
    keep = work.dropna(subset=numeric_cols + cat_cols)
    keep_fids = fids.loc[keep.index].to_numpy()

    x = np.clip(scaler.transform(keep[numeric_cols]),
                -RLF.SCAPY_CLIP_Z, RLF.SCAPY_CLIP_Z).astype(np.float32)
    payloads = np.zeros((len(keep), seq_len), dtype=np.uint8)
    n_hits = 0
    for i, fid in enumerate(keep_fids):
        p = payload_dict.get(fid)
        if p is not None:
            arr = p.numpy() if hasattr(p, "numpy") else np.asarray(p)
            payloads[i] = arr[:seq_len] if len(arr) >= seq_len else np.pad(arr, (0, seq_len - len(arr)))
            n_hits += 1
    print(f"  payload coverage: {n_hits:,}/{len(keep):,}")

    cats = {c: torch.tensor(keep[c].to_numpy(np.int64), device=device) for c in cat_cols}
    x_t = torch.tensor(x, dtype=torch.float32, device=device)
    p_t = torch.tensor(payloads, dtype=torch.uint8, device=device)
    with torch.no_grad():
        logits = model(x_t, cats, p_t).cpu().numpy().astype(np.float64)

    names = list(labels)
    labels_idx = pd.Categorical(keep["Label"], categories=names).codes
    ok = labels_idx >= 0
    print(f"  {ok.sum():,} usable rows, {logits.shape[1]} classes")
    return logits[ok], labels_idx[ok], names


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
    p.add_argument("--scapy-model-dir", type=Path, default=ARTIFACTS / "scapy_cnn_v2")
    p.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    p.add_argument("--payload-csv", type=Path, default=DEFAULT_PAYLOAD_CSV)
    p.add_argument("--sample-packets", type=int, default=0,
                   help="if >0, only process the first N payload packets")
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
    for i, name in enumerate(label_mapping):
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
        "temperature_classes": list(label_mapping),
        "clip_z": RLF.SCAPY_CLIP_Z,
        "source": str(args.predictions),
        "fit_rows": int(len(fit_z)),
        "hold_rows": int(len(hold_z)),
    }, args.out)
    print(f"\nSaved CNN scapy calibrator -> {args.out}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
