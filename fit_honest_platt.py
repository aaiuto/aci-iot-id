"""Fit an honest per-class Platt calibrator on the corpus's TRAIN captures.

The deployed calibrator_platt.pkl is fit on 203 of the 455 holdout captures,
so scoring the holdout with it is optimistic — the calibrator saw part of the
eval data. This script fits a fresh per-class Platt calibrator on the 2,604
train captures (disjoint from the holdout) using the same sample protocol as
the eval, so it can be honestly applied to the 455-capture holdout.

The calibrator is written to a NEW file under Datasets/outputs/ (the deployed
calibrator_platt.pkl beside the CNN artifacts is never touched).
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import eval_pcap_flows as EPF
import run_live_flows as RLF
from calibrate_model import ece, softmax
from eval_pcap_flows import _flow_ids_from_df, load_cnn_scapy_artifacts
from taxonomy import TAXONOMY_13

DATA = RLF.DATA
DEFAULT_SCAPY_CNN_DIR = DATA / "real-data-idle" / "scapy_cnn_model_v2"
DEFAULT_HOLDOUT = DATA / "eval_holdout_v2.json"
DEFAULT_OUT = DATA / "outputs" / "honest_platt_calibrator.pkl"


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def platt_probs(z, platt, names):
    p = np.zeros_like(z)
    raw = softmax(z, 1.0)
    for c, name in enumerate(names):
        params = platt.get(name)
        if params is not None:
            a, b = params
            p[:, c] = sigmoid(a * z[:, c] + b)
        else:
            p[:, c] = raw[:, c]
    p = np.clip(p, 1e-6, None)
    return p / p.sum(axis=1, keepdims=True)


def attack_f1(pred, y, names):
    is_attack = np.array([names[i] != "Benign" for i in y])
    pred_attack = np.array([names[i] != "Benign" for i in pred])
    tp = int((is_attack & pred_attack).sum())
    fp = int((~is_attack & pred_attack).sum())
    fn = int((is_attack & ~pred_attack).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def f1_bin(y_true, pred, c):
    t = (y_true == c).astype(np.int64)
    pr = (pred == c).astype(np.int64)
    tp = int((t & pr).sum())
    fp = int((~t & pr).sum())
    fn = int((t & ~pr).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scapy-model-dir", type=Path, default=DEFAULT_SCAPY_CNN_DIR)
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
        scapy_model_dir=None,
        mirror_model=None,
        scapy_cnn_dir=str(args.scapy_model_dir),
        mirror_cnn="Datasets/window_pcap_model_dst_cnn_v2.pth",
    )
    full_arts = EPF.load_artifacts(arts_args)
    arts = full_arts["scapy_cnn"]
    model = arts["model"]
    scaler = arts["scaler"]
    cat_mappings = arts["cat_maps"]
    numeric_cols = arts["numeric_cols"]
    cat_cols = arts["cat_cols"]
    labels = arts["labels"]
    seq_len = arts["cnn_input_len"]
    device = next(model.parameters()).device

    sample_args = argparse.Namespace(
        holdout=str(args.holdout),
        out_dir="/tmp/honest_platt_cache",
        cap_per_class=args.cap_per_class,
        seed=args.seed,
        window_s=5.0,
        max_window_flows=5_000,
        labels=None,
    )
    print("building train sample (same protocol as the eval) ...")
    df, manifest = EPF.build_sample(train_holdout, full_arts, sample_args)
    print(f"train sample: {len(df):,} rows, {df['_pcap'].nunique()} pcaps")

    fids = pd.Series(_flow_ids_from_df(df), index=df.index)
    payload_dict = {}
    for fid, raw in zip(fids, df["_payload_bytes"].to_numpy()):
        if not raw:
            continue
        payload_dict[fid] = __import__(
            "data_prep.cnn_dataset", fromlist=["bytes_to_tensor"]).bytes_to_tensor(bytes(raw), seq_len)
    print(f"  {len(payload_dict):,} payload flows (from _payload_bytes)")

    work = df.replace([np.inf, -np.inf], np.nan)
    if RLF.SRC_PORT_RANGE_COL not in work.columns:
        work = RLF.derive_src_port_range(work)
    for col in cat_cols:
        work[col] = work[col].map(cat_mappings[col]).fillna(0).astype("int64")
    keep = work.dropna(subset=numeric_cols + cat_cols)
    keep_fids = fids.loc[keep.index].to_numpy()
    keep_pcaps = df["_pcap"].loc[keep.index].to_numpy()

    x = np.clip(scaler.transform(keep[numeric_cols]),
                -RLF.SCAPY_CLIP_Z, RLF.SCAPY_CLIP_Z).astype(np.float32)
    payloads = np.zeros((len(keep), seq_len), dtype=np.uint8)
    for i, fid in enumerate(keep_fids):
        p = payload_dict.get(fid)
        if p is not None:
            arr = p.numpy() if hasattr(p, "numpy") else np.asarray(p)
            payloads[i] = arr[:seq_len] if len(arr) >= seq_len else np.pad(arr, (0, seq_len - len(arr)))

    cats = {c: torch.tensor(keep[c].to_numpy(np.int64), device=device) for c in cat_cols}
    x_t = torch.tensor(x, dtype=torch.float32, device=device)
    p_t = torch.tensor(payloads, dtype=torch.uint8, device=device)
    with torch.no_grad():
        logits = model(x_t, cats, p_t).cpu().numpy().astype(np.float64)

    names = list(labels)
    labels_idx = pd.Categorical(keep["Label"], categories=names).codes
    ok = labels_idx >= 0
    print(f"  {ok.sum():,} usable rows, {logits.shape[1]} classes")
    z = logits[ok]
    y = labels_idx[ok]
    pcaps = keep_pcaps[ok]

    # --- per-class Platt fit on the train sample ---
    platt = {}
    for c, name in enumerate(names):
        y_c = (y == c).astype(np.int64)
        if y_c.sum() < 10 or (y_c == 0).sum() < 10:
            platt[name] = None
            print(f"  {name:22s} uncalibratable (fit {int(y_c.sum()):,})")
            continue
        clf = LogisticRegression(max_iter=1000)
        clf.fit(z[:, c].reshape(-1, 1), y_c)
        platt[name] = [float(clf.coef_[0][0]), float(clf.intercept_[0])]
        print(f"  {name:22s} a={clf.coef_[0][0]:.3f} b={clf.intercept_[0]:.3f}")

    # --- diagnostics on the fit sample (for the record) ---
    probs = platt_probs(z, platt, names)
    pred = probs.argmax(axis=1)
    acc = float((pred == y).mean())
    macro = float(np.mean([f1_bin(y, pred, c) for c in range(z.shape[1])]))
    a_f1 = attack_f1(pred, y, names)
    e = ece(y, probs, args.bins)
    print(f"\nTrain-sample self-fit: acc {acc:7.3%}  macro F1 {macro:7.4f}  attack F1 {a_f1:7.4f}  ECE {e:7.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "type": "platt",
        "platt_classes": platt,
        "temperature_classes": list(names),
        "source": "fit_honest_platt.py",
        "method": "per_class_platt",
        "fit_rows": int(ok.sum()),
        "n_fit_pcaps": int(pd.Series(pcaps).nunique()),
        "seed": int(args.seed),
        "honest_holdout": None,
        "note": "fit on corpus train captures (disjoint from the eval holdout)",
    }, args.out)
    print(f"\nSaved honest Platt calibrator -> {args.out}")


if __name__ == "__main__":
    main()
