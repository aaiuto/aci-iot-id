"""Honest seven-method calibration comparison (CNN per-flow model).

Re-fits every method in the report's calibration comparison on the corpus's
train captures (disjoint from the 455-capture holdout), then scores each on
the 455-capture holdout with the eval's protocol. Produces the honest table
the report reports.

Methods (same as the report's comparison, documented here so the numbers are
reproducible):
  raw              softmax(z, 1.0)
  shared temperature  softmax(z, T), T grid-searched on train (ECE)
  per-class temperature  per-class T vector grid-searched on train, times the
                     global scalar (the deployed honest temperature design)
  shared Platt     one logistic regression on the concatenated (z_c, y==c)
                  pairs — one sigmoid shared by all classes
  shared isotonic  one isotonic regression on the same concatenated pairs —
                  one step curve shared by all classes
  per-class Platt  one logistic regression per class (the deployed design)
  per-class isotonic  one isotonic regression per class

All methods are fit on the train sample only; nothing scored is used to fit.
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import eval_pcap_flows as EPF
import run_live_flows as RLF
from calibrate_model import ece, softmax
from eval_pcap_flows import _flow_ids_from_df, load_cnn_scapy_artifacts

DATA = RLF.DATA
DEFAULT_SCAPY_CNN_DIR = ARTIFACTS / "scapy_cnn_v2"
DEFAULT_HOLDOUT = DATA / "eval_holdout_v2.json"
DEFAULT_OUT = DATA / "outputs" / "honest_methods_comparison.json"

TEMPS = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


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


def load_cnn_artifacts(args):
    arts_args = argparse.Namespace(
        scapy_model_dir=None,
        mirror_model=None,
        scapy_cnn_dir=str(args.scapy_model_dir),
        mirror_cnn="artifacts/flow_model/window_pcap_model_dst_cnn_v2.pth",
    )
    arts = EPF.load_artifacts(arts_args)["scapy_cnn"]
    return arts


def full_artifacts(args):
    arts_args = argparse.Namespace(
        scapy_model_dir=None,
        mirror_model=None,
        scapy_cnn_dir=str(args.scapy_model_dir),
        mirror_cnn="artifacts/flow_model/window_pcap_model_dst_cnn_v2.pth",
    )
    return EPF.load_artifacts(arts_args)


def build_logits(arts, df, seq_len):
    model = arts["model"]
    scaler = arts["scaler"]
    cat_mappings = arts["cat_maps"]
    numeric_cols = arts["numeric_cols"]
    cat_cols = arts["cat_cols"]
    labels = arts["labels"]
    device = next(model.parameters()).device

    fids = pd.Series(_flow_ids_from_df(df), index=df.index)
    payload_dict = {}
    for fid, raw in zip(fids, df["_payload_bytes"].to_numpy()):
        if not raw:
            continue
        payload_dict[fid] = __import__(
            "data_prep.cnn_dataset", fromlist=["bytes_to_tensor"]).bytes_to_tensor(bytes(raw), seq_len)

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
    return logits[ok], labels_idx[ok], names


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scapy-model-dir", type=Path, default=DEFAULT_SCAPY_CNN_DIR)
    p.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--seed", type=int, default=20261121)
    p.add_argument("--bins", type=int, default=15)
    args = p.parse_args()

    arts = load_cnn_artifacts(args)
    seq_len = arts["cnn_input_len"]

    # --- train sample (1,498 train captures, disjoint from holdout) ---
    full_arts = full_artifacts(args)
    holdout = EPF.load_json(args.holdout)
    train_files = {
        pcap: dict(entry, split="holdout")
        for pcap, entry in holdout["files"].items()
        if entry.get("split") == "train" and Path(entry["fragment"]).exists()
    }
    train_holdout = {**holdout, "files": train_files}
    sample_args = argparse.Namespace(
        holdout=str(args.holdout), out_dir="/tmp/honest_methods_cache",
        cap_per_class=10_000, seed=args.seed, window_s=5.0, max_window_flows=5_000,
        labels=None,
    )
    print("building train sample ...")
    train_df, _ = EPF.build_sample(train_holdout, full_arts, sample_args)
    print(f"train sample: {len(train_df):,} rows")
    z_train, y_train, names = build_logits(arts, train_df, seq_len)

    # --- holdout sample (cached, same protocol) ---
    args_eval = EPF.parse_args([
        "evaluate", "--holdout", str(args.holdout),
        "--out-dir", "/tmp/honest_methods_cache",
        "--scapy-cnn-dir", str(args.scapy_model_dir),
        "--mirror-cnn", "artifacts/flow_model/window_pcap_model_dst_cnn_v2.pth",
    ])
    cache = EPF.sample_cache_path(args_eval)
    hold_df, _ = EPF.load_sample_cache(cache, args_eval)
    print(f"holdout sample: {len(hold_df):,} rows")
    z_hold, y_hold, _ = build_logits(arts, hold_df, seq_len)

    n_classes = z_hold.shape[1]
    print(f"train logits {z_train.shape}, holdout logits {z_hold.shape}")

    # --- fit + score each method on the holdout ---
    results = {}

    def score(probs):
        pred = probs.argmax(axis=1)
        return {
            "accuracy": float((pred == y_hold).mean()),
            "ece": float(ece(y_hold, probs, args.bins)),
            "attack_f1": float(attack_f1(pred, y_hold, names)),
            "macro13": float(np.mean([f1_bin(y_hold, pred, c) for c in range(n_classes)])),
        }

    # 1. raw
    results["raw scores (no rescaling)"] = score(softmax(z_hold, 1.0))

    # 2. shared temperature
    best_t, best_e = 1.0, None
    for t in TEMPS:
        e = ece(y_train, softmax(z_train, t), args.bins)
        if best_e is None or e < best_e:
            best_t, best_e = t, e
    print(f"shared temperature: T={best_t} (train ECE {best_e:.4f})")
    results["one shared temperature"] = score(softmax(z_hold, best_t))

    # 3. per-class temperature (global scalar x per-class vector, the deployed design)
    best_scalar, best_scalar_ece = 1.0, None
    for t in TEMPS:
        e = ece(y_train, softmax(z_train, t), args.bins)
        if best_scalar_ece is None or e < best_scalar_ece:
            best_scalar, best_scalar_ece = t, e
    per_class_t = np.ones(n_classes, dtype=np.float64)
    for c in range(n_classes):
        mask = (z_train.argmax(axis=1) == c)
        if mask.sum() < 5:
            continue
        best_tc, best_ec = 1.0, None
        for t in TEMPS:
            e = ece(y_train[mask], softmax(z_train[mask], t), args.bins)
            if best_ec is None or e < best_ec:
                best_tc, best_ec = t, e
        per_class_t[c] = best_tc
    tvec = (per_class_t * best_scalar).reshape(1, -1)
    probs = softmax(z_hold / tvec, 1.0)
    results["per-class temperature"] = score(probs)
    print(f"per-class temperature: scalar {best_scalar}, vector {per_class_t}")

    # 4. shared Platt (one sigmoid on the concatenated (z_c, y==c) pairs)
    zs, ys = [], []
    for c in range(n_classes):
        zs.append(z_train[:, c])
        ys.append((y_train == c).astype(np.int64))
    Z = np.concatenate(zs).reshape(-1, 1)
    Y = np.concatenate(ys)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(Z, Y)
    a, b = float(clf.coef_[0][0]), float(clf.intercept_[0])
    p_shared = np.zeros_like(z_hold)
    for c in range(n_classes):
        p_shared[:, c] = sigmoid(a * z_hold[:, c] + b)
    p_shared = np.clip(p_shared, 1e-6, None)
    p_shared /= p_shared.sum(axis=1, keepdims=True)
    results["one Platt fit for all classes"] = score(p_shared)
    print(f"shared Platt: a={a:.3f} b={b:.3f}")

    # 5. shared isotonic (one step curve on the concatenated pairs)
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(Z.ravel(), Y)
    p_iso = np.zeros_like(z_hold)
    for c in range(n_classes):
        p_iso[:, c] = iso.predict(z_hold[:, c])
    p_iso = np.clip(p_iso, 1e-6, None)
    p_iso /= p_iso.sum(axis=1, keepdims=True)
    results["one isotonic fit for all classes"] = score(p_iso)

    # 6. per-class Platt (deployed design)
    platt = {}
    for c in range(n_classes):
        y_c = (y_train == c).astype(np.int64)
        if y_c.sum() < 10 or (y_c == 0).sum() < 10:
            platt[names[c]] = None
            continue
        clf = LogisticRegression(max_iter=1000)
        clf.fit(z_train[:, c].reshape(-1, 1), y_c)
        platt[names[c]] = [float(clf.coef_[0][0]), float(clf.intercept_[0])]
    raw = softmax(z_hold, 1.0)
    p_platt = np.zeros_like(z_hold)
    for c, name in enumerate(names):
        params = platt.get(name)
        p_platt[:, c] = sigmoid(params[0] * z_hold[:, c] + params[1]) if params is not None else raw[:, c]
    p_platt = np.clip(p_platt, 1e-6, None)
    p_platt /= p_platt.sum(axis=1, keepdims=True)
    results["per-class Platt"] = score(p_platt)

    # 7. per-class isotonic
    p_cls_iso = np.zeros_like(z_hold)
    for c in range(n_classes):
        y_c = (y_train == c).astype(np.int64)
        if y_c.sum() < 10 or (y_c == 0).sum() < 10:
            p_cls_iso[:, c] = raw[:, c]
            continue
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(z_train[:, c], y_c)
        p_cls_iso[:, c] = iso.predict(z_hold[:, c])
    p_cls_iso = np.clip(p_cls_iso, 1e-6, None)
    p_cls_iso /= p_cls_iso.sum(axis=1, keepdims=True)
    results["per-class isotonic"] = score(p_cls_iso)

    print("\n=== honest seven-method comparison (fit on train, scored on holdout) ===")
    print(f"{'Method':40s} {'Acc':>7s} {'ECE':>7s} {'AttackF1':>9s} {'Macro13':>8s}")
    for name, r in results.items():
        print(f"{name:40s} {r['accuracy']:7.2%} {r['ece']:7.4f} {r['attack_f1']:9.4f} {r['macro13']:8.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"methods": results, "n_train": int(z_train.shape[0]), "n_hold": int(z_hold.shape[0]),
                 "seed": int(args.seed)}, args.out)
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
