"""Fit a per-class Platt calibrator for the CNN scapy model (pcap-disjoint).

Honest re-fit replacing the deployed row-split temperature calibrator:
replays the held-out eval sample through the deployed CNN scapy artifacts,
splits the pcaps pcap-disjointly (fit pcaps never overlap holdout pcaps),
fits per-class Platt scaling (sigmoid on the class logit) on the fit half,
and evaluates ECE / accuracy / macro F1 / attack F1 on the holdout half.

Writes a NEW calibrator_platt.pkl beside the CNN artifacts; the deployed
calibrator.pkl (temperature) is never touched. The deployed path prefers
calibrator_platt.pkl when it exists, falling back to calibrator.pkl.
"""
import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

import eval_pcap_flows as EPF
import run_live_flows as RLF
from calibrate_model import ece, softmax
from eval_pcap_flows import _flow_ids_from_df, load_cnn_scapy_artifacts

DATA = RLF.DATA
ARTIFACTS = RLF.ARTIFACTS
DEFAULT_SCAPY_CNN_DIR = ARTIFACTS / "scapy_cnn_v2"
DEFAULT_HOLDOUT = DATA / "eval_holdout_v2.json"


def build_logits(args):
    """Return (logits, labels, label names, pcap ids) for the sample rows."""
    arts = load_cnn_scapy_artifacts(args.scapy_model_dir)
    model = arts["model"]
    scaler = arts["scaler"]
    cat_mappings = arts["cat_maps"]
    numeric_cols = arts["numeric_cols"]
    cat_cols = arts["cat_cols"]
    labels = arts["labels"]
    seq_len = arts["cnn_input_len"]
    device = next(model.parameters()).device

    args_eval = EPF.parse_args([
        "evaluate",
        "--holdout", str(args.holdout),
        "--out-dir", "/tmp/calibrate_platt_cache",
        "--scapy-cnn-dir", str(args.scapy_model_dir),
        "--mirror-cnn", "artifacts/flow_model/window_pcap_model_dst_cnn_v2.pth",
    ])
    cache = EPF.sample_cache_path(args_eval)
    cached = EPF.load_sample_cache(cache, args_eval)
    df, manifest = cached
    print(f"sample: {len(df):,} rows, {df['_pcap'].nunique()} pcaps")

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
    return logits[ok], labels_idx[ok], names, keep_pcaps[ok]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def platt_probs(z, platt, names):
    """Per-class Platt probabilities (renormalized); raw softmax fallback."""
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


def _f1_bin(y_true, pred, c):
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
    p.add_argument("--out", type=Path, default=None,
                   help="default: <scapy-model-dir>/calibrator_platt.pkl")
    p.add_argument("--seed", type=int, default=20261127)
    p.add_argument("--bins", type=int, default=15)
    args = p.parse_args()
    args.out = args.out or args.scapy_model_dir / "calibrator_platt.pkl"

    z, y, names, pcaps = build_logits(args)

    # --- pcap-disjoint split (fit pcaps never overlap hold pcaps) ---
    # The sample is capped per class and some classes are single-pcap
    # (ICMP Flood, SYN Flood), so the holdout cannot be class-balanced:
    # single-pcap classes land entirely in one half. The split is global
    # (pcap-count 50/50, ~53/47 rows) so the row mix is as close to 50/50 as
    # a pcap-disjoint protocol can be with this sample; single-pcap classes
    # are reported as uncalibratable (raw-softmax fallback) in the holdout.
    pcapl = np.unique(pcaps)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(pcapl))
    half = len(pcapl) // 2
    fit_pcaps = set(pcapl[order[:half]])
    hold_mask = np.array([pc not in fit_pcaps for pc in pcaps])
    fit_mask = ~hold_mask
    n_fit_pcaps = len(fit_pcaps)
    print(f"\npcap-disjoint split: {n_fit_pcaps} fit pcaps "
          f"({fit_mask.sum():,} rows) | {len(pcapl) - n_fit_pcaps} hold pcaps "
          f"({hold_mask.sum():,} rows)")
    per_class_fit = {c: int(((fit_mask) & (y == c)).sum()) for c in range(len(names))}
    per_class_hold = {c: int(((~fit_mask) & (y == c)).sum()) for c in range(len(names))}
    for c, name in enumerate(names):
        print(f"  {name:22s} fit {per_class_fit[c]:6,}  hold {per_class_hold[c]:6,}")

    z_fit, y_fit = z[fit_mask], y[fit_mask]
    z_hold, y_hold = z[hold_mask], y[hold_mask]

    # --- per-class Platt fit on the fit half ---
    platt = {}
    for c, name in enumerate(names):
        y_c = (y_fit == c).astype(np.int64)
        if y_c.sum() < 10 or (y_c == 0).sum() < 10:
            platt[name] = None
            continue
        clf = LogisticRegression(max_iter=1000)
        clf.fit(z_fit[:, c].reshape(-1, 1), y_c)
        platt[name] = [float(clf.coef_[0][0]), float(clf.intercept_[0])]
        print(f"  {name:20s} a={clf.coef_[0][0]:.3f} b={clf.intercept_[0]:.3f}")

    # --- honest evaluation on the holdout half ---
    probs_hold = platt_probs(z_hold, platt, names)
    pred_hold = probs_hold.argmax(axis=1)
    acc = float((pred_hold == y_hold).mean())
    macro_f1 = float(np.mean([_f1_bin(y_hold, pred_hold, c) for c in range(z_hold.shape[1])]))
    a_f1 = attack_f1(pred_hold, y_hold, names)
    e = ece(y_hold, probs_hold, args.bins)
    conf = probs_hold.max(axis=1)
    print(f"\nHoldout (pcap-disjoint) honest numbers:")
    print(f"  accuracy {acc:7.3%}   macro F1 {macro_f1:7.4f}   attack F1 {a_f1:7.4f}")
    print(f"  ECE {e:7.4f}   mean conf {conf.mean():7.4f}   share>0.7 {(conf > 0.7).mean():6.1%}")

    # --- baseline raw for the record ---
    probs_raw = softmax(z_hold, 1.0)
    pred_raw = probs_raw.argmax(axis=1)
    print(f"\nRaw softmax holdout: acc {float((pred_raw == y_hold).mean()):7.3%}   "
          f"macro F1 {float(np.mean([_f1_bin(y_hold, pred_raw, c) for c in range(z_hold.shape[1])])):7.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "type": "platt",
        "platt_classes": platt,
        "temperature_classes": list(names),
        "source": "calibrate_scapy_cnn_platt.py",
        "method": "per_class_platt",
        "fit_rows": int(fit_mask.sum()),
        "hold_rows": int(hold_mask.sum()),
        "n_fit_pcaps": int(n_fit_pcaps),
        "n_hold_pcaps": int(len(np.unique(pcaps)) - n_fit_pcaps),
        "seed": int(args.seed),
        "honest_holdout": {
            "accuracy": acc,
            "macro_f1": macro_f1,
            "attack_f1": a_f1,
            "ece": e,
            "mean_conf": float(conf.mean()),
        },
    }, args.out)
    print(f"\nSaved Platt calibrator -> {args.out}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
