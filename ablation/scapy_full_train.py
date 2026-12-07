#!/usr/bin/env python3
"""13-class scapy trainer that excludes the versioned holdout and uses a pcap-disjoint validation split.

Writes only under --out-dir; the deployed artifact directory is never touched.
Per-pcap capping precedes per-class capping so one large capture cannot dominate the gradient.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))

from data_prep.heldout_sampling import (  # noqa: E402
    fragment_file_column, holdout_pcap_set, internal_split, load_holdout,
    sample_fragment,
)
from model import SimpleNN  # noqa: E402
from taxonomy import TAXONOMY_13  # noqa: E402

DATA = ROOT / "Datasets"
ARTIFACTS = ROOT / "artifacts"
DEFAULT_FRAG_ROOT = DATA / "real-data" / "window-training" / "flows"
DEFAULT_LAYOUT = DATA / "real-data" / "pcap_training_layout.json"
DEFAULT_OUT = DATA / "real-data-idle" / "scapy_model"

CAT_COLS = ["Src Port", "Dst Port", "Protocol"]
IDLE_COLS = ["Idle Mean", "Idle Std", "Idle Max", "Idle Min"]
SUBFLOW = ["Subflow Fwd Packets", "Subflow Fwd Bytes",
           "Subflow Bwd Packets", "Subflow Bwd Bytes"]
EXCLUDE_NUM = {"_t0", "_tlast"} | set(SUBFLOW)


def macro13(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro F1 over 13 classes, accepting int codes or string labels.

    Int inputs match the class index so codes are never compared to string labels.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    total = 0.0
    for i, lab in enumerate(TAXONOMY_13):
        t = y_true == (i if y_true.dtype.kind in "iu" else lab)
        p = y_pred == (i if y_pred.dtype.kind in "iu" else lab)
        tp = int((t & p).sum())
        prec = tp / int(p.sum()) if p.sum() else 0.0
        rec = tp / int(t.sum()) if t.sum() else 0.0
        total += 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return total / len(TAXONOMY_13)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frag-root", default=str(DEFAULT_FRAG_ROOT))
    ap.add_argument("--holdout", default=str(DATA / "eval_holdout_v2.json"))
    ap.add_argument("--layout", default=str(DEFAULT_LAYOUT))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--per-pcap-cap", type=int, default=5_000)
    ap.add_argument("--per-class-cap", type=int, default=25_000)
    ap.add_argument("--val-cap", type=int, default=5_000)
    ap.add_argument("--val-fraction", type=float, default=0.10)
    ap.add_argument("--val-seed-label", default="tune-v13")
    ap.add_argument("--weight-power", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-benign-in-attack", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    holdout = load_holdout(args.holdout)
    excluded = holdout_pcap_set(holdout)
    val_pcaps = internal_split(holdout, args.val_fraction, args.val_seed_label)
    pcap_label = {rel: e["label"] for rel, e in holdout["files"].items()}
    print(f"[scapy] taxonomy={len(TAXONOMY_13)} holdout_excluded={len(excluded)} "
          f"internal_val={len(val_pcaps)}")

    layout = json.load(open(args.layout))
    num_cols = [c for c in layout["numeric_cols"] if c not in EXCLUDE_NUM]
    num_cols += [c for c in IDLE_COLS if c not in num_cols]
    vocab = {c: int(v) for c, v in layout["vocab_sizes"].items()}
    emb = {c: min(50, (v + 1) // 2) for c, v in vocab.items()}
    catmap = {k: {int(kk): int(vv) for kk, vv in v.items()}
              for k, v in layout["cat_mappings"].items()}
    name2code = {c: i for i, c in enumerate(TAXONOMY_13)}
    read_cols = num_cols + CAT_COLS + ["Label"]
    print(f"[scapy] profile: {len(num_cols)} numeric, vocab {vocab}")

    files = sorted(glob.glob(str(Path(args.frag_root) / "*" / "*.parquet")))
    buffers: dict[str, dict[str, list[pd.DataFrame]]] = {
        "train": defaultdict(list), "val": defaultdict(list)}
    totals: dict[str, dict[str, int]] = {"train": defaultdict(int), "val": defaultdict(int)}
    t0 = time.time()
    for n_file, path in enumerate(files, 1):
        rel = fragment_file_column(Path(path))
        if rel in excluded:
            continue
        part = sample_fragment(Path(path), read_cols, set(TAXONOMY_13),
                               args.per_pcap_cap, rng)
        if part.empty:
            continue
        if not args.keep_benign_in_attack:
            part = part[(part["Label"] != "Benign") |
                        (pcap_label.get(rel) == "Benign")]
        if part.empty:
            continue
        for col in CAT_COLS:
            v = vocab[col]
            part[col] = part[col].fillna(0).astype("int64").map(catmap[col])
            part[col] = part[col].fillna(0).clip(0, v - 1).astype("int64")
        part["y"] = part["Label"].map(name2code).astype("int64")
        bucket = "val" if rel in val_pcaps else "train"
        for lab, grp in part.groupby("y"):
            lab = int(lab)
            small = grp[num_cols + CAT_COLS + ["y"]]
            buffers[bucket][lab].append(small)
            totals[bucket][lab] += len(small)
            cap = args.val_cap if bucket == "val" else args.per_class_cap
            if totals[bucket][lab] > cap * 2:
                merged = pd.concat(buffers[bucket][lab], ignore_index=True)
                pick = rng.choice(len(merged), size=cap, replace=False)
                buffers[bucket][lab] = [merged.iloc[pick].reset_index(drop=True)]
                totals[bucket][lab] = cap
        if n_file % 250 == 0:
            print(f"  fragments {n_file}/{len(files)} ({time.time() - t0:.0f}s)", flush=True)

    def assemble(bucket: str):
        parts = []
        cap = args.val_cap if bucket == "val" else args.per_class_cap
        for lab in sorted(buffers[bucket]):
            df = pd.concat(buffers[bucket][lab], ignore_index=True)
            if len(df) > cap:
                pick = rng.choice(len(df), size=cap, replace=False)
                df = df.iloc[pick].reset_index(drop=True)
            parts.append(df)
        if not parts:
            raise RuntimeError(f"empty {bucket} split")
        df = pd.concat(parts, ignore_index=True)
        X = np.clip(df[num_cols].to_numpy(dtype=np.float32), -1e12, 1e12)
        cats = [df[c].to_numpy(dtype=np.int64) for c in CAT_COLS]
        return df, X, cats, df["y"].to_numpy(dtype=np.int64)

    tr_df, Xtr, cat_tr, ytr = assemble("train")
    va_df, Xva, cat_va, yva = assemble("val")
    print(f"[scapy] train {len(ytr):,} | val {len(yva):,} ({time.time() - t0:.0f}s)")
    print("  train mix:", {TAXONOMY_13[i]: int((ytr == i).sum())
                           for i in range(len(TAXONOMY_13)) if (ytr == i).sum()})

    scaler = StandardScaler()
    Xtr = np.clip(scaler.fit_transform(pd.DataFrame(Xtr, columns=num_cols)), -10, 10).astype(np.float32)
    Xva = np.clip(scaler.transform(pd.DataFrame(Xva, columns=num_cols)), -10, 10).astype(np.float32)

    counts = np.bincount(ytr, minlength=len(TAXONOMY_13)).astype(np.float64)
    counts = np.where(counts == 0, 1.0, counts)
    invf = len(ytr) / (len(TAXONOMY_13) * counts)
    weights = np.power(invf, args.weight_power)
    weights = weights / weights.mean()
    print("  weights:", {TAXONOMY_13[i]: round(float(weights[i]), 2)
                         for i in range(len(weights))})

    model = SimpleNN(len(num_cols), len(TAXONOMY_13), vocab, emb,
                     dropout_p=args.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32),
        label_smoothing=args.label_smoothing,
    )
    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(Xtr), *[torch.from_numpy(c) for c in cat_tr],
        torch.from_numpy(ytr))
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    Xva_t = torch.from_numpy(Xva)
    cat_va_t = {c: torch.from_numpy(v) for c, v in zip(CAT_COLS, cat_va)}

    def val_score() -> tuple[float, np.ndarray]:
        model.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(Xva_t), 4096):
                xb = Xva_t[s:s + 4096]
                cb = {c: v[s:s + 4096] for c, v in cat_va_t.items()}
                preds.append(model(xb, cb).argmax(1).numpy())
        model.train()
        pp = np.concatenate(preds)
        return macro13(yva, pp), pp

    best = -1.0
    best_state = None
    best_pred = None
    bad = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for xb, *cx, yt in dl:
            loss = loss_fn(model(xb, dict(zip(CAT_COLS, cx))), yt)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(yt)
        score, pred = val_score()
        print(f"  epoch {ep:02d}/{args.epochs} loss={tot / len(ytr):.4f} "
              f"val_macro13={score:.4f}", flush=True)
        if score > best + 1e-6:
            best, best_pred, bad = score, pred, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  early stop at epoch {ep} (best {best:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    final_score = macro13(yva, best_pred if best_pred is not None else val_score()[1])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "model.pth")
    joblib.dump(scaler, out_dir / "scaler.pkl")
    joblib.dump(catmap, out_dir / "cat_mappings.pkl")
    joblib.dump({"numeric_cols": num_cols, "cat_cols": CAT_COLS,
                 "classes": TAXONOMY_13, "vocab_sizes": vocab,
                 "drop_classes": []}, out_dir / "layout.pkl")
    per_class = {}
    for i, c in enumerate(TAXONOMY_13):
        tp = int(((yva == i) & (best_pred == i)).sum())
        pc = int((best_pred == i).sum())
        rc = int((yva == i).sum())
        pr = tp / pc if pc else 0.0
        re = tp / rc if rc else 0.0
        per_class[c] = {"precision": round(pr, 4), "recall": round(re, 4),
                        "f1": round(2 * pr * re / (pr + re), 4) if pr + re else 0.0,
                        "support": rc}
    result = {
        "version": 13,
        "taxonomy": TAXONOMY_13,
        "holdout": str(Path(args.holdout).relative_to(ROOT)),
        "excluded_pcaps": len(excluded),
        "hyperparameters": {k: getattr(args, k) for k in (
            "per_pcap_cap", "per_class_cap", "val_cap", "val_fraction",
            "weight_power", "epochs", "patience", "batch_size", "lr",
            "dropout", "label_smoothing", "seed")},
        "n_train": int(len(ytr)), "n_val": int(len(yva)),
        "val_macro13": round(final_score, 4),
        "per_class": per_class,
        "class_weights": {c: round(float(w), 3) for c, w in zip(TAXONOMY_13, weights)},
        "train_mix": {TAXONOMY_13[i]: int((ytr == i).sum()) for i in range(13)},
    }
    (out_dir / "results.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"[scapy] val_macro13={final_score:.4f} -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
