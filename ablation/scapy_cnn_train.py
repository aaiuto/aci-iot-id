#!/usr/bin/env python3
"""13-class scapy trainer with CNN payload features.

As with the retired plain-tabular baseline: same fragments, same pcap-disjoint
validation split, same per-pcap/per-class capping and class-weighted loss —
but the tabular-only SimpleNN is replaced by the CNN + MLP model from the CSV
pipeline (cnn_model.CNNMLP), with raw payload bytes per flow fed through the
1D CNN encoder. Payload bytes come from the _payload_bytes column when the
corpus persists them (payload-bearing fragments), otherwise from the ACI-IoT
payload CSV joined onto the fragment flows by 5-tuple flow ID (identical to
the CSV CNN pipeline's source); flows without payload data train on an
all-zero payload tensor.

Writes only under --out-dir; the deployed scapy artifact directory is never
touched.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_prep"))

from data_prep.heldout_sampling import (  # noqa: E402
    fragment_file_column, holdout_pcap_set, internal_split, load_holdout,
    sample_fragment,
)
from data_prep.cnn_dataset import build_payload_dict, bytes_to_tensor  # noqa: E402
from data_prep.cnn_model import CNNMLP  # noqa: E402
from taxonomy import TAXONOMY_13  # noqa: E402

DATA = ROOT / "Datasets"
ARTIFACTS = ROOT / "artifacts"
DEFAULT_FRAG_ROOT = DATA / "real-data" / "window-training" / "flows"
DEFAULT_LAYOUT = DATA / "real-data" / "pcap_training_layout.json"
DEFAULT_PAYLOAD_CSV = DATA / "ACI-IoT" / "ACI-IoT-2023-Payload.csv"
DEFAULT_OUT = DATA / "real-data-idle" / "scapy_cnn_model"

CAT_COLS = ["Src Port", "Dst Port", "Protocol"]
IDLE_COLS = ["Idle Mean", "Idle Std", "Idle Max", "Idle Min"]
SUBFLOW = ["Subflow Fwd Packets", "Subflow Fwd Bytes",
           "Subflow Bwd Packets", "Subflow Bwd Bytes"]
EXCLUDE_NUM = {"_t0", "_tlast"} | set(SUBFLOW)

def macro13(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro F1 over 13 classes, accepting int codes or string labels."""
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


class ScapyCNNDataset(torch.utils.data.Dataset):
    """Tabular + payload dataset for the scapy CNN trainer.

    X is pre-scaled/clipped float32; cats are pre-encoded int64; payloads are
    matched per-flow via the payload_dict (zero tensor when unmatched).
    """

    def __init__(self, X, cats, y, flow_ids, payload_dict, seq_len):
        self.X = X
        self.cats = cats
        self.y = y
        self.flow_ids = flow_ids
        self.payload_dict = payload_dict
        self.seq_len = seq_len

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        numeric = torch.tensor(self.X[idx], dtype=torch.float32)
        cat_dict = {c: torch.tensor(self.cats[c][idx], dtype=torch.long)
                    for c in self.cats}
        label = torch.tensor(self.y[idx], dtype=torch.long)
        payload = self.payload_dict.get(self.flow_ids[idx])
        if payload is None:
            payload = torch.zeros(self.seq_len, dtype=torch.uint8)
        return numeric, cat_dict, label, payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    # Data
    ap.add_argument("--frag-root", default=str(DEFAULT_FRAG_ROOT))
    ap.add_argument("--holdout", default=str(DATA / "eval_holdout_v2.json"))
    ap.add_argument("--layout", default=str(DEFAULT_LAYOUT))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--payload-csv", default=str(DEFAULT_PAYLOAD_CSV),
                    help="ACI-IoT payload CSV (hex payloads) for the CNN branch")
    ap.add_argument("--sample-packets", type=int, default=0,
                    help="If >0, only process the first N payload packets "
                         "(quick test; 0 = all)")
    ap.add_argument("--per-pcap-cap", type=int, default=5_000)
    ap.add_argument("--per-class-cap", type=int, default=25_000)
    ap.add_argument("--val-cap", type=int, default=5_000)
    ap.add_argument("--val-fraction", type=float, default=0.10)
    ap.add_argument("--val-seed-label", default="tune-v13")
    # CNN
    ap.add_argument("--cnn-input-len", type=int, default=512)
    ap.add_argument("--cnn-embedding-dim", type=int, default=64)
    ap.add_argument("--cnn-channels", type=str, default="32,64")
    ap.add_argument("--cnn-kernel-sizes", type=str, default="8,5")
    ap.add_argument("--cnn-strides", type=str, default="2,1")
    ap.add_argument("--hidden-layers", type=str, default="256,128")
    # Training
    ap.add_argument("--weight-power", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-schedule", choices=["none", "cosine"], default="none",
                    help="cosine anneals LR over the run (eta_min = 0.1x base)")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-benign-in-attack", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[scapy-cnn] device: {device}")

    cnn_channels = [int(x) for x in args.cnn_channels.split(",")]
    cnn_kernel_sizes = [int(x) for x in args.cnn_kernel_sizes.split(",")]
    cnn_strides = [int(x) for x in args.cnn_strides.split(",")]
    hidden_layers = [int(x) for x in args.hidden_layers.split(",")]

    # ----------------------------------------------------------------
    # 1. Data: same pcap-disjoint holdout + per-pcap/per-class capping
    #    as the deployed scapy trainer.
    # ----------------------------------------------------------------
    holdout = load_holdout(args.holdout)
    excluded = holdout_pcap_set(holdout)
    val_pcaps = internal_split(holdout, args.val_fraction, args.val_seed_label)
    pcap_label = {rel: e["label"] for rel, e in holdout["files"].items()}
    print(f"[scapy-cnn] taxonomy={len(TAXONOMY_13)} holdout_excluded={len(excluded)} "
          f"internal_val={len(val_pcaps)}")

    layout = json.load(open(args.layout))
    num_cols = [c for c in layout["numeric_cols"] if c not in EXCLUDE_NUM]
    num_cols += [c for c in IDLE_COLS if c not in num_cols]
    vocab = {c: int(v) for c, v in layout["vocab_sizes"].items()}
    emb = {c: min(50, (v + 1) // 2) for c, v in vocab.items()}
    catmap = {k: {int(kk): int(vv) for kk, vv in v.items()}
              for k, v in layout["cat_mappings"].items()}
    name2code = {c: i for i, c in enumerate(TAXONOMY_13)}
    read_cols = num_cols + CAT_COLS + ["Src IP", "Dst IP", "Label"]
    print(f"[scapy-cnn] profile: {len(num_cols)} numeric, vocab {vocab}")

    files = sorted(glob.glob(str(Path(args.frag_root) / "*" / "*.parquet")))
    buffers: dict[str, dict[str, list[pd.DataFrame]]] = {
        "train": defaultdict(list), "val": defaultdict(list)}
    totals: dict[str, dict[str, int]] = {"train": defaultdict(int), "val": defaultdict(int)}
    t0 = time.time()
    for n_file, path in enumerate(files, 1):
        rel = fragment_file_column(Path(path))
        if rel in excluded:
            continue
        # Payload-bearing fragments persist raw payloads per flow in a binary
        # _payload_bytes column (temporal order, truncated at build time). Read
        # it directly when present; older fragments fall back to the CSV join.
        have = set(pq.read_schema(path).names)
        local_cols = read_cols + (["_payload_bytes"] if "_payload_bytes" in have else [])
        part = sample_fragment(Path(path), local_cols, set(TAXONOMY_13),
                               args.per_pcap_cap, rng)
        if part.empty:
            continue
        if not args.keep_benign_in_attack:
            part = part[(part["Label"] != "Benign") |
                        (pcap_label.get(rel) == "Benign")]
        if part.empty:
            continue
        # Raw flow ID (pre-encoding): the payload CSV keys flows on the 5-tuple,
        # not the encoded categorical codes.
        def _s(col):
            return part[col].astype(str).fillna("<NA>")
        part["_flow_id"] = (
            _s("Src IP") + "-" + _s("Dst IP") + "-"
            + _s("Src Port") + "-" + _s("Dst Port") + "-"
            + _s("Protocol")
        )
        for col in CAT_COLS:
            v = vocab[col]
            part[col] = part[col].fillna(0).astype("int64").map(catmap[col])
            part[col] = part[col].fillna(0).clip(0, v - 1).astype("int64")
        part["y"] = part["Label"].map(name2code).astype("int64")
        bucket = "val" if rel in val_pcaps else "train"
        small_cols = num_cols + CAT_COLS + ["y", "Src IP", "Dst IP", "_flow_id"]
        if "_payload_bytes" in part.columns:
            small_cols.append("_payload_bytes")
        for lab, grp in part.groupby("y"):
            lab = int(lab)
            small = grp[small_cols]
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
        cats = {c: df[c].to_numpy(dtype=np.int64) for c in CAT_COLS}
        return df, X, cats, df["y"].to_numpy(dtype=np.int64)

    tr_df, Xtr, cat_tr, ytr = assemble("train")
    va_df, Xva, cat_va, yva = assemble("val")
    print(f"[scapy-cnn] train {len(ytr):,} | val {len(yva):,} ({time.time() - t0:.0f}s)")
    print("  train mix:", {TAXONOMY_13[i]: int((ytr == i).sum())
                           for i in range(len(TAXONOMY_13)) if (ytr == i).sum()})

    scaler = StandardScaler()
    Xtr = np.clip(scaler.fit_transform(pd.DataFrame(Xtr, columns=num_cols)),
                  -10, 10).astype(np.float32)
    Xva = np.clip(scaler.transform(pd.DataFrame(Xva, columns=num_cols)),
                  -10, 10).astype(np.float32)

    # ----------------------------------------------------------------
    # 2. Payloads: prefer the persisted _payload_bytes column (payload-
    #    bearing fragments); fall back to joining the ACI-IoT payload CSV
    #    by 5-tuple flow ID (same source/matching as the CSV CNN pipeline).
    # ----------------------------------------------------------------
    print(f"\n[scapy-cnn] step 2: loading payload byte sequences")
    tr_ids = tr_df["_flow_id"].to_numpy()
    va_ids = va_df["_flow_id"].to_numpy()

    if "_payload_bytes" in tr_df.columns:
        # Column path: payloads persist per flow at build time (temporal
        # order, truncated to PAYLOAD_BYTES_MAX). Last row wins per flow ID.
        payload_dict = {}
        ids = np.concatenate([tr_ids, va_ids])
        raws = np.concatenate([tr_df["_payload_bytes"].to_numpy(),
                               va_df["_payload_bytes"].to_numpy()])
        for fid, raw in zip(ids, raws):
            if not raw:
                continue
            payload_dict[fid] = bytes_to_tensor(bytes(raw), args.cnn_input_len)
        print(f"  loaded {len(payload_dict):,} payload flow(s) "
              f"from the _payload_bytes column "
              f"(max seq_len={args.cnn_input_len})")
        tr_df = tr_df.drop(columns=["_payload_bytes"])
        va_df = va_df.drop(columns=["_payload_bytes"])
    else:
        flow_ids = np.unique(np.concatenate([tr_ids, va_ids]))
        print(f"  unique flow IDs: {len(flow_ids):,} (train {len(tr_df):,}, val {len(va_df):,})")
        sample_nrows = args.sample_packets if args.sample_packets > 0 else None
        payload_dict = build_payload_dict(
            args.payload_csv,
            flow_ids=list(flow_ids),
            seq_len=args.cnn_input_len,
            sample_nrows=sample_nrows,
        )
        print(f"  loaded {len(payload_dict):,} payload flow(s) "
              f"(max seq_len={args.cnn_input_len})")
    n_tr_hits = sum(1 for fid in tr_ids if fid in payload_dict)
    n_va_hits = sum(1 for fid in va_ids if fid in payload_dict)
    print(f"  payload coverage: train {n_tr_hits:,}/{len(tr_ids):,} "
          f"({100 * n_tr_hits / max(1, len(tr_ids)):.1f}%), "
          f"val {n_va_hits:,}/{len(va_ids):,} "
          f"({100 * n_va_hits / max(1, len(va_ids)):.1f}%)")
    if not payload_dict:
        print("  WARNING: no payloads loaded — the CNN branch will see only "
              "all-zero input. Check --payload-csv and the flow-ID key format.")

    # ----------------------------------------------------------------
    # 3. Datasets
    # ----------------------------------------------------------------
    train_ds = ScapyCNNDataset(Xtr, cat_tr, ytr, tr_ids, payload_dict, args.cnn_input_len)
    val_ds = ScapyCNNDataset(Xva, cat_va, yva, va_ids, payload_dict, args.cnn_input_len)

    # ----------------------------------------------------------------
    # 4. Model: CNN payload branch + tabular SimpleNN (shared logic)
    # ----------------------------------------------------------------
    model = CNNMLP(
        num_numeric_features=len(num_cols),
        num_classes=len(TAXONOMY_13),
        vocab_sizes=vocab,
        embedding_dims=emb,
        cnn_embedding_dim=args.cnn_embedding_dim,
        cnn_input_len=args.cnn_input_len,
        cnn_channels=cnn_channels,
        cnn_kernel_sizes=cnn_kernel_sizes,
        cnn_strides=cnn_strides,
        hidden_layers=hidden_layers,
        dropout_p=args.dropout,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n[scapy-cnn] model: {len(num_cols)} numeric, {len(vocab)} cats, "
          f"CNN dim {args.cnn_embedding_dim}, {total_params:,} params")

    counts = np.bincount(ytr, minlength=len(TAXONOMY_13)).astype(np.float64)
    counts = np.where(counts == 0, 1.0, counts)
    invf = len(ytr) / (len(TAXONOMY_13) * counts)
    weights = np.power(invf, args.weight_power)
    weights = weights / weights.mean()
    print("  weights:", {TAXONOMY_13[i]: round(float(weights[i]), 2)
                         for i in range(len(weights))})

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    if args.lr_schedule == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.epochs, eta_min=0.1 * args.lr)
    else:
        sched = None
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device),
        label_smoothing=args.label_smoothing,
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=4096, shuffle=False)

    def val_score():
        model.eval()
        preds = []
        with torch.no_grad():
            for xb, cb, yb, pb in val_loader:
                xb = xb.to(device)
                cb = {c: v.to(device) for c, v in cb.items()}
                pb = pb.to(device).float()
                preds.append(model(xb, cb, pb).argmax(1).cpu().numpy())
        model.train()
        pp = np.concatenate(preds)
        return macro13(yva, pp), pp

    # ----------------------------------------------------------------
    # 5. Train
    # ----------------------------------------------------------------
    best = -1.0
    best_state = None
    best_pred = None
    bad = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for xb, cb, yt, pb in train_loader:
            xb = xb.to(device)
            cb = {c: v.to(device) for c, v in cb.items()}
            yt = yt.to(device)
            pb = pb.to(device).float()
            loss = loss_fn(model(xb, cb, pb), yt)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(yt)
        if sched is not None:
            sched.step()
        score, pred = val_score()
        print(f"  epoch {ep:02d}/{args.epochs} loss={tot / len(ytr):.4f} "
              f"val_macro13={score:.4f} lr={opt.param_groups[0]['lr']:.2e}", flush=True)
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

    # ----------------------------------------------------------------
    # 6. Artifacts (never the deployed scapy_model directory)
    # ----------------------------------------------------------------
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), out_dir / "model.pth")
    joblib.dump(scaler, out_dir / "scaler.pkl")
    joblib.dump(catmap, out_dir / "cat_mappings.pkl")
    joblib.dump({"numeric_cols": num_cols, "cat_cols": CAT_COLS,
                 "classes": TAXONOMY_13, "vocab_sizes": vocab,
                 "drop_classes": []}, out_dir / "layout.pkl")

    cnn_config = {
        "cnn_input_len": args.cnn_input_len,
        "cnn_embedding_dim": args.cnn_embedding_dim,
        "cnn_channels": cnn_channels,
        "cnn_kernel_sizes": cnn_kernel_sizes,
        "cnn_strides": cnn_strides,
        "hidden_layers": hidden_layers,
        "dropout": args.dropout,
        "num_numeric_features": len(num_cols),
        "num_classes": len(TAXONOMY_13),
        "vocab_sizes": vocab,
        "embedding_dims": emb,
        "cat_cols": CAT_COLS,
        "numeric_cols": num_cols,
    }
    with open(out_dir / "cnn_config.json", "w") as f:
        json.dump(cnn_config, f, indent=2)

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
        "holdout": (str(Path(args.holdout).resolve().relative_to(ROOT.resolve()))
               if Path(args.holdout).resolve().is_relative_to(ROOT.resolve())
               else str(args.holdout)),
        "excluded_pcaps": len(excluded),
        "hyperparameters": {k: getattr(args, k) for k in (
            "per_pcap_cap", "per_class_cap", "val_cap", "val_fraction",
            "weight_power", "epochs", "patience", "batch_size", "lr",
            "lr_schedule", "dropout", "label_smoothing", "seed",
            "cnn_input_len", "cnn_embedding_dim", "hidden_layers")},
        "n_train": int(len(ytr)), "n_val": int(len(yva)),
        "payload_coverage": {
            "train_flows_with_payload": int(n_tr_hits),
            "train_flows_total": int(len(tr_ids)),
            "val_flows_with_payload": int(n_va_hits),
            "val_flows_total": int(len(va_ids)),
            "payload_csv": str(args.payload_csv),
        },
        "val_macro13": round(final_score, 4),
        "per_class": per_class,
        "class_weights": {c: round(float(w), 3) for c, w in zip(TAXONOMY_13, weights)},
        "train_mix": {TAXONOMY_13[i]: int((ytr == i).sum()) for i in range(13)},
    }
    (out_dir / "results.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"[scapy-cnn] val_macro13={final_score:.4f} -> {out_dir}")
    print(f"  artifacts: model.pth, scaler.pkl, cat_mappings.pkl, layout.pkl, "
          f"cnn_config.json, results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
