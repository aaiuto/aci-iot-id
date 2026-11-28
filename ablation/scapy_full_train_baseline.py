"""Train the 12-class scapy-flow model with the same features as live inference.

Drops raw epoch timestamps and constant Subflow columns, keeps real Idle durations,
uses a file-level split, and streams parquet batches to bound memory. The default
archived corpus is for reproduction, not training.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model import SimpleNN  # noqa: E402

DATA = ROOT / "Datasets"
DEFAULT_CONSOL = DATA / "real-data" / "archive" / "consolidated"
LAYOUT = DATA / "real-data" / "pcap_training_layout.json"

CLASSES = [
    "Benign", "DNS Flood", "Dictionary Attack", "ICMP Flood", "OS Scan",
    "Ping Sweep", "Port Scan", "SYN Flood", "Slowloris",
    "Vulnerability Scan", "Host Discovery", "ARP Spoofing",
]
DROP_CLASSES = ["UDP Flood"]
CAT_COLS = ["Src Port", "Dst Port", "Protocol"]
IDLE_COLS = ["Idle Mean", "Idle Std", "Idle Max", "Idle Min"]
SUBFLOW = ["Subflow Fwd Packets", "Subflow Fwd Bytes",
           "Subflow Bwd Packets", "Subflow Bwd Bytes"]
EXCLUDE_NUM = {"_t0", "_tlast"} | set(SUBFLOW)
FAMS = ["Benign", "Brute Force", "DoS", "Recon", "Spoofing"]


def stream_family(path: Path, read_cols: list[str], name2code: dict,
                  vocab: dict, catmap: dict) -> tuple[list, list]:
    """Stream a family's parquet into per-batch (X, cats, y) train/heldout parts.

    Cats map on the int column against int-keyed cat mappings, as predict_chunk does;
    string-cast lookups would silently zero every categorical. Null ports map to code 0.
    """
    f = pq.ParquetFile(path)
    train_parts, held_parts = [], []
    for batch in f.iter_batches(batch_size=25_000, columns=read_cols):
        t = batch.to_pandas()
        t = t[~t["Label"].isin(DROP_CLASSES)]
        if DROP_BENIGN_IN_ATTACK:
            # Benign rows inside attack captures are triangulation noise; drop only
            # those, keeping the Benign family's own flows.
            t = t[(t["Family"] == "Benign") | (t["Label"] != "Benign")]
        if t.empty:
            del batch, t
            continue
        for col in CAT_COLS:
            v = vocab[col]
            t[col] = t[col].fillna(0).astype("int64")
            mapped = t[col].map(catmap[col])  # int-keyed map (mirrors predict_chunk)
            t[col] = mapped.fillna(0).clip(0, v - 1).to_numpy(np.int64)
        num_cols = [c for c in read_cols
                    if c not in CAT_COLS + ["Label", "Split", "Family"]]
        is_tr = t["Split"] == "train"
        for is_train, sel in ((True, is_tr), (False, ~is_tr)):
            s = t[sel]
            if s.empty:
                continue
            X = np.nan_to_num(s[num_cols].to_numpy(dtype=np.float32), nan=0.0)
            parts = [X, [s[c].to_numpy() for c in CAT_COLS],
                     s["Label"].map(name2code).to_numpy(np.int64)]
            (train_parts if is_train else held_parts).append(parts)
        del t, batch
    return train_parts, held_parts


def cap_parts(parts: list, cap: int, rng: np.random.Generator) -> list:
    """Per-class cap over a family's whole train part (not per batch)."""
    if not cap or not parts:
        return parts
    X = np.concatenate([p[0] for p in parts], axis=0)
    Cs = [np.concatenate([p[1][i] for p in parts], axis=0) for i in range(3)]
    Y = np.concatenate([p[2] for p in parts])
    keep = []
    for lab in np.unique(Y):
        idx = np.flatnonzero(Y == lab)
        if len(idx) > cap:
            idx = idx[rng.choice(len(idx), size=cap, replace=False)]
        keep.append(idx)
    keep = np.sort(np.concatenate(keep))
    return [(X[keep], [c[keep] for c in Cs], Y[keep])]


DROP_BENIGN_IN_ATTACK = True  # set from --keep-benign-in-attack in main()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--consol", default=str(DEFAULT_CONSOL))
    ap.add_argument("--layout", default=str(LAYOUT))
    ap.add_argument("--cap", type=int, default=5000,
                    help="per-class cap on each family's train split (0 = no cap)")
    ap.add_argument("--weight-power", type=float, default=1.0,
                    help="inverse-frequency class-weight exponent for the CE loss "
                         "(1 = full inverse freq, balances rare classes; 0 = uniform)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--keep-benign-in-attack", action="store_true",
                    help="keep flows labeled Benign inside attack files "
                         "(default: drop them — they are triangulation noise)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(DATA / "real-data" / "scapy_full"),
                    help="Where to write the model + artifacts + results JSON")
    args = ap.parse_args()
    global DROP_BENIGN_IN_ATTACK
    DROP_BENIGN_IN_ATTACK = not args.keep_benign_in_attack
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    layout = json.load(open(args.layout))
    num_cols = [c for c in layout["numeric_cols"] if c not in EXCLUDE_NUM]
    num_cols += [c for c in IDLE_COLS if c not in num_cols]  # 4 real idle
    vocab = {c: int(s) for c, s in layout["vocab_sizes"].items()}
    emb = {c: min(50, (s + 1) // 2) for c, s in vocab.items()}
    catmap = {k: {int(kk): int(vv) for kk, vv in v.items()}
              for k, v in layout["cat_mappings"].items()}
    name2code = {c: i for i, c in enumerate(CLASSES)}
    n_num = len(num_cols)
    read_cols = num_cols + CAT_COLS + ["Label", "Split", "Family"]
    print(f"profile: {n_num} numeric, vocab {vocab}, {len(CLASSES)} classes")

    t0 = time.time()
    tr_parts, ho_parts = [], []
    for fam in FAMS:
        tp, hp = stream_family(Path(args.consol) / f"{fam}.parquet", read_cols,
                               name2code, vocab, catmap)
        tp = cap_parts(tp, args.cap, rng)
        ntr = sum(len(p[2]) for p in tp)
        nho = sum(len(p[2]) for p in hp)
        tr_parts.extend(tp); ho_parts.extend(hp)
        ycheck = np.concatenate([p[2] for p in tp]) if tp else np.array([])
        assert int(np.isin(ycheck, np.arange(len(CLASSES)), invert=True).sum()) == 0
        print(f"  {fam:14} train={ntr:8}  heldout={nho:8}  ({time.time() - t0:.0f}s)")

    Xtr = np.concatenate([p[0] for p in tr_parts]) if tr_parts else np.zeros((0, n_num))
    Xho = np.concatenate([p[0] for p in ho_parts]) if ho_parts else np.zeros((0, n_num))
    cat_tr = [np.concatenate([p[1][i] for p in tr_parts]) for i in range(3)]
    cat_ho = [np.concatenate([p[1][i] for p in ho_parts]) for i in range(3)]
    ytr = np.concatenate([p[2] for p in tr_parts])
    yho = np.concatenate([p[2] for p in ho_parts])
    assert Xtr.shape == (len(ytr), n_num) and Xho.shape == (len(yho), n_num)
    tr_parts = ho_parts = None
    print(f"\ntrain {len(ytr):,} (capped) | heldout {len(yho):,} — {time.time() - t0:.0f}s")

    print("\ntrain class mix:")
    print({CLASSES[i]: int((ytr == i).sum()) for i in range(len(CLASSES)) if (ytr == i).sum()})
    print("\nheldout class mix (unbalanced — the real deal):")
    print({CLASSES[i]: int((yho == i).sum()) for i in range(len(CLASSES)) if (yho == i).sum()})

    # Standardize like the deployed pipeline: fit on TRAIN, transform both, clip.
    import pandas as pd
    scaler = StandardScaler()
    # Fit on a named DataFrame so the scaler carries feature_names_in_, which
    # predict_chunk's by-name neutral imputation needs on the live path.
    Xtr = np.clip(scaler.fit_transform(pd.DataFrame(Xtr, columns=num_cols)), -10, 10).astype(np.float32)
    Xho = np.clip(scaler.transform(pd.DataFrame(Xho, columns=num_cols)), -10, 10).astype(np.float32)

    model = SimpleNN(n_num, len(CLASSES), vocab, emb)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Inverse-frequency weighting keeps abundant scan/flood classes from dominating
    # the gradient; the per-class cap is a blunter alternative.
    counts = np.bincount(ytr, minlength=len(CLASSES)).astype(np.float64)
    counts = np.where(counts == 0, 1.0, counts)
    invf = len(ytr) / (len(CLASSES) * counts)
    weights = np.power(invf, args.weight_power)
    weights = weights / weights.mean()
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    print(f"\nclass weights (power={args.weight_power:g}): "
          f"{dict(zip(CLASSES, np.round(weights, 2).tolist()))}")
    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(Xtr), *[torch.from_numpy(c) for c in cat_tr],
        torch.from_numpy(ytr))
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    t0 = time.time()
    for epoch in range(args.epochs):
        tot, n = 0.0, 0
        model.train()
        for xb, *cx, yt in dl:
            loss = loss_fn(model(xb, dict(zip(CAT_COLS, cx))), yt)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); n += len(yt)
        print(f"  epoch {epoch + 1}/{args.epochs}  loss {tot / n:.4f}  ({time.time() - t0:.0f}s)",
              flush=True)

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(
            model(torch.from_numpy(Xho),
                  {c: torch.from_numpy(cc) for c, cc in zip(CAT_COLS, cat_ho)}), dim=1)
    confs, preds = torch.max(probs, dim=1)
    pn = preds.numpy()
    acc = float((pn == yho).mean())
    print(f"\n=== HELDOUT (unbalanced real capture mix) — accuracy {acc:.4f} ===")
    print(f"{'Class':<20}{'P':>8}{'R':>8}{'F1':>8}{'sup':>9}")
    for i, name in enumerate(CLASSES):
        sup = int((yho == i).sum()); hit = int(((yho == i) & (pn == i)).sum())
        pred = int((pn == i).sum())
        prec = hit / pred if pred else 0.0
        rec = hit / sup if sup else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        print(f"{name:<20}{prec:8.4f}{rec:8.4f}{f1:8.4f}{sup:>9}")
    atk, tru = (pn != 0), (yho != 0)
    tp = int((atk & tru).sum()); fn = int((~atk & tru).sum()); fp = int((atk & ~tru).sum())
    bp = tp / (tp + fp) if tp + fp else 0.0
    br = tp / (tp + fn) if tp + fn else 0.0
    bf = 2 * bp * br / (bp + br) if bp + br else 0.0
    print(f"{'ATTACK (binary)':<20}{bp:8.4f}{br:8.4f}{bf:8.4f}{int(tru.sum()):>9}")
    print(f"mean top-1 confidence: {float(confs.mean()):.3f}")

    per_class = {}
    for i, name in enumerate(CLASSES):
        sup = int((yho == i).sum()); hit = int(((yho == i) & (pn == i)).sum())
        pred = int((pn == i).sum())
        prec = hit / pred if pred else 0.0
        rec = hit / sup if sup else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[name] = {"precision": round(prec, 4), "recall": round(rec, 4),
                           "f1": round(f1, 4), "support": sup}

    out = {
        "cap": args.cap, "epochs": args.epochs, "n_features": n_num,
        "n_train": int(len(ytr)), "n_heldout": int(len(yho)),
        "accuracy": acc, "binary_attack_f1": round(bf, 4),
        "per_class": per_class, "mean_conf": round(float(confs.mean()), 4),
        "train_mix": {CLASSES[i]: int((ytr == i).sum()) for i in range(len(CLASSES))},
        "heldout_mix": {CLASSES[i]: int((yho == i).sum()) for i in range(len(CLASSES))},
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "model.pth")
    joblib.dump(scaler, out_dir / "scaler.pkl")
    joblib.dump(catmap, out_dir / "cat_mappings.pkl")
    joblib.dump({"numeric_cols": num_cols, "cat_cols": CAT_COLS,
                 "classes": CLASSES, "vocab_sizes": vocab, "drop_classes": DROP_CLASSES},
                out_dir / "layout.pkl")
    (out_dir / "results.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote artifacts + results to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
