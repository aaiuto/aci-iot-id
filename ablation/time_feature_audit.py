"""Audit artifacts for absolute-time features and optionally measure their impact.

The tshark CSVs store epoch timestamps in Idle columns, so capture time can act as a class
label; the optional eval neutralizes detected columns and compares the two scores.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model import CSVDataset, SimpleNN  # noqa: E402

DATA = ROOT / "Datasets"
ARTIFACTS = ROOT / "artifacts"
CAT_COLS = ["Src Port", "Dst Port", "Protocol"]
IP_COLS = ["Src IP", "Dst IP"]
LABEL_COL = "Label"

#: Genuine durations top out near 6e7 microseconds (60 s flow timeout), so 1e11
#: catches epoch seconds/nanoseconds with ample headroom.
EPOCH_MEAN_THRESHOLD = 1e11

#: Column names that are absolute time by construction.
TIME_NAME_HINTS = ("_t0", "_tlast", "_date", "timestamp")


def detect_time_features(scaler) -> tuple[list[dict], list[str]]:
    """Return absolute-time features (with detection evidence) and numeric columns."""
    names = list(scaler.feature_names_in_)
    means = np.asarray(scaler.mean_, dtype=float)
    numeric_cols = [c for c in names if c not in CAT_COLS and c not in IP_COLS and c != LABEL_COL]

    flagged = []
    for name, mean in zip(names, means):
        reasons = []
        if any(h in name.lower() for h in TIME_NAME_HINTS):
            reasons.append("name")
        if abs(mean) > EPOCH_MEAN_THRESHOLD:
            reasons.append(f"|mean|={abs(mean):.3e}")
        if reasons:
            flagged.append({"feature": name, "train_mean": float(mean), "reasons": reasons})
    return flagged, numeric_cols


def load_artifacts(artifacts_dir: Path, suffix: str = "", model_name: str | None = None):
    scaler = joblib.load(artifacts_dir / f"scaler{suffix}.pkl")
    label_mapping = joblib.load(artifacts_dir / f"label_mapping{suffix}.pkl")
    vocab_sizes = joblib.load(artifacts_dir / f"vocab_sizes{suffix}.pkl")
    cat_mappings = joblib.load(artifacts_dir / f"category_mapping{suffix}.pkl")
    flagged, numeric_cols = detect_time_features(scaler)
    embedding_dims = {c: min(50, (size + 1) // 2) for c, size in vocab_sizes.items()}
    model = SimpleNN(
        num_numeric_features=len(numeric_cols),
        num_classes=len(label_mapping),
        vocab_sizes=vocab_sizes,
        embedding_dims=embedding_dims,
    )
    ckpt = artifacts_dir / (model_name or f"intrusion_detection_model{suffix}.pth")
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    return model, scaler, label_mapping, vocab_sizes, cat_mappings, numeric_cols, flagged, ckpt


def _score(model, df, scaler, numeric_cols, label_mapping) -> dict:
    ds = CSVDataset(df, numeric_cols, CAT_COLS, LABEL_COL, ip_cols=IP_COLS, scaler=scaler)
    loader = DataLoader(ds, batch_size=4096, shuffle=False)
    y_true, y_pred = [], []
    with torch.no_grad():
        for numeric_inputs, cat_inputs, targets, _ in loader:
            logits = model(numeric_inputs, cat_inputs)
            y_pred.append(logits.argmax(dim=1).numpy())
            y_true.append(targets.numpy())
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)

    n = len(y_true)
    acc = float((y_true == y_pred).mean())
    per_class = {}
    for code, name in label_mapping.items():
        mask = y_true == code
        support = int(mask.sum())
        if support == 0:
            continue
        tp = int(((y_pred == code) & mask).sum())
        fp = int(((y_pred == code) & ~mask).sum())
        fn = int(((y_pred != code) & mask).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[name] = {"precision": prec, "recall": rec, "f1": f1, "support": support}
    macro_f1 = float(np.mean([v["f1"] for v in per_class.values()]))
    weighted_f1 = float(
        sum(v["f1"] * v["support"] for v in per_class.values()) / n
    )
    return {
        "n": n,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifacts-dir", default=str(ARTIFACTS / "flow_model"),
                    help="Directory holding scaler.pkl / label_mapping.pkl / "
                         "vocab_sizes.pkl / category_mapping.pkl / model .pth")
    ap.add_argument("--model-name", default=None,
                    help="Checkpoint filename (default: intrusion_detection_model<suffix>.pth)")
    ap.add_argument("--suffix", default="",
                    help="Artifact suffix, e.g. '_expanded' for the payload model set")
    ap.add_argument("--eval-csv", default=None,
                    help="Optional coded evaluation CSV (e.g. Datasets/test_data.csv). "
                         "Scores the model as-is and with time features neutralised.")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    art = Path(args.artifacts_dir)
    model, scaler, label_mapping, _vocab, _cat, numeric_cols, flagged, ckpt = \
        load_artifacts(art, args.suffix, args.model_name)

    print(f"Artifacts: {art}  ({ckpt.name})")
    print(f"Numeric profile: {len(numeric_cols)} features")
    if not flagged:
        print("Absolute-time features: NONE")
    else:
        print(f"Absolute-time features: {len(flagged)}")
        for f in flagged:
            print(f"  - {f['feature']:<14} train_mean={f['train_mean']:.6e}  "
                  f"({', '.join(f['reasons'])})")

    report = {
        "artifacts_dir": str(art),
        "model_name": ckpt.name,
        "n_numeric_features": len(numeric_cols),
        "time_features": flagged,
    }

    if args.eval_csv:
        eval_path = Path(args.eval_csv)
        df = pd.read_csv(eval_path)
        print(f"\nEvaluating on {eval_path} ({len(df):,} rows)")
        as_is = _score(model, df, scaler, numeric_cols, label_mapping)
        print(f"  as-is          accuracy={as_is['accuracy']:.4f}  "
              f"macro_f1={as_is['macro_f1']:.4f}")

        neutral = df.copy()
        names = [f["feature"] for f in flagged]
        if names:
            means = dict(zip(scaler.feature_names_in_, scaler.mean_))
            for name in names:
                if name in neutral.columns:
                    neutral[name] = float(means[name])
            neut = _score(model, neutral, scaler, numeric_cols, label_mapping)
            print(f"  time-neutral   accuracy={neut['accuracy']:.4f}  "
                  f"macro_f1={neut['macro_f1']:.4f}")
            print(f"  delta          accuracy={as_is['accuracy'] - neut['accuracy']:+.4f}  "
                  f"macro_f1={as_is['macro_f1'] - neut['macro_f1']:+.4f}")
            report["eval"] = {
                "csv": str(eval_path),
                "as_is": as_is,
                "time_neutral": neut,
                "delta": {
                    "accuracy": as_is["accuracy"] - neut["accuracy"],
                    "macro_f1": as_is["macro_f1"] - neut["macro_f1"],
                },
            }
        else:
            report["eval"] = {"csv": str(eval_path), "as_is": as_is}

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=2, default=str))
        print(f"\nWrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
