"""Train the expanded ACI-IoT model with payload-derived features.

Artifacts use the ``_expanded`` suffix so deployed artifacts are never overwritten.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_prep"))

from model import CSVDataset, SimpleNN, derive_src_port_range, SRC_PORT_RANGE_COL
from train_model import (
    CAT_COLS, IP_COLS, LABEL_COL, DROP_COLS,
    ALL_REMOVED, MIN_CLASS_SIZE,
    preprocess_dataframe, seed_everything,
)
from payload_features import FLOW_PAYLOAD_COLS
from repro import run_metadata, stratified_train_test_split

DATA = ROOT / "Datasets"
ARTIFACTS = ROOT / "artifacts"

# smtp_frac and irc_frac are zero-signal in this dataset (all-zero columns),
# so they are excluded from the model profile by default; the 13 payload
# features below are what the model actually trains on.
ZERO_SIGNAL_FEATURES = ["smtp_frac", "irc_frac"]
PAYLOAD_FEATURES = [
    "payload_len_mean", "payload_len_max", "payload_len_min", "payload_len_std",
    "http_frac", "https_frac", "dns_frac",
    "ssh_frac", "telnet_frac",
    "entropy_mean", "ascii_ratio_mean", "null_ratio_mean",
    "repeated_byte_ratio_mean",
]

DATA_FILE = "ACI-IoT/ACI-IoT-2023-with-payload.csv"


def main():
    parser = argparse.ArgumentParser(
        description="Train the expanded ACI-IoT model with payload features"
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-file", type=str, default=DATA_FILE,
                        help="CSV to load (relative to Datasets/)")
    parser.add_argument("--drop-features", type=str, default="",
                        help="Comma-separated numeric features to exclude from the profile "
                             "(e.g. 'Idle Mean,Idle Max' when the CSV stores them as epoch "
                             "timestamps). Default empty = unchanged profile.")
    parser.add_argument("--out-dir", type=str, default=str(DATA),
                        help="Artifact destination. Defaults to Datasets/ (deployed). Point at a "
                             "scratch dir for an experimental retrain so deployed files are untouched.")
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    print(f"Loading {args.data_file}...")
    df = pd.read_csv(DATA / args.data_file)
    print(f"  {len(df):,} rows, {df.shape[1]} columns")

    present_drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=present_drop)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Payload features are zeroed for flows without payload data; guard against NaN anyway.
    n_before = len(df)
    df.dropna(subset=PAYLOAD_FEATURES, inplace=True)
    n_dropped_payload = n_before - len(df)
    if n_dropped_payload:
        print(f"  Dropped {n_dropped_payload:,} rows with NaN payload features")

    # preprocess_dataframe derives numeric_cols later, so dropna on all non-cat/ip/label columns.
    non_feature_cols = set(CAT_COLS) | set(IP_COLS) | {LABEL_COL}
    numeric_candidates = [c for c in df.columns if c not in non_feature_cols]
    n_before = len(df)
    df.dropna(subset=numeric_candidates, inplace=True)
    n_dropped = n_before - len(df)
    if n_dropped:
        print(f"  Dropped {n_dropped:,} rows with missing numeric features")

    if pd.api.types.is_numeric_dtype(df[LABEL_COL]):
        _lm = joblib.load(ARTIFACTS / "flow_model" / "label_mapping.pkl")
        df[LABEL_COL] = df[LABEL_COL].map({k: v for k, v in _lm.items()})
        df.dropna(subset=[LABEL_COL], inplace=True)

    df = df.groupby(LABEL_COL, group_keys=False).filter(lambda x: len(x) >= MIN_CLASS_SIZE)
    df[LABEL_COL] = df[LABEL_COL].astype("category")
    print(f"\nClass distribution:")
    print(df[LABEL_COL].value_counts().to_string())

    # Adds port-range buckets and encodes categorical columns. The zero-signal
    # payload columns are always excluded; user --drop-features are appended.
    drop_features = list(dict.fromkeys(
        ZERO_SIGNAL_FEATURES + [c.strip() for c in args.drop_features.split(",") if c.strip()]
    ))
    missing = [c for c in drop_features if c not in df.columns]
    if missing:
        raise SystemExit(f"--drop-features: {missing} not present in {args.data_file}")
    if drop_features:
        print(f"\nDropping {len(drop_features)} feature(s): {', '.join(drop_features)}")
    df, numeric_cols, cat_cols, vocab_sizes, cat_mappings = preprocess_dataframe(
        df, CAT_COLS, LABEL_COL, IP_COLS, drop_features=drop_features
    )

    missing_payload = [c for c in PAYLOAD_FEATURES if c not in numeric_cols]
    if missing_payload:
        print(f"\nWARNING: payload features missing from numeric_cols: {missing_payload}")
        # ALL_REMOVED could filter them out; keep this guard.
    payload_in_profile = [c for c in PAYLOAD_FEATURES if c in numeric_cols]
    print(f"\nNumeric features: {len(numeric_cols)} "
          f"({len(numeric_cols) - len(payload_in_profile)} original + "
          f"{len(payload_in_profile)} payload)")
    print(f"Categorical: {cat_cols}, vocab: {vocab_sizes}")

    label_mapping = dict(enumerate(df[LABEL_COL].cat.categories))
    print(f"Classes ({len(label_mapping)}): {', '.join(label_mapping.values())}")

    joblib.dump(vocab_sizes, out_root / "vocab_sizes_expanded.pkl")
    df[LABEL_COL] = df[LABEL_COL].cat.codes
    joblib.dump(label_mapping, out_root / "label_mapping_expanded.pkl")
    joblib.dump(cat_mappings, out_root / "category_mapping_expanded.pkl")

    train_df, test_df, split_info = stratified_train_test_split(
        df, LABEL_COL, test_size=0.2, seed=args.seed
    )

    min_class_size = train_df[LABEL_COL].value_counts().min()
    balanced_dfs = []
    for label in train_df[LABEL_COL].unique():
        class_subset = train_df[train_df[LABEL_COL] == label]
        balanced_dfs.append(class_subset.sample(n=min_class_size, random_state=args.seed))
    balanced_train_df = pd.concat(balanced_dfs).reset_index(drop=True)
    print(f"\nBalanced training set: {len(balanced_train_df):,} rows; "
          f"test set: {len(test_df):,} rows")

    train_dataset = CSVDataset(balanced_train_df, numeric_cols, cat_cols, LABEL_COL, ip_cols=IP_COLS)
    test_dataset = CSVDataset(test_df, numeric_cols, cat_cols, LABEL_COL,
                              scaler=train_dataset.scaler, ip_cols=IP_COLS)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    embedding_dims = {col: min(50, (size + 1) // 2) for col, size in vocab_sizes.items()}

    print(f"\nModel: {len(numeric_cols)} numeric features, "
          f"{len(label_mapping)} classes, embeddings {embedding_dims}")

    model = SimpleNN(
        num_numeric_features=len(numeric_cols),
        num_classes=len(label_mapping),
        vocab_sizes=vocab_sizes,
        embedding_dims=embedding_dims,
    )
    model.to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"\nTraining for {args.epochs} epochs...")
    t0 = time.time()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for numeric_inputs, cat_inputs, targets, _ in train_loader:
            numeric_inputs = numeric_inputs.to(device)
            targets = targets.to(device)
            cat_inputs = {k: v.to(device) for k, v in cat_inputs.items()}
            predictions = model(numeric_inputs, cat_inputs)
            loss = loss_fn(predictions, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"  Epoch {epoch + 1}/{args.epochs}, Loss: {total_loss / len(train_loader):.4f}")

    elapsed = time.time() - t0
    print(f"Training done in {elapsed / 60:.1f} minutes")

    model.eval()
    test_numeric = torch.tensor(
        np.asarray(test_dataset.scaler.transform(test_df[numeric_cols]), dtype=np.float64),
        dtype=torch.float32
    ).to(device)
    test_cat = {k: torch.tensor(test_df[k].to_numpy(dtype=np.int64), dtype=torch.long).to(device)
                for k in cat_cols}
    test_targets = torch.tensor(test_df[LABEL_COL].to_numpy(), dtype=torch.long).to(device)

    with torch.no_grad():
        logits = model(test_numeric, test_cat)
        probs = torch.softmax(logits, dim=1)
        _, preds = torch.max(probs, dim=1)

    correct = (preds == test_targets).sum().item()
    accuracy = correct / len(test_targets)
    print(f"\nTest accuracy: {100 * accuracy:.2f}% ({correct}/{len(test_targets)})")

    from collections import Counter
    true_labels = test_targets.cpu().numpy()
    pred_labels = preds.cpu().numpy()
    for cls_id in range(len(label_mapping)):
        cls_name = label_mapping[cls_id]
        mask = true_labels == cls_id
        if mask.sum() == 0:
            continue
        cls_correct = (pred_labels[mask] == cls_id).sum()
        print(f"  {cls_name:<25} {100 * cls_correct / mask.sum():6.1f}% "
              f"({cls_correct}/{mask.sum()})")

    joblib.dump(train_dataset.scaler, out_root / "scaler_expanded.pkl")
    torch.save(model.state_dict(), out_root / "intrusion_detection_model_expanded.pth")
    test_df.to_csv(out_root / "test_data_expanded.csv", index=False)
    manifest = run_metadata(
        model=out_root / "intrusion_detection_model_expanded.pth",
        data=getattr(args, "data_file", None),
        seed=args.seed,
        split=out_root / "test_data_expanded.csv",
        config=vars(args),
        split_info=split_info,
        n_train=len(balanced_train_df),
        n_test=len(test_df),
        numeric_features=len(numeric_cols),
        classes=list(label_mapping.values()),
    )
    with open(out_root / "train_manifest_expanded.json", "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    print(f"\nArtifacts saved to {out_root}/")
    print("  intrusion_detection_model_expanded.pth")
    print("  scaler_expanded.pkl")
    print("  label_mapping_expanded.pkl")
    print("  vocab_sizes_expanded.pkl")
    print("  category_mapping_expanded.pkl")
    print("  test_data_expanded.csv")


if __name__ == "__main__":
    main()
