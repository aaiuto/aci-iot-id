"""Train the CNN + MLP model for ACI-IoT intrusion detection.

This script trains a combined CNN (payload byte sequences) + MLP (tabular
features) model on the ACI-IoT dataset. It replaces the hand-crafted payload
features used in the expanded model with learned CNN embeddings.

Usage:
    python data_prep/train_cnn.py --epochs 30 --batch_size 128 --lr 0.001
    python data_prep/train_cnn.py --epochs 30 --batch_size 128 --lr 0.001 \
        --cnn-embedding-dim 128 --hidden-layers 512,256 --dropout 0.4

Artifacts are written to Datasets/ with _cnn suffix so deployed models are
never overwritten.
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_prep"))

from train_model import (
    CAT_COLS, IP_COLS, LABEL_COL, DROP_COLS,
    MIN_CLASS_SIZE,
    preprocess_dataframe, seed_everything,
)
from repro import run_metadata, stratified_train_test_split
from cnn_dataset import CNNPayloadDataset, build_payload_dict
from cnn_model import CNNMLP, build_cnn_mlp

DATA = ROOT / "Datasets"
ARTIFACTS = ROOT / "artifacts"
PAYLOAD_CSV = DATA / "ACI-IoT" / "ACI-IoT-2023-Payload.csv"


def main():
    parser = argparse.ArgumentParser(
        description="Train CNN + MLP model for ACI-IoT intrusion detection"
    )
    # Data
    parser.add_argument("--data-file", type=str, default="ACI-IoT/ACI-IoT-2023.csv",
                        help="CSV to load (relative to Datasets/)")
    parser.add_argument("--payload-csv", type=str, default=str(PAYLOAD_CSV),
                        help="Path to payload CSV with hex-encoded payloads")
    parser.add_argument("--sample-packets", type=int, default=0,
                        help="If >0, only process the first N packets "
                             "(for quick testing; 0 = all)")
    parser.add_argument("--drop-features", type=str, default="",
                        help="Comma-separated numeric features to exclude "
                             "(e.g. 'Idle Mean,Idle Max')")
    # CNN
    parser.add_argument("--cnn-input-len", type=int, default=512,
                        help="Byte-sequence length for CNN input")
    parser.add_argument("--cnn-embedding-dim", type=int, default=64,
                        help="CNN output embedding dimension")
    parser.add_argument("--cnn-channels", type=str, default="32,64",
                        help="Comma-separated CNN channel sizes")
    parser.add_argument("--cnn-kernel-sizes", type=str, default="8,5",
                        help="Comma-separated CNN kernel sizes")
    parser.add_argument("--cnn-strides", type=str, default="2,1",
                        help="Comma-separated CNN strides")
    # MLP
    parser.add_argument("--hidden-layers", type=str, default="256,128",
                        help="Comma-separated MLP hidden layer sizes")
    parser.add_argument("--dropout", type=float, default=0.3,
                        help="Dropout probability for MLP")
    # Training
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=str(DATA),
                        help="Artifact destination. Defaults to Datasets/")
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Parse list args
    cnn_channels = [int(x) for x in args.cnn_channels.split(",")]
    cnn_kernel_sizes = [int(x) for x in args.cnn_kernel_sizes.split(",")]
    cnn_strides = [int(x) for x in args.cnn_strides.split(",")]
    hidden_layers = [int(x) for x in args.hidden_layers.split(",")]

    # ----------------------------------------------------------------
    # 1. Load and preprocess tabular data
    # ----------------------------------------------------------------
    print(f"\n{'='*60}")
    print("Step 1: Loading and preprocessing tabular data")
    print(f"{'='*60}")

    df = pd.read_csv(DATA / args.data_file)
    print(f"  {len(df):,} rows, {df.shape[1]} columns")

    # Keep "Flow ID" so it can be matched against the payload CSV;
    # drop the other non-feature columns.
    present_drop = [c for c in DROP_COLS if c in df.columns and c != "Flow ID"]
    df = df.drop(columns=present_drop)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    # Filter classes
    if pd.api.types.is_numeric_dtype(df[LABEL_COL]):
        _lm = joblib.load(ARTIFACTS / "flow_model" / "label_mapping.pkl")
        df[LABEL_COL] = df[LABEL_COL].map({k: v for k, v in _lm.items()})
        df.dropna(subset=[LABEL_COL], inplace=True)

    df = df.groupby(LABEL_COL, group_keys=False).filter(
        lambda x: len(x) >= MIN_CLASS_SIZE
    )
    df[LABEL_COL] = df[LABEL_COL].astype("category")
    print(f"\n  Class distribution:")
    print(df[LABEL_COL].value_counts().to_string())

    # Drop features
    drop_features = [c.strip() for c in args.drop_features.split(",") if c.strip()]
    # Exclude the Flow ID column (a string identifier) from numeric features
    if "Flow ID" not in drop_features:
        drop_features.append("Flow ID")
    if drop_features:
        print(f"\n  Dropping {len(drop_features)} feature(s): {', '.join(drop_features)}")
    df, numeric_cols, cat_cols, vocab_sizes, cat_mappings = preprocess_dataframe(
        df, CAT_COLS, LABEL_COL, IP_COLS, drop_features=drop_features
    )

    print(f"\n  Numeric features: {len(numeric_cols)}")
    print(f"  Categorical: {cat_cols}")
    print(f"  Vocab sizes: {vocab_sizes}")

    # ----------------------------------------------------------------
    # 2. Load payload byte sequences
    # ----------------------------------------------------------------
    print(f"\n{'='*60}")
    print("Step 2: Loading payload byte sequences")
    print(f"{'='*60}")

    sample_nrows = args.sample_packets if args.sample_packets > 0 else None
    payload_dict = build_payload_dict(
        args.payload_csv,
        seq_len=args.cnn_input_len,
        sample_nrows=sample_nrows,
    )
    print(f"  Loaded {len(payload_dict):,} flow payloads "
          f"(max seq_len={args.cnn_input_len})")

    # ----------------------------------------------------------------
    # 3. Split and build datasets
    # ----------------------------------------------------------------
    print(f"\n{'='*60}")
    print("Step 3: Train/test split and dataset creation")
    print(f"{'='*60}")

    label_mapping = dict(enumerate(df[LABEL_COL].cat.categories))
    print(f"\n  Classes ({len(label_mapping)}): {', '.join(label_mapping.values())}")

    df[LABEL_COL] = df[LABEL_COL].cat.codes
    train_df, test_df, split_info = stratified_train_test_split(
        df, LABEL_COL, test_size=0.2, seed=args.seed
    )

    # Build datasets
    print("\n  Building CNNPayloadDataset...")
    train_ds = CNNPayloadDataset(
        train_df, payload_dict, numeric_cols, cat_cols, LABEL_COL,
        ip_cols=IP_COLS, seq_len=args.cnn_input_len,
    )
    test_ds = CNNPayloadDataset(
        test_df, payload_dict, numeric_cols, cat_cols, LABEL_COL,
        ip_cols=IP_COLS, seq_len=args.cnn_input_len,
        scaler=train_ds.scaler,
    )

    print(f"  Train: {len(train_ds):,}, Test: {len(test_ds):,}")

    # Balance training set
    min_class_size = train_ds.labels[train_ds.labels >= 0].max() + 1
    class_counts = np.bincount(train_ds.labels, minlength=min_class_size)
    min_class_size = class_counts[class_counts > 0].min()
    print(f"  Min class size: {min_class_size}")

    # ----------------------------------------------------------------
    # 4. Build model
    # ----------------------------------------------------------------
    print(f"\n{'='*60}")
    print("Step 4: Building CNN + MLP model")
    print(f"{'='*60}")

    model = build_cnn_mlp(
        num_numeric_features=len(numeric_cols),
        num_classes=len(label_mapping),
        vocab_sizes=vocab_sizes,
        embedding_dims=None,  # Will be computed internally
        cnn_input_len=args.cnn_input_len,
        cnn_embedding_dim=args.cnn_embedding_dim,
        cnn_channels=cnn_channels,
        cnn_kernel_sizes=cnn_kernel_sizes,
        cnn_strides=cnn_strides,
        hidden_layers=hidden_layers,
        dropout_p=args.dropout,
        device=device,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Device: {device}")

    # ----------------------------------------------------------------
    # 5. Train
    # ----------------------------------------------------------------
    print(f"\n{'='*60}")
    print("Step 5: Training")
    print(f"{'='*60}")

    # Balanced DataLoader
    def _balanced_indices(labels, min_size):
        indices = []
        for label in range(min_size):
            class_indices = np.where(labels == label)[0]
            if len(class_indices) > 0:
                indices.append(class_indices[:min_size])
        return np.concatenate(indices)

    train_indices = _balanced_indices(train_ds.labels, min_class_size)
    train_sampler = torch.utils.data.RandomSampler(
        train_indices, replacement=True, num_samples=len(train_indices) * 3
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=train_sampler,
        num_workers=0, pin_memory=False,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=False,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    max_grad_norm = 1.0  # Gradient clipping to prevent NaN

    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        t0 = time.time()

        for batch_idx, (numeric_x, cat_indices, labels, ips, payloads) in enumerate(train_loader):
            numeric_x = numeric_x.to(device)
            labels = labels.to(device)
            payloads = payloads.to(device).float()  # CNN expects float

            # Convert cat_indices dict to tensors on device
            cat_indices_dev = {k: v.to(device) for k, v in cat_indices.items()}

            optimizer.zero_grad()
            logits = model(numeric_x, cat_indices_dev, payloads)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            train_loss += loss.item()
            train_correct += (logits.argmax(1) == labels).sum().item()
            train_total += labels.size(0)

        scheduler.step()

        # Validate
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0

        with torch.no_grad():
            for numeric_x, cat_indices, labels, ips, payloads in test_loader:
                numeric_x = numeric_x.to(device)
                labels = labels.to(device)
                payloads = payloads.to(device).float()
                cat_indices_dev = {k: v.to(device) for k, v in cat_indices.items()}

                logits = model(numeric_x, cat_indices_dev, payloads)
                loss = criterion(logits, labels)
                val_loss += loss.item()
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        elapsed = time.time() - t0

        print(f"  Epoch {epoch:3d}/{args.epochs} | "
              f"Train Loss: {train_loss/len(train_loader):.4f} | "
              f"Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss/len(test_loader):.4f} | "
              f"Val Acc: {val_acc:.4f} | "
              f"{elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            print(f"    ^ New best validation accuracy: {val_acc:.4f}")

    # ----------------------------------------------------------------
    # 6. Save artifacts
    # ----------------------------------------------------------------
    print(f"\n{'='*60}")
    print("Step 6: Saving artifacts")
    print(f"{'='*60}")

    # Load best state
    if best_state is not None:
        model.load_state_dict(best_state)

    # Save model
    model_path = out_root / "intrusion_detection_model_cnn.pth"
    torch.save(model.state_dict(), model_path)
    print(f"  Model: {model_path}")

    # Save scalers and mappings
    joblib.dump(train_ds.scaler, out_root / "scaler_cnn.pkl")
    joblib.dump(label_mapping, out_root / "label_mapping_cnn.pkl")
    joblib.dump(cat_mappings, out_root / "category_mapping_cnn.pkl")
    joblib.dump(vocab_sizes, out_root / "vocab_sizes_cnn.pkl")

    # Save CNN config
    cnn_config = {
        "cnn_input_len": args.cnn_input_len,
        "cnn_embedding_dim": args.cnn_embedding_dim,
        "cnn_channels": cnn_channels,
        "cnn_kernel_sizes": cnn_kernel_sizes,
        "cnn_strides": cnn_strides,
        "hidden_layers": hidden_layers,
        "dropout": args.dropout,
        "num_numeric_features": len(numeric_cols),
        "num_classes": len(label_mapping),
        "vocab_sizes": vocab_sizes,
        "cat_cols": cat_cols,
        "numeric_cols": numeric_cols,
    }
    with open(out_root / "cnn_config.json", "w") as f:
        json.dump(cnn_config, f, indent=2)
    print(f"  Config: {out_root / 'cnn_config.json'}")

    # Save metadata
    metadata = run_metadata(
        script=str(Path(__file__).relative_to(ROOT)),
        commit=None,  # Set if git is available
        library_versions={"torch": torch.__version__},
        config={
            "batch_size": args.batch_size,
            "lr": args.lr,
            "epochs": args.epochs,
            "seed": args.seed,
            "cnn_input_len": args.cnn_input_len,
            "cnn_embedding_dim": args.cnn_embedding_dim,
            "hidden_layers": hidden_layers,
            "dropout": args.dropout,
        },
        split=split_info,
    )
    with open(out_root / "train_manifest_cnn.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"  Manifest: {out_root / 'train_manifest_cnn.json'}")

    print(f"\nDone! Best validation accuracy: {best_val_acc:.4f}")
    return model, best_val_acc


if __name__ == "__main__":
    main()
