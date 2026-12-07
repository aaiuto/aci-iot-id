import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import CSVDataset, SimpleNN, derive_src_port_range, SRC_PORT_RANGE_COL
from repro import run_metadata, stratified_train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Datasets"
ARTIFACTS = ROOT / "artifacts"

# IPs are kept for graph storage but never fed to the model, which must
# generalize to unseen addresses.
LABEL_COL = "Label"
CAT_COLS = ["Src Port", "Dst Port", "Protocol"]
IP_COLS = ["Src IP", "Dst IP"]
DROP_COLS = ["Flow ID", "Timestamp", "Connection Type"]

# Redundant combinations of other features (ratios, sums, correlated statistics).
TIER_2_REMOVED = [
    "Fwd Bulk Rate Avg", "Bwd Bulk Rate Avg",
    "Fwd Segment Size Avg", "Average Packet Size",
    "Fwd Packet/Bulk Avg", "Bwd Packet/Bulk Avg",
    "Fwd IAT Total", "Bwd IAT Total",
    "Fwd Packet Length Max", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Std",
]

# Features removed by the validated pruning study; keep this exact set so
# retrained models match the validated feature profile.
PRUNED_FEATURES = [
    "Bwd Segment Size Avg", "Bwd Packet Length Mean",
    "Idle Min", "Idle Std",
    "Total Fwd Packet", "Total Bwd packets", "Total Length of Bwd Packet",
    "Bwd Header Length", "ACK Flag Count",
    "ECE Flag Count",
]

ALL_REMOVED = TIER_2_REMOVED + PRUNED_FEATURES

# Classes below this size are too sparse to train or validate reliably.
MIN_CLASS_SIZE = 1000


def seed_everything(seed):
    """Seed all RNGs for reproducible runs; warn rather than fail on non-deterministic ops."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Must be set before the first CUDA context is created.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except (AttributeError, RuntimeError):
        pass


def build_early_stopping_datasets(balanced_df, numeric_cols, cat_cols, label_col,
                                  ip_cols, seed):
    """Fit one scaler on the training slice and reuse it for validation losses."""
    train_part, val_part, _ = stratified_train_test_split(
        balanced_df, label_col, test_size=0.1, seed=seed
    )
    train_ds = CSVDataset(train_part, numeric_cols, cat_cols, label_col,
                          ip_cols=ip_cols)
    val_ds = CSVDataset(val_part, numeric_cols, cat_cols, label_col,
                        ip_cols=ip_cols, scaler=train_ds.scaler)
    return train_ds, val_ds, train_part, val_part


def _encode_with_saved(df, col, saved_map, saved_vocab):
    """Encode with saved codes so a subset re-fit stays compatible with deployed weights."""
    df[col] = df[col].map(saved_map).fillna(0).astype(int)


def preprocess_dataframe(df, cat_cols, label_col, ip_cols, reuse_mappings=False,
                         saved_mappings=None, saved_vocab=None, drop_features=()):
    """Encode categoricals and derive the feature layout in place.

    Codes are offset by +1 so 0 stays free for padding; ``cat_mappings`` is the
    raw-value-to-code lookup new data must use at inference.
    """
    # Derive from the raw port before it is encoded, and before numeric_cols is
    # computed so the new column is part of the model's feature profile.
    df = derive_src_port_range(df)

    # ``drop_features`` excludes columns (e.g. epoch-timestamp-like Idle stats)
    # that would let the model key on capture wall-clock instead of traffic.
    drop_set = {c for c in drop_features}
    numeric_cols = [col for col in df.columns
                    if col not in cat_cols
                    and col not in ip_cols
                    and col != label_col
                    and col not in ALL_REMOVED
                    and col not in drop_set]
    vocab_sizes = {}
    cat_mappings = {}

    for col in cat_cols:
        if reuse_mappings and saved_mappings and col in saved_mappings:
            # Keep deployed codes when re-fitting on a subset.
            _encode_with_saved(df, col, saved_mappings[col], saved_vocab.get(col))
            vocab_sizes[col] = saved_vocab.get(col, df[col].nunique() + 1)
            cat_mappings[col] = dict(saved_mappings[col])
            continue
        df[col] = df[col].astype("category")
        # Offset codes by +1 so 0 can be reserved for padding by nn.Embedding.
        vocab_sizes[col] = len(df[col].cat.categories) + 1
        cat_mappings[col] = {value: i + 1 for i, value in enumerate(df[col].cat.categories)}
        df[col] = df[col].cat.codes + 1

    return df, numeric_cols, cat_cols, vocab_sizes, cat_mappings


def _backup_deployed(path: Path) -> None:
    """Copy an existing deployed artifact to a timestamped .bak before overwriting.

    Fires only when the path resolves inside artifacts/flow_model (directly or
    through a Datasets/ compatibility symlink); scratch out-dirs are untouched.
    """
    real = path.resolve()
    if real.parent == (ARTIFACTS / "flow_model").resolve() and path.exists():
        bak = real.with_name(f"{real.name}.bak-{time.strftime('%Y%m%dT%H%M%S')}")
        n = 0
        while bak.exists():
            n += 1
            bak = real.with_name(f"{real.name}.bak-{time.strftime('%Y%m%dT%H%M%S')}-{n}")
        shutil.copy2(real, bak)
        print(f"  backed up existing {real.name} -> {bak.name}")


def _dump_category_mapping(df, cat_mappings, vocab_sizes, label_mapping, force=False,
                           out_root=None):
    """Verify re-derived vocab/label mappings against saved artifacts, then persist.

    A mismatch means the data or feature profile changed after training, so the
    map is only written with ``--force``; otherwise inference would use wrong codes.
    """
    print(f"\nPreprocessed {len(df):,} rows; re-derived categorical mappings:")
    for col, mapping in cat_mappings.items():
        print(f"  {col:<10} {len(mapping):>6} distinct values  "
              f"(codes 1..{len(mapping)}, 0 reserved for padding)")

    vocab_path, label_path = ARTIFACTS / "flow_model" / "vocab_sizes.pkl", ARTIFACTS / "flow_model" / "label_mapping.pkl"
    saved_vocab = joblib.load(vocab_path) if vocab_path.exists() else None
    saved_labels = joblib.load(label_path) if label_path.exists() else None

    consistent = True
    if saved_vocab is None:
        print("  note: no saved vocab_sizes.pkl to compare against")
    elif saved_vocab != vocab_sizes:
        consistent = False
        print(f"  MISMATCH vocab: saved {saved_vocab} vs re-derived {vocab_sizes}")
    else:
        print("  vocab sizes match the saved artifact")
    if saved_labels is None:
        print("  note: no saved label_mapping.pkl to compare against")
    elif saved_labels != label_mapping:
        consistent = False
        print(f"  MISMATCH labels: saved {saved_labels} vs re-derived {label_mapping}")
    else:
        print("  label mapping matches the saved artifact")

    out = (Path(out_root) if out_root is not None else ARTIFACTS / "flow_model") / "category_mapping.pkl"
    if consistent:
        _backup_deployed(out)
        joblib.dump(cat_mappings, out)
        print(f"OK: mappings are consistent with the trained model -> wrote {out}")
    elif force:
        _backup_deployed(out)
        joblib.dump(cat_mappings, out)
        print(f"WARNING: mismatch, but --force given -> wrote {out} anyway; "
              "the trained weights will misread these codes until retraining.")
    else:
        print("Refused to write category_mapping.pkl (mismatch with the trained model).")
        print("Re-run full training to refresh all artifacts, or pass --force.")


def main():
    parser = argparse.ArgumentParser(description="Train the ACI-IoT intrusion-detection model")
    parser.add_argument("--batch_size", type=int, default=64, help="Input batch size for training")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate for the optimizer")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible runs")
    parser.add_argument("--data-file", type=str, default="ACI-IoT/ACI-IoT-2023.csv",
                        help="CSV to load (relative to Datasets/). Default is the full in-domain "
                             "capture; pass e.g. 'test_data.csv' for a smaller, RAM-safe re-fit.")
    parser.add_argument("--dump-mapping", action="store_true",
                        help="Stop after preprocessing: verify the re-derived mappings "
                             "against the saved artifacts and (re)write "
                             "artifacts/flow_model/category_mapping.pkl, without training")
    parser.add_argument("--force", action="store_true",
                        help="With --dump-mapping: write the mapping even if the saved "
                             "artifacts disagree (the trained weights may not match it)")
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="Dropout probability inserted after each hidden ReLU during "
                             "training. Default 0.0 (off) -> byte-identical behaviour to "
                             "a plain retrain. Dropout layers are train-time only; inference "
                             "loads the saved state dict into a fresh default model.")
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="CrossEntropy label smoothing (0.0 = off, current behaviour). "
                             "Softens one-hot targets by mixing in a uniform distribution "
                             "over classes; helps prevent overconfident logits.")
    parser.add_argument("--early-stopping-patience", type=int, default=0,
                        help="Stop training after this many epochs without a validation-loss "
                             "improvement (0 = off, current behaviour). A 10%% held-out slice "
                             "of the balanced training set is used as validation; the saved "
                             "checkpoint is the best-validation-epoch state, not the last.")
    parser.add_argument("--reuse-mappings", action="store_true",
                        help="Keep the saved full-capture categorical mappings (Datasets/"
                             "category_mapping.pkl + vocab_sizes.pkl) instead of re-deriving "
                             "them from this data file. Use when re-fitting on a SUBSET "
                             "(e.g. test_data.csv) so the embedding vocabularies stay the "
                             "deployed full-capture ones and unseen live ports still encode to 0.")
    parser.add_argument("--drop-features", type=str, default="",
                        help="Comma-separated numeric feature names to exclude from the trained "
                             "profile (applied on top of the built-in pruning). Use this to "
                             "retrain without absolute-time columns, e.g. "
                             "'Idle Mean,Idle Std,Idle Max,Idle Min' when the source CSV stores "
                             "them as epoch timestamps. Default empty = unchanged profile.")
    parser.add_argument("--out-dir", type=str, default=str(ARTIFACTS / "flow_model"),
                        help="Directory to write the trained artifact set (scaler/model/"
                             "vocab_sizes/label_mapping/category_mapping). Defaults to "
                             "artifacts/flow_model/, the deployed location; existing files "
                             "there are copied to timestamped .bak backups first. Run records "
                             "(test split, training manifest) always go to Datasets/outputs/. "
                             "Point this at a scratch dir for an experimental retrain so "
                             "deployed files stay untouched.")
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)

    saved_mappings = saved_vocab = None
    if args.reuse_mappings:
        try:
            saved_mappings = joblib.load(ARTIFACTS / "flow_model" / "category_mapping.pkl")
            saved_vocab = joblib.load(ARTIFACTS / "flow_model" / "vocab_sizes.pkl")
            print(f"--reuse-mappings: keeping saved vocab "
                  f"{saved_vocab} (subset re-fit stays compatible with live traffic)")
        except FileNotFoundError:
            print("--reuse-mappings: no saved mappings found; re-deriving from the data file")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    df = pd.read_csv(DATA / args.data_file)
    # Preprocessed files may already lack some bookkeeping columns.
    present_drop = [c for c in DROP_COLS if c in df.columns]
    pruned_df = df.drop(columns=present_drop)
    pruned_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    pruned_df.dropna(inplace=True)

    # Preprocessed files store integer class codes; the pipeline expects names.
    if LABEL_COL in pruned_df.columns and pd.api.types.is_numeric_dtype(pruned_df[LABEL_COL]):
        _lm = joblib.load(ARTIFACTS / "flow_model" / "label_mapping.pkl")
        pruned_df[LABEL_COL] = pruned_df[LABEL_COL].map({k: v for k, v in _lm.items()})

    pruned_df = pruned_df.groupby(LABEL_COL, group_keys=False).filter(lambda x: len(x) >= MIN_CLASS_SIZE)
    pruned_df[LABEL_COL] = pruned_df[LABEL_COL].astype("category")

    drop_features = [c.strip() for c in args.drop_features.split(",") if c.strip()]
    missing = [c for c in drop_features if c not in pruned_df.columns]
    if missing:
        raise SystemExit(
            f"--drop-features: {missing} not present in {args.data_file}. "
            f"Available numeric columns include: {sorted(pruned_df.columns)[:8]} ..."
        )
    if drop_features:
        print(f"Dropping {len(drop_features)} feature(s) from the profile: "
              f"{', '.join(drop_features)}")

    pruned_df, numeric_cols, cat_cols, vocab_sizes, cat_mappings = preprocess_dataframe(
        pruned_df, CAT_COLS, LABEL_COL, IP_COLS,
        reuse_mappings=args.reuse_mappings,
        saved_mappings=saved_mappings, saved_vocab=saved_vocab,
        drop_features=drop_features,
    )
    label_mapping = dict(enumerate(pruned_df[LABEL_COL].cat.categories))
    print(f"Keeping {len(label_mapping)} classes: {', '.join(label_mapping.values())}")

    if args.dump_mapping:
        _dump_category_mapping(pruned_df, cat_mappings, vocab_sizes, label_mapping,
                               force=args.force, out_root=out_root)
        return

    _backup_deployed(out_root / "vocab_sizes.pkl")
    joblib.dump(vocab_sizes, out_root / "vocab_sizes.pkl")
    pruned_df[LABEL_COL] = pruned_df[LABEL_COL].cat.codes
    _backup_deployed(out_root / "label_mapping.pkl")
    joblib.dump(label_mapping, out_root / "label_mapping.pkl")
    _backup_deployed(out_root / "category_mapping.pkl")
    joblib.dump(cat_mappings, out_root / "category_mapping.pkl")

    # The scaler is fit before the split so train and test share one
    # standardization.
    train_df, test_df, split_info = stratified_train_test_split(
        pruned_df, LABEL_COL, test_size=0.2, seed=args.seed
    )

    # Balance only training data; the test set keeps its natural distribution.
    min_class_size = train_df[LABEL_COL].value_counts().min()
    balanced_dfs = []
    for label in train_df[LABEL_COL].unique():
        class_subset = train_df[train_df[LABEL_COL] == label]
        balanced_dfs.append(class_subset.sample(n=min_class_size, random_state=args.seed))
    balanced_train_df = pd.concat(balanced_dfs).reset_index(drop=True)
    print(f"Balanced training set: {len(balanced_train_df):,} rows; test set: {len(test_df):,} rows")

    # With early stopping the scaler is fit on the training slice and shared by
    # train, validation, and test — never refit on validation.
    if args.early_stopping_patience > 0:
        train_dataset, val_dataset, train_part, val_part = build_early_stopping_datasets(
            balanced_train_df, numeric_cols, cat_cols, LABEL_COL, IP_COLS, args.seed
        )
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
        print(f"Early stopping: train={len(train_part):,} val={len(val_part):,}")
    else:
        train_dataset = CSVDataset(balanced_train_df, numeric_cols, cat_cols, LABEL_COL, ip_cols=IP_COLS)
        val_loader = None
    test_dataset = CSVDataset(test_df, numeric_cols, cat_cols, LABEL_COL, scaler=train_dataset.scaler)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    # Rule of thumb: half the vocab size, capped at 50.
    embedding_dims = {}
    for col, size in vocab_sizes.items():
        embedding_dims[col] = min(50, (size + 1) // 2)

    model = SimpleNN(
        num_numeric_features=len(numeric_cols),
        num_classes=len(label_mapping),
        vocab_sizes=vocab_sizes,
        embedding_dims=embedding_dims,
        dropout_p=args.dropout,
    )
    model.to(device)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    def _val_loss():
        model.eval()
        total = 0.0
        with torch.no_grad():
            for numeric_inputs, cat_inputs, targets, _ in val_loader:
                numeric_inputs = numeric_inputs.to(device)
                targets = targets.to(device)
                cat_inputs = {k: v.to(device) for k, v in cat_inputs.items()}
                loss = loss_fn(model(numeric_inputs, cat_inputs), targets)
                total += loss.item()
        model.train()
        return total / len(val_loader)

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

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

        msg = f"Epoch {epoch + 1}/{args.epochs}, Average Loss: {total_loss / len(train_loader):.4f}"
        if val_loader is not None:
            v_loss = _val_loss()
            msg += f", Val Loss: {v_loss:.4f}"
            if v_loss < best_val:
                best_val = v_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= args.early_stopping_patience:
                    msg += f" -- early stop (best val loss {best_val:.4f})"
                    print(msg)
                    break
        print(msg)

    # With early stopping, save the best-validation-epoch weights.
    if best_state is not None:
        model.load_state_dict(best_state)
    _backup_deployed(out_root / "scaler.pkl")
    joblib.dump(train_dataset.scaler, out_root / "scaler.pkl")
    _backup_deployed(out_root / "intrusion_detection_model.pth")
    torch.save(model.state_dict(), out_root / "intrusion_detection_model.pth")
    print("Model saved")
    # Keep this split separate from the canonical Datasets/test_data.csv so a
    # training run cannot overwrite the evaluation set.
    # Run records stay in the gitignored data area even when the artifact
    # set is written to the deployed location.
    out_dir = DATA / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    test_df.to_csv(out_dir / "train_test_split.csv", index=False)
    print(f"Saved test split -> {out_dir / 'train_test_split.csv'}")
    # Record the configuration and environment needed to interpret this checkpoint.
    manifest = run_metadata(
        model=out_root / "intrusion_detection_model.pth",
        data=args.data_file,
        seed=args.seed,
        split=out_dir / "train_test_split.csv",
        config=vars(args),
        split_info=split_info,
        n_train=len(balanced_train_df),
        n_test=len(test_df),
        numeric_features=len(numeric_cols),
        classes=list(label_mapping.values()),
    )
    with open(out_dir / "train_manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    print(f"Saved training manifest -> {out_dir / 'train_manifest.json'}")


if __name__ == "__main__":
    main()
