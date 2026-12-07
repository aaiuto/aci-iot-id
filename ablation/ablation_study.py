"""Ablate tiered numeric feature subsets, retraining and evaluating each configuration."""

import argparse
import json
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import CSVDataset, SimpleNN, derive_src_port_range, SRC_PORT_RANGE_COL
from eval_metrics import evaluate

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Datasets"
ARTIFACTS = ROOT / "artifacts"
OUT = DATA / "ablation"  # gitignored output directory

# Near-constant bookkeeping columns, safe to remove.
TIER_1 = [
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
    "Subflow Fwd Packets", "Subflow Fwd Bytes",
    "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Fwd Init Win Bytes", "Bwd Init Win Bytes",
    "Fwd Act Data Pkts",
]

# Likely redundant linear/ratio combinations.
TIER_2 = [
    "Fwd Bulk Rate Avg", "Bwd Bulk Rate Avg",
    "Fwd Segment Size Avg", "Average Packet Size",
    "Fwd Packet/Bulk Avg", "Bwd Packet/Bulk Avg",
    # count x mean IAT, so redundant with its components
    "Fwd IAT Total", "Bwd IAT Total",
    # length spread stats tightly correlated with the mean
    "Fwd Packet Length Max", "Fwd Packet Length Std", "Fwd Packet Length Variance",
    "Bwd Packet Length Max", "Bwd Packet Length Std", "Bwd Packet Length Variance",
    "Total Length of Fwd Packet Max", "Total Length of Fwd Packet Std",
    "Total Length of Fwd Packet Variance",
    "Total Length of Bwd Packet Max", "Total Length of Bwd Packet Std",
    "Total Length of Bwd Packet Variance",
]

# Rates carry no class-separating information in this dataset.
TIER_3 = [
    "Flow Bytes/s", "Flow Packets/s",
    "Fwd Bytes/s", "Bwd Bytes/s",
]


def classify_feature(col):
    """Return 'tier1', 'tier2', 'tier3', or 'core' for a feature name."""
    if col in TIER_1:
        return "tier1"
    if col in TIER_2:
        return "tier2"
    if col in TIER_3:
        return "tier3"
    return "core"


CONFIGS = {
    "baseline":       set(),
    "no_tier1":       set(TIER_1),
    "no_tier2_only":  set(TIER_2),
    "no_tier1_2":     set(TIER_1) | set(TIER_2),
    "no_tier1_2_3":   set(TIER_1) | set(TIER_2) | set(TIER_3),
}


LABEL_COL = "Label"
CAT_COLS = ["Src Port", "Dst Port", "Protocol"]
IP_COLS = ["Src IP", "Dst IP"]
MIN_CLASS_SIZE = 1000


def preprocess_dataframe(df, cat_cols, label_col, ip_cols):
    """Derive the port range, encode categoricals, and return the numeric layout."""
    df = derive_src_port_range(df)
    numeric_cols = [
        col for col in df.columns
        if col not in cat_cols and col not in ip_cols and col != label_col
    ]
    vocab_sizes = {}
    cat_mappings = {}
    for col in cat_cols:
        df[col] = df[col].astype("category")
        vocab_sizes[col] = len(df[col].cat.categories) + 1
        cat_mappings[col] = {
            value: i + 1 for i, value in enumerate(df[col].cat.categories)
        }
        df[col] = df[col].cat.codes + 1
    return df, numeric_cols, cat_cols, vocab_sizes, cat_mappings


def train_with_features(numeric_cols, feature_subset, label_mapping,
                        cat_cols, vocab_sizes, embedding_dims,
                        train_df, test_df, args, seed):
    """Train on a numeric subset; return model, scaler, kept columns, and eval outputs."""
    kept_cols = [c for c in numeric_cols if c in feature_subset]
    print(f"  Features: {len(kept_cols)} (dropped {len(numeric_cols) - len(kept_cols)})")
    if len(kept_cols) != len(numeric_cols):
        print(f"  Dropped: {', '.join(sorted(set(numeric_cols) - set(kept_cols)))}")

    train_dataset = CSVDataset(
        train_df, kept_cols, cat_cols, LABEL_COL, ip_cols=IP_COLS,
    )
    test_dataset = CSVDataset(
        test_df, kept_cols, cat_cols, LABEL_COL,
        scaler=train_dataset.scaler,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
    )

    model = SimpleNN(
        num_numeric_features=len(kept_cols),
        num_classes=len(label_mapping),
        vocab_sizes=vocab_sizes,
        embedding_dims=embedding_dims,
    )
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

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

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"    Epoch {epoch + 1}/{args.epochs}, Loss: {total_loss / len(train_loader):.4f}")

    model.eval()
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for numeric_inputs, cat_inputs, targets, _ in test_loader:
            numeric_inputs = numeric_inputs.to(device)
            cat_inputs = {k: v.to(device) for k, v in cat_inputs.items()}
            logits = model(numeric_inputs, cat_inputs)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(targets.numpy())

    label_names = list(label_mapping.values())
    metrics = evaluate(np.array(all_labels), np.array(all_preds), label_names)

    return {
        "model": model,
        "scaler": train_dataset.scaler,
        "kept_cols": kept_cols,
        "metrics": metrics,
        "test_predictions": np.array(all_preds),
        "test_labels": np.array(all_labels),
        "label_names": label_names,
    }


def run_fixture_gate(config_result, fixtures_dir):
    """Reassemble each fixture pcap and report its majority predicted class."""
    from run_live_flows import FlowReassembler, predict_chunk, flows_from_pcap

    model = config_result["model"]
    scaler = config_result["scaler"]
    label_mapping = {v: k for k, v in enumerate(config_result["label_names"])}
    cat_mappings = joblib.load(ARTIFACTS / "flow_model" / "category_mapping.pkl")
    vocab_sizes = joblib.load(ARTIFACTS / "flow_model" / "vocab_sizes.pkl")

    fixtures = sorted(Path(fixtures_dir).glob("*.pcap"))
    results = {}

    for fpath in fixtures:
        fname = fpath.stem
        print(f"    Fixture: {fname}")

        # Match the live-inference reassembly path.
        try:
            closed_flows = flows_from_pcap(str(fpath), density=False, scaler=None)
        except Exception as e:
            print(f"      Error reading pcap: {e}")
            continue

        if not closed_flows:
            print(f"      No flows reassembled")
            continue

        preds = []
        confs = []
        for flow in closed_flows:
            try:
                feat_vec, _ = predict_chunk(
                    flow, scaler, cat_mappings, vocab_sizes, label_mapping,
                    use_density=False, use_calibration=False,
                )
                device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
                model.eval()
                with torch.no_grad():
                    numeric_x = torch.tensor(
                        [feat_vec], dtype=torch.float32, device=device
                    )
                    cat_indices = {
                        "Src Port": torch.tensor(
                            [[flow.get("Src Port", 0)]], dtype=torch.long, device=device
                        ),
                        "Dst Port": torch.tensor(
                            [[flow.get("Dst Port", 0)]], dtype=torch.long, device=device
                        ),
                        "Protocol": torch.tensor(
                            [[flow.get("Protocol", 0)]], dtype=torch.long, device=device
                        ),
                    }
                    logits = model(numeric_x, cat_indices)
                    probs = torch.softmax(logits, dim=1)
                    pred = torch.argmax(logits, dim=1).item()
                    conf = probs[0, pred].item()
                    preds.append(pred)
                    confs.append(conf)
            except Exception as e:
                continue

        if preds:
            from collections import Counter
            most_common = Counter(preds).most_common(1)[0][0]
            avg_conf = np.mean(confs)
            pred_name = config_result["label_names"][most_common]
            truth_map = {
                "benign": "Benign",
                "dict_attack": "Dictionary Attack",
                "dns_flood": "DNS Flood",
                "icmp_flood": "ICMP Flood",
                "os_scan": "OS Scan",
                "ping_sweep": "Ping Sweep",
                "port_scan": "Port Scan",
                "slowloris": "Slowloris",
                "vuln_scan": "Vulnerability Scan",
            }
            truth_name = truth_map.get(fname, fname.replace("_", " ").title())

            results[fname] = {
                "true": truth_name,
                "predicted": pred_name,
                "confidence": round(avg_conf, 4),
                "n_flows": len(closed_flows),
                "n_classified": len(preds),
            }
            status = "OK" if pred_name == truth_name else "MISS"
            print(f"      {status}: {truth_name} -> {pred_name} (conf {avg_conf:.3f}, {len(closed_flows)} flows)")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Feature ablation study for the ACI-IoT intrusion-detection model"
    )
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--run-fixtures", action="store_true",
                        help="Run the 9-fixture gate for each configuration")
    parser.add_argument("--fixture-dir", type=str,
                        default=str(ROOT / "docs" / "fixtures"),
                        help="Directory containing fixture pcaps")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"Loading ACI-IoT-2023.csv")
    df = pd.read_csv(DATA / "ACI-IoT" / "ACI-IoT-2023.csv")

    DROP_COLS = ["Flow ID", "Timestamp", "Connection Type"]
    pruned_df = df.drop(columns=DROP_COLS)
    pruned_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    pruned_df.dropna(inplace=True)

    pruned_df = pruned_df.groupby(LABEL_COL, group_keys=False).filter(
        lambda x: len(x) >= MIN_CLASS_SIZE
    )
    pruned_df[LABEL_COL] = pruned_df[LABEL_COL].astype("category")

    pruned_df, numeric_cols, cat_cols, vocab_sizes, cat_mappings = (
        preprocess_dataframe(pruned_df, CAT_COLS, LABEL_COL, IP_COLS)
    )

    # Capture label names before labels become integer codes.
    label_mapping = dict(enumerate(pruned_df[LABEL_COL].cat.categories))

    print(f"Classes ({len(label_mapping)}): {', '.join(label_mapping.values())}")
    print(f"Numeric features: {len(numeric_cols)}")

    print("\nFeature tier classification:")
    tier_counts = {"tier1": 0, "tier2": 0, "tier3": 0, "core": 0}
    for col in numeric_cols:
        t = classify_feature(col)
        tier_counts[t] += 1
    print(f"  Tier 1 (drop): {tier_counts['tier1']} columns")
    print(f"  Tier 2 (drop): {tier_counts['tier2']} columns")
    print(f"  Tier 3 (drop): {tier_counts['tier3']} columns")
    print(f"  Core (keep):   {tier_counts['core']} columns")

    train_df, test_df = train_test_split(
        pruned_df, test_size=0.2, random_state=args.seed
    )

    # Undersample to the smallest class so training is balanced.
    min_class_size = train_df[LABEL_COL].value_counts().min()
    balanced_dfs = []
    for label in train_df[LABEL_COL].unique():
        class_subset = train_df[train_df[LABEL_COL] == label]
        balanced_dfs.append(
            class_subset.sample(n=min_class_size, random_state=args.seed)
        )
    balanced_train_df = pd.concat(balanced_dfs).reset_index(drop=True)
    print(f"\nBalanced training: {len(balanced_train_df):,} rows "
          f"(min class = {min_class_size})")
    balanced_train_df[LABEL_COL] = balanced_train_df[LABEL_COL].cat.codes
    test_df[LABEL_COL] = test_df[LABEL_COL].cat.codes

    print(f"Held-out test: {len(test_df):,} rows")

    embedding_dims = {}
    for col, size in vocab_sizes.items():
        embedding_dims[col] = min(50, (size + 1) // 2)

    print("\n" + "=" * 70)
    print("ABALATION STUDY")
    print("=" * 70)

    all_results = {}

    for config_name, drop_cols in CONFIGS.items():
        print(f"\n{'=' * 70}")
        print(f"Configuration: {config_name}")
        print(f"  Dropping {len(drop_cols)} features: {', '.join(sorted(drop_cols))}")

        feature_subset = set(numeric_cols) - drop_cols

        result = train_with_features(
            numeric_cols=numeric_cols,
            feature_subset=feature_subset,
            label_mapping=label_mapping,
            cat_cols=cat_cols,
            vocab_sizes=vocab_sizes,
            embedding_dims=embedding_dims,
            train_df=balanced_train_df,
            test_df=test_df,
            args=args,
            seed=args.seed,
        )

        fixture_results = None
        if args.run_fixtures:
            print(f"  Running 9-fixture gate...")
            fixture_results = run_fixture_gate(
                result, args.fixture_dir
            )

        all_results[config_name] = {
            "kept_cols": result["kept_cols"],
            "metrics": result["metrics"],
            "fixture_results": fixture_results,
        }

        config_out = OUT / config_name
        config_out.mkdir(parents=True, exist_ok=True)
        joblib.dump(result["scaler"], config_out / "scaler.pkl")
        torch.save(
            result["model"].state_dict(),
            config_out / "model.pth",
        )
        metrics_path = config_out / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(result["metrics"], f, indent=2)

    print("\n" + "=" * 70)
    print("SUMMARY COMPARISON")
    print("=" * 70)

    print(f"\n{'Config':<15} {'N feat':>8} {'Acc%':>8} {'Macro F1':>10} "
          f"{'SYN F1':>10} {'Dict F1':>10} {'Port F1':>10} {'Benign F1':>10}")
    print("-" * 90)

    for config_name in sorted(CONFIGS.keys()):
        r = all_results[config_name]
        m = r["metrics"]
        acc = m["accuracy"] * 100
        macro_f1 = m["macro"]["f1"]

        def get_f1(class_name):
            return m.get("per_class", {}).get(class_name, {}).get("f1", 0.0)

        syn_f1 = get_f1("SYN Flood") * 100
        dict_f1 = get_f1("Dictionary Attack") * 100
        port_f1 = get_f1("Port Scan") * 100
        benign_f1 = get_f1("Benign") * 100

        print(f"{config_name:<15} {len(r['kept_cols']):>8} "
              f"{acc:>7.1f}% {macro_f1:>10.4f} "
              f"{syn_f1:>9.1f}% {dict_f1:>9.1f}% "
              f"{port_f1:>9.1f}% {benign_f1:>9.1f}%")

    if args.run_fixtures:
        print("\n" + "=" * 70)
        print("FIXTURE GATE COMPARISON")
        print("=" * 70)

        fixtures = sorted(
            Path(args.fixture_dir).glob("*.pcap"),
            key=lambda p: p.stem,
        )
        fixture_names = [f.stem for f in fixtures]

        header = f"{'Config':<15}"
        for fn in fixture_names:
            header += f" {fn:>12}"
        print(header)
        print("-" * (15 + 13 * len(fixture_names)))

        for config_name in sorted(CONFIGS.keys()):
            row = f"{config_name:<15}"
            fr = all_results[config_name].get("fixture_results", {})
            for fn in fixture_names:
                if fn in fr:
                    pred = fr[fn]["predicted"]
                    row += f" {pred:>12}"
                else:
                    row += f" {'N/A':>12}"
            print(row)

    results_path = OUT / "ablation_results.json"
    with open(results_path, "w") as f:
        serializable = {}
        for config_name, r in all_results.items():
            serializable[config_name] = {
                "n_kept_features": len(r["kept_cols"]),
                "accuracy": r["metrics"]["accuracy"],
                "macro": r["metrics"]["macro"],
                "weighted": r["metrics"]["weighted"],
                "per_class": r["metrics"]["per_class"],
                "fixture_results": r["fixture_results"],
            }
        json.dump(serializable, f, indent=2)
    print(f"\nFull results saved to {results_path}")


if __name__ == "__main__":
    main()
