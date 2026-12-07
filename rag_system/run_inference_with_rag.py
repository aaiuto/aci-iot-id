import argparse
import os
import numpy as np
import pandas as pd
import torch
import joblib
import sys
from pathlib import Path

# Paths are anchored to the project root so the demo works from any CWD;
# all data and generated artifacts live in Datasets/.
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Datasets"
ARTIFACTS = ROOT / "artifacts"

# Add the project root to sys.path so we can find model and other files
sys.path.append(str(ROOT))

from model import CSVDataset, SimpleNN, derive_src_port_range, SRC_PORT_RANGE_COL
from embedding_generator import EmbeddingGenerator
from rag_integration import RAGIntegrator

def main():
    parser = argparse.ArgumentParser(description="Run real-time inference with RAG enrichment")
    parser.add_argument("--test-file", type=str, default=str(DATA / "test_data.csv"), help="The CSV file to use for inference")
    parser.add_argument("--num-samples", type=int, default=10, help="Number of samples to run inference on")
    coding = parser.add_mutually_exclusive_group()
    coding.add_argument("--coded-inputs", action="store_true",
                        help="Categorical columns already hold training-time codes (e.g. Datasets/test_data.csv); skip the raw->code mapping")
    coding.add_argument("--raw-inputs", action="store_true",
                        help="Categorical columns hold raw values; map them through artifacts/flow_model/category_mapping.pkl")
    parser.add_argument("--kg", action="store_true",
                        help="Also add knowledge-graph sections (tactics / shared classes / KEV) "
                             "via the kg/ package. Requires the KG to be built "
                             "(python -m kg).")
    args = parser.parse_args()

    print("--- Initializing RAG-Enhanced Inference ---")

    if not os.path.exists(args.test_file):
        print(f"Error: File '{args.test_file}' not found.")
        return

    test_df = pd.read_csv(args.test_file)
    label_mapping = joblib.load(ARTIFACTS / "flow_model" / "label_mapping.pkl")
    loaded_scaler = joblib.load(ARTIFACTS / "flow_model" / "scaler.pkl")
    vocab_sizes = joblib.load(ARTIFACTS / "flow_model" / "vocab_sizes.pkl")

    cat_cols = ["Src Port", "Dst Port", "Protocol"]
    # Use exactly the scaler's feature columns; deriving them from the CSV would
    # include IP/metadata columns and trip the scaler's feature-name check.
    numeric_cols = [c for c in loaded_scaler.feature_names_in_ if c in test_df.columns]
    missing = [c for c in loaded_scaler.feature_names_in_ if c not in test_df.columns]
    if missing:
        print(f"Error: '{args.test_file}' is missing {len(missing)} model features (e.g. {missing[:5]}); aborting.")
        return
    embedding_dims = {col: min(50, (size + 1) // 2) for col, size in vocab_sizes.items()}
    
    model = SimpleNN(
        num_numeric_features=len(numeric_cols),
        num_classes=len(label_mapping),
        vocab_sizes=vocab_sizes,
        embedding_dims=embedding_dims,
    )
    model.load_state_dict(torch.load(ARTIFACTS / "flow_model" / "intrusion_detection_model.pth"))
    model.eval()

    # Detect coded vs raw categorical values by probing the raw->code map keys;
    # --coded-inputs/--raw-inputs force the choice when detection is ambiguous.
    cat_map_path = ARTIFACTS / "flow_model" / "category_mapping.pkl"
    cat_maps = joblib.load(cat_map_path) if cat_map_path.exists() else None
    if args.coded_inputs:
        is_coded = True
    elif args.raw_inputs:
        is_coded = False
    elif cat_maps is None:
        is_coded = True
        print("Note: no category_mapping.pkl found; assuming inputs are already coded.")
    else:
        probe = test_df[cat_cols].head(2000)
        hits = sum(1 for col in cat_cols for v in probe[col] if v in cat_maps[col])
        total = len(probe) * len(cat_cols)
        is_coded = hits / total < 0.5
        print(f"Category inputs detected as "
              f"{'training-time codes (pass-through)' if is_coded else 'raw values (mapped via category_mapping.pkl)'} "
              f"[{hits}/{total} probe values are keys of the raw->code maps]")

    if not is_coded:
        if cat_maps is None:
            print(f"Error: {cat_map_path} is required to map raw category values; aborting.")
            return
        keep = pd.Series(True, index=test_df.index)
        for col in cat_cols:
            mapped = test_df[col].map(cat_maps[col])
            oov = int(mapped.isna().sum())
            if oov:
                print(f"  {col}: {oov} values outside the training vocabulary folded to "
                      f"the unseen token (code 0); kept, not dropped")
        for col in cat_cols:
            # Unseen values map to code 0 (reserved by every embedding table).
            test_df[col] = test_df[col].map(cat_maps[col]).fillna(0).astype("int64")
            keep &= pd.to_numeric(test_df[col], errors="coerce").notna()
    else:
        for col in cat_cols:
            vals = pd.to_numeric(test_df[col], errors="coerce")
            bad = int(vals.isna().sum() + int((vals >= vocab_sizes[col]).sum()))
            if bad:
                print(f"  {col}: {bad} values missing or >= vocab size {vocab_sizes[col]} "
                      f"(expected training-time codes; if this file holds raw values, re-run with --raw-inputs)")
    # Raw string labels need the training-time name->code mapping.
    if not pd.api.types.is_numeric_dtype(test_df["Label"]):
        name_to_code = {v: k for k, v in label_mapping.items()}
        mapped = test_df["Label"].map(name_to_code)
        oov = int(mapped.isna().sum())
        if oov:
            print(f"  Label: dropping {oov} rows with labels outside the training vocabulary")
        test_df["Label"] = mapped
    else:
        bad = int((pd.to_numeric(test_df["Label"], errors="coerce") >= len(label_mapping)).sum())
        if bad:
            print(f"  Label: {bad} values outside the trained class codes "
                  f"(expected 0..{len(label_mapping) - 1}; a raw label file needs name->code mapping)")

    # Mirror training cleanup: inf -> NaN, then drop rows with missing features.
    # Derive the source-port bucket from raw Src Port before re-encoding; coded
    # files already carry it.
    test_df = test_df.replace([np.inf, -np.inf], np.nan)
    if not is_coded:
        test_df = derive_src_port_range(test_df)
    drop_mask = test_df[numeric_cols].isna().any(axis=1)
    for col in cat_cols:
        drop_mask |= test_df[col].isna()
    n_drop = int(drop_mask.sum())
    if n_drop:
        print(f"Dropping {n_drop} rows with missing feature values")
    test_df = test_df[~drop_mask].copy()

    if test_df.empty:
        print("Error: no usable rows remain after filtering; aborting.")
        return

    print("Initializing RAG Engine...")
    gen = EmbeddingGenerator(db_path=str(DATA / "rag_data" / "vector_store"))
    integrator = RAGIntegrator(gen)

    # Optional knowledge-graph enrichment (--kg).
    graph = None
    if args.kg:
        try:
            from kg.store import GraphIntegrator as KGIntegrator, get_engine
            engine = get_engine()
            graph = KGIntegrator(engine)
            db = getattr(engine, "database", None)
            if db:
                print("Knowledge graph loaded (KG) -> Neo4j database %r." % db)
                print("  (a dedicated KG database; your aci-iot flow graph is a")
                print("   separate database and is left untouched.)")
            else:
                print("Knowledge graph loaded (KG).")
        except Exception as e:
            print(f"Warning: --kg requested but the KG is unavailable ({e}); "
                  "run `python -m kg.builder` first. Continuing without KG.")
            graph = None

    test_dataset = CSVDataset(test_df, numeric_cols, cat_cols, "Label", scaler=loaded_scaler)

    print(f"Starting inference on {min(args.num_samples, len(test_dataset))} samples\n")

    for i in range(min(args.num_samples, len(test_dataset))):
        numeric_features, cat_features, _, ips = test_dataset[i]

        input_tensor = numeric_features.unsqueeze(0)
        cat_tensors = {col: tensor.unsqueeze(0) for col, tensor in cat_features.items()}

        with torch.no_grad():
            output = model(input_tensor, cat_tensors)
            probs = torch.softmax(output, dim=1)
            conf, pred_idx = torch.max(probs, dim=1)
            
            pred_class = label_mapping[pred_idx.item()]
            conf_val = conf.item()

        enriched_result = integrator.enrich_prediction(pred_class, conf_val)


        if enriched_result['rag_triggered']:
            status = f"RAG: {enriched_result['mapping_status']}"
        else:
            status = f"no RAG ({enriched_result['skip_reason']})"
        print(f"[{i + 1}] {pred_class:<20} conf {conf_val:.2f}   {status}")

        if enriched_result['rag_triggered'] and enriched_result['enriched_context']:
            for line in enriched_result['enriched_context'].splitlines():
                print(f"    {line}" if line else "")

        # Additive knowledge-graph section (only with --kg).
        if graph is not None and pred_class.lower() not in ("benign",):
            kg = integrator.enrich_with_graph(pred_class, graph)
            if kg["kg_enabled"] and kg["enriched_context"]:
                print("   KG")
                for line in kg["enriched_context"].splitlines():
                    print(f"    {line}" if line else "")
        print()

if __name__ == "__main__":
    main()
