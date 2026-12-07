"""Evaluate the ACI-IoT model on the test split and optionally populate Neo4j.

Graph storage is skipped when Neo4j is unreachable or ``NEO4J_PASSWORD`` is
unset; the full evaluation still runs.
"""

import argparse
import os
import threading
import time
from pathlib import Path

import joblib
import pandas as pd
import torch
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable
from torch.utils.data import DataLoader

from eval_metrics import evaluate
from model import CSVDataset, SimpleNN, validate_feature_profile
from repro import resolve_eval_split, run_metadata, seeded_sample_indices

# Anchor paths to this file's directory so the script works from any CWD.
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Datasets"
ARTIFACTS = ROOT / "artifacts"

# Dedicated Neo4j database for the flow graph.
ACI_IOT_DB = "aci-iot"


class Neo4jHandler:
    """Long-lived Neo4j driver for aci-iot; the caller must :meth:`close`.

    Graph schema: (src:IPAddress)-[:FLOW {src_port, dst_port, predicted_label}]->(dst).
    """

    def __init__(self, uri, auth):
        self.driver = GraphDatabase.driver(uri, auth=auth)

    def close(self):
        self.driver.close()

    def log_prediction_batch(self, records, flush_size=500):
        """Batch-save flow records with UNWIND to avoid one session per record.

        Each record is (src_ip, dst_ip, src_port, dst_port, predicted_label).
        """
        query = """
        UNWIND $rows AS row
        MERGE (src:IPAddress {ip: row.src_ip})
        MERGE (dst:IPAddress {ip: row.dst_ip})
        CREATE (src)-[f:FLOW {
            src_port: row.src_port,
            dst_port: row.dst_port,
            predicted_label: row.predicted_label
        }]->(dst)
        """
        batch = []
        for src_ip, dst_ip, src_port, dst_port, predicted in records:
            batch.append({
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "src_port": src_port,
                "dst_port": dst_port,
                "predicted_label": predicted,
            })
            if len(batch) >= flush_size:
                self._run_batch(query, batch)
                batch = []
        if batch:
            self._run_batch(query, batch)

    def _run_batch(self, query, rows):
        with self.driver.session(database=ACI_IOT_DB) as session:
            session.run(query, rows=rows)


def reset_aci_iot_database(uri, auth):
    """Drop and recreate aci-iot from ``system`` (admin commands only work there)."""
    with GraphDatabase.driver(uri, auth=auth) as driver:
        with driver.session(database="system") as session:
            print("Dropping database aci-iot...")
            # IF EXISTS prevents an error if the database doesn't exist yet.
            session.run("DROP DATABASE `aci-iot` IF EXISTS")

            print("Creating database aci-iot...")
            session.run("CREATE DATABASE `aci-iot`")
            print("Waiting for database to come online...")
            time.sleep(5)  # Wait for the database to initialize.
            print("Database aci-iot successfully reset")


def wait_for_database(uri, auth, db_name, timeout=30):
    """Poll until ``db_name`` is online; TimeoutError lets the caller skip graph storage."""
    with GraphDatabase.driver(uri, auth=auth) as driver:
        with driver.session(database="system") as session:
            start_time = time.time()
            while time.time() - start_time < timeout:
                result = session.run(f"SHOW DATABASE `{db_name}`")
                record = result.single()

                if record and record["currentStatus"] == "online":
                    print(f"Database '{db_name}' is online and ready")
                    return True

                print(f"Waiting for '{db_name}' to come online...")
                time.sleep(2)

            raise TimeoutError(f"Database '{db_name}' did not come online within {timeout} seconds.")


def initialize_neo4j(uri, auth):
    """Reset the aci-iot database and return a handler; None if Neo4j is down."""
    try:
        with GraphDatabase.driver(uri, auth=auth) as driver:
            driver.verify_connectivity()

        reset_aci_iot_database(uri, auth)
        wait_for_database(uri, auth, ACI_IOT_DB)
    except (ServiceUnavailable, TimeoutError) as error:
        print(f"Neo4j is unavailable or the database is not ready ({error}); continuing without database storage.")
        return None

    return Neo4jHandler(uri, auth)


def get_top_malicious_sources(uri, auth, limit=10):
    """Print the IPs that initiated the most malicious (non-benign) flows."""
    query = """
    MATCH (ip:IPAddress)-[r:FLOW]->()
    WHERE toLower(r.predicted_label) <> 'benign'
    RETURN ip.ip AS ip_address, count(r) AS initiated_attacks
    ORDER BY initiated_attacks DESC
    LIMIT $limit
    """

    with GraphDatabase.driver(uri, auth=auth) as driver:
        with driver.session(database=ACI_IOT_DB) as session:
            result = session.run(query, limit=limit)

            print(f"{'IP Address':<20} | {'Initiated Attacks'}")
            print("-" * 40)
            for record in result:
                print(f"{record['ip_address']:<20} | {record['initiated_attacks']}")


def get_top_targeted_ips(uri, auth, limit=10):
    """Print the IPs that received the most malicious (non-benign) flows."""
    query = """
    MATCH (ip:IPAddress)<-[r:FLOW]-()
    WHERE toLower(r.predicted_label) <> 'benign'
    RETURN ip.ip AS ip_address, count(r) AS received_attacks
    ORDER BY received_attacks DESC
    LIMIT $limit
    """

    with GraphDatabase.driver(uri, auth=auth) as driver:
        with driver.session(database=ACI_IOT_DB) as session:
            result = session.run(query, limit=limit)

            print(f"{'IP Address':<20} | {'Received Attacks'}")
            print("-" * 40)
            for record in result:
                print(f"{record['ip_address']:<20} | {record['received_attacks']}")


def run_sample_predictions(label_mapping, model, test_dataset, neo4j_handler,
                           num_samples=500, seed=42):
    """Predict on seeded random rows; collect flow records when Neo4j is enabled."""
    total_samples = len(test_dataset)
    n = min(num_samples, total_samples)
    random_indices = seeded_sample_indices(total_samples, n, seed)
    storage_status = "and populating the knowledge graph" if neo4j_handler is not None else "without saving to Neo4j"
    print(f"Testing {n} predictions {storage_status}...\n")

    records = []
    for i in random_indices:
        numeric_features, cat_features, _, ips = test_dataset[i]

        # The dataset yields single-sample tensors; add a batch dimension.
        input_tensor = numeric_features.unsqueeze(0)
        cat_tensors = {col: tensor.unsqueeze(0) for col, tensor in cat_features.items()}

        with torch.no_grad():
            output = model(input_tensor, cat_tensors)
            predicted_index = torch.argmax(output, dim=1).item()

            predicted_label = label_mapping[predicted_index]

            if neo4j_handler is not None:
                records.append((
                    ips["Src IP"],
                    ips["Dst IP"],
                    int(cat_features["Src Port"].item()),
                    int(cat_features["Dst Port"].item()),
                    predicted_label,
                ))

    if neo4j_handler is not None:
        neo4j_handler.log_prediction_batch(records)
        print(f"Saved {len(records)} flow records to Neo4j (batched UNWIND)")


def run_accuracy_test(label_mapping, model, test_loader, metadata=None):
    """Evaluates the full test set; writes metrics and confusion matrix to Datasets/outputs/."""
    print("Evaluating model performance...")

    all_targets = []
    all_predictions = []

    # Model and tensors are both on CPU; no device transfer needed.
    with torch.no_grad():
        for numeric_inputs, cat_inputs, targets, _ in test_loader:
            outputs = model(numeric_inputs, cat_inputs)
            _, predictions = torch.max(outputs, dim=1)

            all_targets.append(targets)
            all_predictions.append(predictions)

    y_true = torch.cat(all_targets).numpy()
    y_pred = torch.cat(all_predictions).numpy()

    evaluate(y_true, y_pred, list(label_mapping.values()),
             out_dir=str(DATA / "outputs"), metadata=metadata)


def main():
    parser = argparse.ArgumentParser(description="Run model evaluation and populate Neo4j")
    parser.add_argument("--samples", type=int, default=1000, help="Number of samples to process and save to Neo4j")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed for the sampled Neo4j predictions (full eval is exhaustive)")
    parser.add_argument("--test-data", default=None,
                        help="Evaluation CSV (default: Datasets/test_data.csv; a newer retrain "
                             "split triggers a warning so old models are not scored on new data)")
    args = parser.parse_args()

    # Neo4j credentials come from the project .env.
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

    test_path, split_warning = resolve_eval_split(
        DATA, args.test_data,
        checkpoint=ARTIFACTS / "flow_model" / "intrusion_detection_model.pth")
    if split_warning:
        print(split_warning)
    test_df = pd.read_csv(test_path)
    eval_metadata = run_metadata(
        model=ARTIFACTS / "flow_model" / "intrusion_detection_model.pth",
        data=test_path, seed=args.seed, split=test_path,
        n_samples=len(test_df),
        split_warning=split_warning,
    )
    label_mapping = joblib.load(ARTIFACTS / "flow_model" / "label_mapping.pkl")
    loaded_scaler = joblib.load(ARTIFACTS / "flow_model" / "scaler.pkl")
    vocab_sizes = joblib.load(ARTIFACTS / "flow_model" / "vocab_sizes.pkl")

    # Reconstruct training's feature layout so inputs match the saved weights.
    cat_cols = ["Src Port", "Dst Port", "Protocol"]
    ip_cols = ["Src IP", "Dst IP"]
    # Validate the CSV against the fitted scaler; comparing the scaler to itself
    # could never catch a mismatch.
    numeric_cols = validate_feature_profile(
        loaded_scaler, test_df.columns,
        cat_cols=cat_cols, ip_cols=ip_cols, label_col="Label",
        context=f"scaler.pkl vs {test_path.name}",
    )

    embedding_dims = {}
    for col, size in vocab_sizes.items():
        # Match training's embedding rule: half the vocab size, capped at 50.
        embedding_dims[col] = min(50, (size + 1) // 2)

    total_emb_dim = sum(embedding_dims.values())
    print()
    print(f"Numeric Features: {len(numeric_cols)}")
    print(f"Categorical Embedding Dimensions: {total_emb_dim}")
    print(f"Total Input Features to Neural Network: {len(numeric_cols) + total_emb_dim}")

    model = SimpleNN(
        num_numeric_features=len(numeric_cols),
        num_classes=len(label_mapping),
        vocab_sizes=vocab_sizes,
        embedding_dims=embedding_dims,
    )
    # map_location="cpu" is essential: the MPS-trained checkpoint otherwise
    # fails to load on non-Mac machines.
    model.load_state_dict(
        torch.load(ARTIFACTS / "flow_model" / "intrusion_detection_model.pth", map_location="cpu")
    )
    model.eval()

    test_dataset = CSVDataset(test_df, numeric_cols, cat_cols, "Label", scaler=loaded_scaler)
    test_loader = DataLoader(test_dataset, batch_size=4096, shuffle=False)

    print()
    print("Model loaded and ready for predictions")

    uri = os.environ.get("NEO4J_URI", "neo4j://127.0.0.1:7687")
    auth = (os.environ.get("NEO4J_USER", "neo4j"), os.environ.get("NEO4J_PASSWORD"))
    if auth[1] is None:
        print("NEO4J_PASSWORD not set; continuing without graph storage.")
        neo4j_handler = None
    else:
        neo4j_handler = initialize_neo4j(uri, auth)

    try:
        # Both threads only read the eval-mode model under no_grad; this
        # overlaps slow graph I/O with CPU-bound evaluation.
        thread1 = threading.Thread(
            target=run_sample_predictions,
            args=(label_mapping, model, test_dataset, neo4j_handler, args.samples, args.seed),
        )
        thread2 = threading.Thread(
            target=run_accuracy_test,
            args=(label_mapping, model, test_loader, eval_metadata),
        )

        thread2.start()
        thread1.start()
        thread2.join()
        thread1.join()

        if neo4j_handler is not None:
            get_top_malicious_sources(uri, auth)
            get_top_targeted_ips(uri, auth)
    finally:
        if neo4j_handler is not None:
            neo4j_handler.close()


if __name__ == "__main__":
    main()
