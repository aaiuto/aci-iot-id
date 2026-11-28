"""Shared pytest fixtures that avoid model files, datasets, and external services."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Add project root so imports work from tests/
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture()
def synthetic_csv():
    """Minimal DataFrame in the 85-column ACI-IoT format, with only the columns the pure-function paths need."""
    np.random.seed(42)
    n = 50
    data = {
        "Flow ID": range(n),
        "Timestamp": np.sort(np.random.RandomState(42).random(n) * 1e9),
        "Connection Type": "TCP" if n > 25 else "UDP",
        "Src IP": [f"192.168.1.{i % 20}" for i in range(n)],
        "Dst IP": [f"10.0.0.{i % 15}" for i in range(n)],
        "Src Port": np.random.randint(1024, 65535, n).tolist(),
        "Dst Port": (np.random.choice([80, 443, 22, 53, 8080, 3389], n)).tolist(),
        "Protocol": np.random.choice([6, 17, 1], n).tolist(),  # TCP/UDP/ICMP
        "Label": np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], n).tolist(),
        "Flow Duration": np.abs(np.random.randn(n) * 1e5).tolist(),
        "Flow Packets": np.random.randint(1, 500, n).tolist(),
        "Flow Bytes": np.random.randint(100, 1e6, n).tolist(),
        "Fwd Packet Length Mean": np.random.uniform(40, 1500, n).tolist(),
        "Bwd Packet Length Mean": np.random.uniform(40, 1500, n).tolist(),
        "Total Fwd Packet": np.random.randint(10, 5000, n).tolist(),
        "Total Bwd packets": np.random.randint(10, 5000, n).tolist(),
    }
    return pd.DataFrame(data)


@pytest.fixture()
def label_mapping():
    """Standard 10-class label mapping (code -> name)."""
    return {
        0: "Benign",
        1: "DNS Flood",
        2: "Dictionary Attack",
        3: "ICMP Flood",
        4: "OS Scan",
        5: "Ping Sweep",
        6: "Port Scan",
        7: "SYN Flood",
        8: "Slowloris",
        9: "Vulnerability Scan",
    }


@pytest.fixture()
def label_names(label_mapping):
    """Class names in code order."""
    return [label_mapping[i] for i in sorted(label_mapping.keys())]


@pytest.fixture()
def category_mapping():
    """A minimal value->code map for categorical columns."""
    return {
        "Src Port": {str(p): i for i, p in enumerate(sorted(set(range(1024, 65535, 1000))))},
        "Dst Port": {str(p): i for i, p in enumerate(sorted([80, 443, 22, 53, 8080, 3389]))},
        "Protocol": {str(6): 0, str(17): 1, str(1): 2},
    }


@pytest.fixture()
def vocab_sizes():
    """Vocabulary sizes for SimpleNN (code 0 = unseen/padding)."""
    return {
        "Src Port": 50,
        "Dst Port": 20,
        "Protocol": 5,
    }


@pytest.fixture()
def embedding_dims(vocab_sizes):
    """Embedding dims following the min(50, (V+1)//2) rule."""
    return {col: min(50, (size + 1) // 2) for col, size in vocab_sizes.items()}
