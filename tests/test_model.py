"""Unit tests for model.py bucketing, port ranges, SimpleNN, and CSVDataset."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model import (  # noqa: E402
    SimpleNN,
    CSVDataset,
    _bucket_port,
    derive_src_port_range,
    SRC_PORT_RANGE_COL,
    DST_PORT_RANGE_COL,
)


class TestBucketPort:

    def test_well_known(self):
        """Ports 0–1023 → bucket 2 (well-known)."""
        assert _bucket_port(0) == 2
        assert _bucket_port(80) == 2
        assert _bucket_port(443) == 2
        assert _bucket_port(135) == 2
        assert _bucket_port(445) == 2
        assert _bucket_port(1023) == 2

    def test_registered(self):
        """Ports 1024–49151 → bucket 1 (registered)."""
        assert _bucket_port(1024) == 1
        assert _bucket_port(49151) == 1

    def test_ephemeral(self):
        """Ports 49152–65535 → bucket 0 (dynamic/ephemeral)."""
        assert _bucket_port(49152) == 0
        assert _bucket_port(65535) == 0

    def test_non_numeric(self):
        """Non-numeric / NaN → bucket 3 (unassigned)."""
        assert _bucket_port("NaN") == 3
        assert _bucket_port(None) == 3
        assert _bucket_port(float("nan")) == 3
        assert _bucket_port("") == 3

    def test_out_of_range(self):
        """Negative or >65535 → bucket 3."""
        assert _bucket_port(-1) == 3
        assert _bucket_port(70000) == 3


class TestDeriveSrcPortRange:

    def test_adds_both_range_columns(self, synthetic_csv):
        result = derive_src_port_range(synthetic_csv)
        assert SRC_PORT_RANGE_COL in result.columns
        assert DST_PORT_RANGE_COL in result.columns

    def test_uses_bucket_function(self):
        """Raw ports map to literal IANA bucket codes on both port columns."""
        df = pd.DataFrame({
            "Src Port": [80, 8080, 70000],
            "Dst Port": [443, 49152, "NaN"],
        })
        result = derive_src_port_range(df)
        assert list(result[SRC_PORT_RANGE_COL]) == [2, 1, 3]
        assert list(result[DST_PORT_RANGE_COL]) == [2, 0, 3]

    def test_idempotent_on_existing_column(self, synthetic_csv):
        df = derive_src_port_range(synthetic_csv)
        first_call = list(df[SRC_PORT_RANGE_COL])
        result = derive_src_port_range(df)
        assert list(result[SRC_PORT_RANGE_COL]) == first_call

    def test_missing_dst_port_col(self):
        df = pd.DataFrame({"Src Port": [80, 443, 8080]})
        result = derive_src_port_range(df)
        assert SRC_PORT_RANGE_COL in result.columns
        assert DST_PORT_RANGE_COL not in result.columns

    def test_non_numeric_becomes_bucket_3(self):
        """Non-numeric ports map to bucket 3, not NaN."""
        df = pd.DataFrame({"Src Port": [80, "NaN", None, 443]})
        result = derive_src_port_range(df)
        assert result[SRC_PORT_RANGE_COL].isna().sum() == 0
        assert result[SRC_PORT_RANGE_COL].iloc[1] == 3
        assert result[SRC_PORT_RANGE_COL].iloc[2] == 3


class TestSimpleNN:

    def test_forward_shape(self):
        """Forward pass returns (batch, num_classes) logits."""
        model = SimpleNN(
            num_numeric_features=10,
            num_classes=5,
            vocab_sizes={"Src Port": 50, "Protocol": 5},
            embedding_dims={"Src Port": 25, "Protocol": 3},
        )
        batch_size = 4
        numeric_x = torch.randn(batch_size, 10)
        cat_idx = {
            "Src Port": torch.randint(0, 50, (batch_size,)),
            "Protocol": torch.randint(0, 5, (batch_size,)),
        }
        logits = model(numeric_x, cat_idx)
        assert logits.shape == (batch_size, 5)

        # The deployed 39-class taxonomy changes only the output width.
        model = SimpleNN(
            num_numeric_features=10,
            num_classes=39,
            vocab_sizes={"Src Port": 50, "Protocol": 5},
            embedding_dims={"Src Port": 25, "Protocol": 3},
        )
        assert model(numeric_x, cat_idx).shape == (batch_size, 39)

    def test_out_of_range_indices_use_unseen_slot(self):
        """Out-of-range codes use the reserved unseen slot (index 0).

        Training offsets real codes by +1; clamping to n-1 would mislabel OOV.
        """
        model = SimpleNN(
            num_numeric_features=5,
            num_classes=3,
            vocab_sizes={"Col": 10},
            embedding_dims={"Col": 5},
        )
        x = torch.randn(2, 5)
        oob = model(x, {"Col": torch.tensor([99, -1])})
        unseen = model(x, {"Col": torch.zeros(2, dtype=torch.long)})
        assert oob.shape == (2, 3)
        assert torch.allclose(oob, unseen)

    def test_hidden_layers(self):
        model = SimpleNN(
            num_numeric_features=5,
            num_classes=2,
            vocab_sizes={"A": 20, "B": 30},
            embedding_dims={"A": 10, "B": 15},
            hidden_layers=[64, 32, 16],
        )
        x = torch.randn(3, 5)
        idx = {"A": torch.zeros(3, dtype=torch.long), "B": torch.zeros(3, dtype=torch.long)}
        assert model(x, idx).shape == (3, 2)

    def test_single_embedding_dim(self):
        model = SimpleNN(
            num_numeric_features=3,
            num_classes=2,
            vocab_sizes={"Col": 2},
            embedding_dims={"Col": 1},
        )
        x = torch.randn(2, 3)
        idx = {"Col": torch.tensor([0, 1])}
        assert model(x, idx).shape == (2, 2)


class TestCSVDataset:

    def test_len(self, synthetic_csv):
        scaler = None
        ds = CSVDataset(
            synthetic_csv,
            numeric_cols=["Flow Duration", "Flow Packets"],
            cat_cols=["Protocol"],
            label_col="Label",
            scaler=scaler,
        )
        assert len(ds) == len(synthetic_csv)

    def test_getitem_shape(self, synthetic_csv):
        scaler = None
        ds = CSVDataset(
            synthetic_csv,
            numeric_cols=["Flow Duration", "Flow Packets", "Flow Bytes"],
            cat_cols=["Protocol"],
            label_col="Label",
            ip_cols=["Src IP", "Dst IP"],
            scaler=scaler,
        )
        numeric, cat, label, ips = ds[0]
        assert numeric.shape[0] == 3
        assert "Protocol" in cat
        assert label.ndim == 0
        assert "Src IP" in ips
        assert "Dst IP" in ips

    def test_provides_feature_names_order(self, synthetic_csv):
        """Numeric features are served in the fitted column order."""
        scaler = None
        numeric_cols = ["Flow Bytes", "Flow Duration", "Flow Packets"]
        ds = CSVDataset(
            synthetic_csv,
            numeric_cols=numeric_cols,
            cat_cols=["Protocol"],
            label_col="Label",
            scaler=scaler,
        )
        numeric, _, _, _ = ds[0]
        # numeric_cols reverses the fixture's physical column order.
        expected = np.array([
            (synthetic_csv[col].iloc[0] - synthetic_csv[col].mean())
            / synthetic_csv[col].std(ddof=0)
            for col in numeric_cols
        ], dtype=np.float32)
        np.testing.assert_allclose(numeric.numpy(), expected, rtol=1e-5, atol=1e-5)

    def test_test_mode_applies_scaler(self, synthetic_csv):
        """When a scaler is provided, it is applied (not refit)."""
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        scaler.fit(synthetic_csv[["Flow Duration", "Flow Packets"]])
        ds = CSVDataset(
            synthetic_csv,
            numeric_cols=["Flow Duration", "Flow Packets"],
            cat_cols=["Protocol"],
            label_col="Label",
            scaler=scaler,
        )
        numeric, _, _, _ = ds[0]
        all_numerics = [ds[i][0].numpy() for i in range(len(ds))]
        means = np.mean(all_numerics, axis=0)
        assert np.allclose(means, 0.0, atol=0.1)
