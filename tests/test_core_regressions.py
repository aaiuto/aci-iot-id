"""Regression tests pinning core-pipeline correctness fixes."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval_metrics import evaluate  # noqa: E402
from model import (SRC_PORT_RANGE_COL, SimpleNN,  # noqa: E402
                     derive_src_port_range, validate_feature_profile)
from run_live_flows import predict_chunk  # noqa: E402
from train_model import build_early_stopping_datasets  # noqa: E402


class TestFeatureProfileValidation:
    def test_valid_profile_returns_fitted_names_in_order(self):
        scaler = StandardScaler().fit(pd.DataFrame({"f1": [1., 2., 3.], "f2": [4., 5., 6.]}))
        names = validate_feature_profile(
            scaler, ["f1", "f2", "Src IP", "Label"],
            cat_cols=["Src Port"], ip_cols=["Src IP"], label_col="Label",
        )
        assert names == ["f1", "f2"]

    def test_fitted_feature_missing_from_input_raises(self):
        scaler = StandardScaler().fit(pd.DataFrame({"f1": [1., 2.], "f2": [3., 4.]}))
        with pytest.raises(ValueError, match="absent from the input data"):
            validate_feature_profile(
                scaler, ["f1"], cat_cols=[], ip_cols=[], label_col="Label",
            )

    def test_reserved_column_in_scaler_profile_raises(self):
        scaler = StandardScaler().fit(pd.DataFrame({"f1": [1., 2.], "Src Port": [3., 4.]}))
        with pytest.raises(ValueError, match="non-numeric/reserved"):
            validate_feature_profile(
                scaler, ["f1", "Src Port"],
                cat_cols=["Src Port"], ip_cols=[], label_col="Label",
            )


class TestModelInputs:
    def test_oov_code_matches_unseen_embedding(self):
        model = SimpleNN(num_numeric_features=2, num_classes=2,
                         vocab_sizes={"Src Port": 4}, embedding_dims={"Src Port": 2})
        x = torch.randn(1, 2)
        assert torch.allclose(
            model(x, {"Src Port": torch.tensor([99])}),
            model(x, {"Src Port": torch.tensor([0])}),
        )


class TestEarlyStopping:
    def test_validation_shares_the_fitted_scaler(self):
        df = pd.DataFrame({
            "f1": np.arange(20, dtype=float),
            "Src Port": [1, 2] * 10,
            "Label": [0, 1] * 10,
        })
        train_ds, val_ds, train_part, val_part = build_early_stopping_datasets(
            df, ["f1"], ["Src Port"], "Label", [], seed=42,
        )

        assert len(train_part) == 18 and len(val_part) == 2
        assert val_ds.scaler is train_ds.scaler
        assert np.allclose(
            val_ds.numeric_cols_df.to_numpy(),
            train_ds.scaler.transform(val_part[["f1"]]),
        )


class TestCodedInputs:
    def test_src_port_range_is_not_rederived_from_embedding_codes(self):
        """With --coded-inputs a missing bucket stays 0.0; deriving it from embedding codes would be meaningless."""
        scaler = StandardScaler().fit(pd.DataFrame({
            "f1": [0., 1., 2.], SRC_PORT_RANGE_COL: [0., 1., 2.],
        }))

        class CaptureModel(torch.nn.Module):
            def forward(self, numeric_x, cat_idx):
                self.last_numeric = numeric_x.detach().clone()
                return torch.zeros(numeric_x.shape[0], 1)

        model = CaptureModel()
        # Src Port = 500 is already an embedding code here; no raw port column.
        df = pd.DataFrame({"Src Port": [500], "f1": [0.0]})

        out = predict_chunk(
            df, model, {0: "Benign"}, scaler,
            cat_cols=["Src Port"], numeric_cols=list(scaler.feature_names_in_),
            coded_inputs=True, quiet=True,
        )
        assert len(out) == 1
        expected_zero = scaler.transform(pd.DataFrame({
            "f1": [0.0], SRC_PORT_RANGE_COL: [0.0],
        }))[0, 1]
        assert model.last_numeric[0, 1] == pytest.approx(expected_zero, abs=1e-6)

        # The derived bucket from the *code* would have been a different value.
        bogus_bucket = derive_src_port_range(pd.DataFrame({"Src Port": [500]}))[
            SRC_PORT_RANGE_COL].iloc[0]
        bogus = scaler.transform(pd.DataFrame({
            "f1": [0.0], SRC_PORT_RANGE_COL: [float(bogus_bucket)],
        }))[0, 1]
        assert model.last_numeric[0, 1] != pytest.approx(bogus, abs=1e-6)


class TestMetricsRobustness:
    def test_out_of_range_label_raises(self, tmp_path):
        with pytest.raises(ValueError, match="outside 0.."):
            evaluate([0, 3], [0, 1], ["A", "B"], out_dir=str(tmp_path))

    def test_attack_rate_units_are_explicit(self, tmp_path):
        metrics = evaluate(
            [0, 0, 1, 1], [0, 0, 1, 1], ["Benign", "Attack"],
            out_dir=str(tmp_path),
        )
        assert metrics["attack_rate"] == pytest.approx(0.5)
        assert metrics["attack_rate_percent"] == pytest.approx(50.0)
