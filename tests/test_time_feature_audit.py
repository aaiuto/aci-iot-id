"""Idle Mean/Std/Max/Min hold epoch-nanosecond timestamps in ACI-IoT CSVs, so
detect_time_features flags them by magnitude or name and drop_features can remove
them before training to avoid keying on capture wall-clock.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ablation.time_feature_audit import (  # noqa: E402
    EPOCH_MEAN_THRESHOLD,
    detect_time_features,
)
from train_model import CAT_COLS, IP_COLS, LABEL_COL, preprocess_dataframe  # noqa: E402


class TestDetectTimeFeatures:
    def _scaler(self, frame):
        return StandardScaler().fit(frame)

    def test_flags_epoch_magnitude_columns(self):
        frame = pd.DataFrame({
            "Idle Mean": [1.7e15, 1.6e15, 1.5e15],
            "Idle Max": [1.7e15, 1.6e15, 1.5e15],
            "Flow Duration": [1.0e5, 2.0e5, 3.0e5],
            "Active Mean": [5.0e6, 1.0e6, 0.0],
        })
        flagged, _ = detect_time_features(self._scaler(frame))
        names = {f["feature"] for f in flagged}
        assert names == {"Idle Mean", "Idle Max"}
        for f in flagged:
            assert any("|mean|" in r for r in f["reasons"])

    def test_flags_name_hinted_columns_even_when_small(self):
        frame = pd.DataFrame({
            "_t0": [1.6987e9, 1.6987e9, 1.6987e9],
            "_tlast": [1.6987e9, 1.6987e9, 1.6987e9],
            "Flow Duration": [1.0e5, 2.0e5, 3.0e5],
        })
        flagged, _ = detect_time_features(self._scaler(frame))
        names = {f["feature"] for f in flagged}
        assert names == {"_t0", "_tlast"}
        # Epoch seconds fall below the magnitude threshold, leaving only the name hint.
        for f in flagged:
            assert abs(f["train_mean"]) < EPOCH_MEAN_THRESHOLD
            assert "name" in f["reasons"]

    def test_clean_profile_flags_nothing(self):
        frame = pd.DataFrame({
            "Flow Duration": [1.0e5, 2.0e5, 3.0e5],
            "Idle Mean": [0.0, 1.0e6, 3.0e6],  # genuine durations
        })
        flagged, numeric_cols = detect_time_features(self._scaler(frame))
        assert flagged == []
        assert numeric_cols == ["Flow Duration", "Idle Mean"]


class TestDropFeaturesProfile:
    def _frame(self):
        return pd.DataFrame({
            "Src IP": ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4"],
            "Dst IP": ["10.0.0.9"] * 4,
            "Src Port": [1000, 2000, 3000, 4000],
            "Dst Port": [80, 443, 22, 53],
            "Protocol": [6, 6, 17, 6],
            LABEL_COL: ["Benign", "Benign", "Port Scan", "Port Scan"],
            "Flow Duration": [1.0, 2.0, 3.0, 4.0],
            "Idle Mean": [1.7e15, 1.6e15, 1.5e15, 1.4e15],
            "Idle Max": [1.7e15, 1.6e15, 1.5e15, 1.4e15],
        })

    def test_default_profile_keeps_idle_columns(self):
        _, numeric_cols, *_ = preprocess_dataframe(
            self._frame(), CAT_COLS, LABEL_COL, IP_COLS
        )
        assert "Idle Mean" in numeric_cols
        assert "Idle Max" in numeric_cols

    def test_drop_features_removes_exactly_the_requested_columns(self):
        _, numeric_cols, *_ = preprocess_dataframe(
            self._frame(), CAT_COLS, LABEL_COL, IP_COLS,
            drop_features=["Idle Mean", "Idle Max"],
        )
        assert "Idle Mean" not in numeric_cols
        assert "Idle Max" not in numeric_cols
        assert "Flow Duration" in numeric_cols
        assert "Src Port Range" in numeric_cols

    def test_drop_features_is_noop_when_empty(self):
        _, default_cols, *_ = preprocess_dataframe(
            self._frame(), CAT_COLS, LABEL_COL, IP_COLS
        )
        _, empty_cols, *_ = preprocess_dataframe(
            self._frame(), CAT_COLS, LABEL_COL, IP_COLS, drop_features=()
        )
        assert default_cols == empty_cols
