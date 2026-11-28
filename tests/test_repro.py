"""Regression tests for reproducibility helpers."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval_metrics import evaluate  # noqa: E402
from repro import (host_split_with_fallback, resolve_eval_split,  # noqa: E402
                   run_metadata, seeded_sample_indices,
                   stratified_train_test_split)


class TestStratifiedSplit:
    @staticmethod
    def _frame():
        return pd.DataFrame({
            "f": np.arange(60),
            "Label": ["A"] * 30 + ["B"] * 20 + ["C"] * 10,
        })

    def test_deterministic_and_preserves_class_ratios(self):
        df = self._frame()
        a_tr, a_te, info = stratified_train_test_split(df, "Label", 0.2, seed=7)
        b_tr, b_te, _ = stratified_train_test_split(df, "Label", 0.2, seed=7)

        assert info["stratified"] is True
        assert a_tr.index.equals(b_tr.index) and a_te.index.equals(b_te.index)
        assert info["test_class_counts"] == {"A": 6, "B": 4, "C": 2}
        assert not set(a_tr.index) & set(a_te.index)

    def test_tiny_class_falls_back_with_report(self):
        df = pd.DataFrame({"f": range(20), "Label": ["A"] * 19 + ["B"]})
        tr, te, info = stratified_train_test_split(df, "Label", 0.2, seed=1)

        assert info["stratified"] is False
        assert info["min_class_count"] == 1
        assert len(tr) + len(te) == 20
        assert not set(tr.index) & set(te.index)


class TestSeededSampling:
    def test_repeatable_and_capped(self):
        assert seeded_sample_indices(100, 10, 42) == seeded_sample_indices(100, 10, 42)
        assert seeded_sample_indices(100, 10, 42) != seeded_sample_indices(100, 10, 43)
        sample = seeded_sample_indices(5, 99, 0)
        assert sorted(sample) == [0, 1, 2, 3, 4]


class TestEvalSplitResolution:
    def test_explicit_path_wins(self, tmp_path):
        path = tmp_path / "custom.csv"
        assert resolve_eval_split(tmp_path, path) == (path, None)

    def test_stale_canonical_split_is_flagged(self, tmp_path):
        (tmp_path / "test_data.csv").write_text("x\n1\n")
        ckpt = tmp_path / "intrusion_detection_model.pth"
        ckpt.write_text("weights")
        fresh = tmp_path / "outputs" / "train_test_split.csv"
        fresh.parent.mkdir()
        fresh.write_text("x\n1\n")
        os.utime(ckpt, (1_000_000, 1_000_000))
        os.utime(fresh, (2_000_000, 2_000_000))

        path, warning = resolve_eval_split(tmp_path)
        assert path == tmp_path / "test_data.csv"
        assert "stale canonical" in warning
        assert "--test-data" in warning

    def test_no_warning_when_checkpoint_is_newer(self, tmp_path):
        (tmp_path / "test_data.csv").write_text("x\n1\n")
        ckpt = tmp_path / "intrusion_detection_model.pth"
        ckpt.write_text("weights")
        fresh = tmp_path / "outputs" / "train_test_split.csv"
        fresh.parent.mkdir()
        fresh.write_text("x\n1\n")
        os.utime(fresh, (1_000_000, 1_000_000))
        os.utime(ckpt, (2_000_000, 2_000_000))

        assert resolve_eval_split(tmp_path)[1] is None


class TestHostSplitFallback:
    def test_rare_class_gets_a_holdout_and_singleton_is_reported(self):
        # VLAN scan has one victim host; a pure Dst-IP split would put all of it
        # on one side and report recall on zero test windows.
        df = pd.DataFrame({
            "Src IP": [f"s{i}" for i in range(30)],
            "Dst IP": ["v1"] * 10 + ["v2"] * 10 + ["v3"] * 9 + ["v4"],
            "Label": (["Benign"] * 20 + ["Scan"] * 9 + ["OneOff"]),
        })
        tr, te, info = host_split_with_fallback(
            df, "Dst IP", 0.8, seed=3, label_col="Label"
        )

        assert set(info["single_row_classes"]) == {"OneOff"}
        assert (te["Label"] == "Scan").any(), "rare class must be measurable on test"
        assert "OneOff" not in te["Label"].values
        assert len(tr) + len(te) == len(df)


class TestProvenance:
    def test_metadata_has_versions_and_extra_fields(self):
        meta = run_metadata(model="m.pth", data="flows.csv", seed=11, split="s.csv",
                            config={"epochs": 2})
        for key in ("git_commit", "python", "numpy", "pandas", "scikit_learn",
                    "torch", "utc", "seed", "model", "data", "split", "config"):
            assert key in meta
        assert meta["seed"] == 11 and meta["config"] == {"epochs": 2}

    def test_evaluate_embeds_metadata_in_json(self, tmp_path):
        metrics = evaluate(
            [0, 1, 1, 1], [0, 1, 1, 0], ["Benign", "Attack"],
            out_dir=str(tmp_path), metadata={"git_commit": "abc123", "seed": 9},
        )
        assert metrics["run"]["git_commit"] == "abc123"
        stored = json.loads((tmp_path / "metrics.json").read_text())
        assert stored["run"]["seed"] == 9



