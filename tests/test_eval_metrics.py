"""Unit tests for pure classification-metric computation."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval_metrics import evaluate  # noqa: E402


class TestEvaluate:

    def test_perfect_classification(self, tmp_path):
        y_true = [0, 0, 1, 1, 2, 2]
        y_pred = [0, 0, 1, 1, 2, 2]
        label_names = ["Benign", "Attack A", "Attack B"]
        metrics = evaluate(y_true, y_pred, label_names, out_dir=str(tmp_path))

        assert metrics["accuracy"] == 1.0
        assert metrics["per_class"]["Benign"]["f1"] == 1.0
        assert metrics["per_class"]["Attack A"]["f1"] == 1.0
        assert metrics["per_class"]["Attack B"]["f1"] == 1.0

    def test_random_classification(self, tmp_path):
        np.random.seed(42)
        n = 300
        y_true = np.random.randint(0, 3, n)
        y_pred = np.random.randint(0, 3, n)
        label_names = ["Benign", "Attack A", "Attack B"]
        metrics = evaluate(y_true, y_pred, label_names, out_dir=str(tmp_path))

        # Pinned seeded value, cross-checked against sklearn's own calculation.
        assert metrics["accuracy"] == pytest.approx(0.34)
        assert metrics["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred))

    def test_binary_breakdown(self, tmp_path):
        y_true = [0, 0, 0, 1, 1, 2]  # label 0 is Benign; 1-2 are attacks
        y_pred = [0, 1, 0, 1, 1, 2]
        label_names = ["Benign", "Attack A", "Attack B"]
        metrics = evaluate(y_true, y_pred, label_names, out_dir=str(tmp_path))

        assert "binary" in metrics
        assert "attack" in metrics["binary"]
        assert "benign" in metrics["binary"]
        # Attack recall: 3/3 = 1.0 (all attacks predicted as attack)
        assert metrics["binary"]["attack"]["recall"] == 1.0

    def test_attack_rate(self, tmp_path):
        # Label "Benign" must be at index 0 for the binary breakdown to work
        y_true = [0, 0, 0, 1, 1, 2, 3, 4]  # 3 benign (idx 0), 5 attack (idx 1-4)
        y_pred = y_true.copy()
        label_names = ["Benign", "A", "B", "C", "D"]
        metrics = evaluate(y_true, y_pred, label_names, out_dir=str(tmp_path))
        assert abs(metrics["attack_rate"] - 0.625) < 0.01

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValueError, match="same length"):
            evaluate([0, 1], [0], ["A", "B"], out_dir="/tmp")

    def test_confusion_matrix_saved(self, tmp_path):
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 1, 1]
        label_names = ["Benign", "Attack"]
        evaluate(y_true, y_pred, label_names, out_dir=str(tmp_path))

        assert (tmp_path / "confusion_matrix.png").exists()
        assert (tmp_path / "metrics.json").exists()

    def test_metrics_json_structure(self, tmp_path):
        y_true = [0, 1, 2]
        y_pred = [0, 1, 2]
        label_names = ["A", "B", "C"]
        evaluate(y_true, y_pred, label_names, out_dir=str(tmp_path))

        json_path = tmp_path / "metrics.json"
        with open(json_path) as f:
            data = json.load(f)

        assert "n_samples" in data
        assert "accuracy" in data
        assert "per_class" in data
        assert "macro" in data
        assert "weighted" in data
        assert "binary" in data
        assert "attack_rate" in data
        assert "label_names" in data
        assert "confusion_matrix" in data
        assert data["n_samples"] == 3
        assert data["label_names"] == label_names
        assert data["per_class"]["A"]["f1"] == pytest.approx(1.0)
        assert data["macro"]["f1"] == pytest.approx(1.0)
        assert data["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

    def test_macro_and_weighted_averages(self, tmp_path):
        y_true = [0, 0, 1, 1, 1, 2]
        y_pred = [0, 1, 1, 1, 2, 2]
        label_names = ["A", "B", "C"]
        metrics = evaluate(y_true, y_pred, label_names, out_dir=str(tmp_path))

        assert metrics["macro"]["precision"] == pytest.approx(0.722222)
        assert metrics["macro"]["recall"] == pytest.approx(0.722222)
        assert metrics["macro"]["f1"] == pytest.approx(0.666667)
        assert metrics["weighted"]["precision"] == pytest.approx(0.75)
        assert metrics["weighted"]["recall"] == pytest.approx(0.666667)
        assert metrics["weighted"]["f1"] == pytest.approx(0.666667)

    def test_zero_division_handled(self, tmp_path):
        """Classes with no predictions get 0 metrics, not a crash."""
        y_true = [0, 1, 2]
        y_pred = [0, 0, 0]
        label_names = ["A", "B", "C"]
        metrics = evaluate(y_true, y_pred, label_names, out_dir=str(tmp_path))

        assert metrics["per_class"]["B"]["precision"] == 0.0
        assert metrics["per_class"]["C"]["recall"] == 0.0

    def test_label_names_in_output(self, tmp_path):
        y_true = [0]
        y_pred = [0]
        label_names = ["CustomName"]
        metrics = evaluate(y_true, y_pred, label_names, out_dir=str(tmp_path))
        assert metrics["label_names"] == ["CustomName"]
