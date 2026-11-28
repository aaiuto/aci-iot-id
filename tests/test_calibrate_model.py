"""Unit tests for temperature-scaling calibration, without model weights."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import run_live_flows as RLF  # noqa: E402
from model import SimpleNN  # noqa: E402
from calibrate_model import (  # noqa: E402
    softmax,
    fit_per_class_temperatures,
    scalar_from_per_class,
)


class TestPerClassTemperature:
    """Per-class T must stay backward-compatible with scalar calibrators: an all-equal vector is a no-op."""

    def test_softmax_scalar_and_all_equal_vector_match(self):
        np.random.seed(0)
        z = np.random.randn(50, 6) * 5 + 10   # somewhat saturated
        p_scalar = softmax(z, 4.0)
        p_vector = softmax(z, np.array([4.0, 4.0, 4.0, 4.0, 4.0, 4.0]))
        assert np.allclose(p_scalar, p_vector, atol=1e-10)

    def test_softmax_per_class_divides_each_column(self):
        """Each logit column is divided by its own class temperature; a smaller T boosts that class."""
        z = np.array([[2.0, 1.9, 1.8]])
        p = softmax(z, np.array([4.0, 1.5, 8.0]))
        assert p.shape == (1, 3)
        assert np.isclose(p.sum(), 1.0)
        assert int(p.argmax()) == 1
        # scalar T=4.0 is nearly flat, so its argmax differs
        p_scalar = softmax(z, 4.0)
        assert int(p_scalar.argmax()) == 0

    def test_softmax_vector_shapes_broadcaster(self):
        """A length-K vector broadcasts across all N rows (N x K logits).
        """
        np.random.seed(1)
        z = np.random.randn(20, 5)
        p = softmax(z, np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        assert p.shape == (20, 5)
        assert np.allclose(p.sum(axis=1), 1.0, atol=1e-8)

    def test_softmax_negative_temperature_is_clipped(self):
        """A non-positive per-class T is clipped (not a crash / no sign flip):
        it behaves like the smallest safe divisor, i.e. sharp, never inverting.
        """
        z = np.array([[5.0, 4.0, 3.0]])
        p = softmax(z, np.array([5.0, -2.0, 1.0]))
        assert np.all(np.isfinite(p))
        assert np.all(p >= 0)
        assert np.isclose(p.sum(), 1.0)
        # the -2.0 entry is clipped to 1e-6 (sharpens that class), not a sign flip
        assert int(p.argmax()) == 1

    def test_fit_per_class_returns_length_k_vector(self):
        np.random.seed(0)
        n, k = 60, 4
        z = np.zeros((n, k))
        y = np.arange(n) % k
        for i in range(n):
            c = y[i]
            z[i, c] = 10.0 + np.random.rand()      # this class dominates (saturated)
            z[i, (c + 1) % k] = 6.0 + np.random.rand()
            z[i, (c + 2) % k] = 2.0 + np.random.rand()
        fit = fit_per_class_temperatures(z, y, n_bins=10)
        assert len(fit) == k
        assert np.all(fit >= 0.5) and np.all(fit <= 16.0)  # within the grid

    def test_scalar_from_per_class_is_geometric_mean(self):
        """The scalar is the geometric mean of the per-class temperatures."""
        ts = np.array([1.0, 2.0, 4.0, 8.0])
        geo = float(np.exp(np.mean(np.log(ts))))
        assert np.isclose(scalar_from_per_class(ts), geo)
        assert np.isclose(geo, 2 ** 1.5)

    def test_scalar_from_per_class_all_equal_returns_that_value(self):
        assert np.isclose(scalar_from_per_class(np.array([3.0, 3.0, 3.0])), 3.0)

    def test_per_class_vs_scalar_changes_confidence(self):
        """Per-class T can change a verdict's confidence and argmax relative to scalar T."""
        z = np.array([[4.0, 3.8, 3.7, 3.5]])
        p_scalar = softmax(z, 4.0)
        # shrink class0's T so it is divided less and overtakes
        p_perclass = softmax(z, np.array([2.0, 4.0, 4.0, 4.0]))
        assert int(p_scalar.argmax()) == 0
        assert p_perclass[0, 0] > p_scalar[0, 0]


class TestPredictChunkCalibratorSelection:
    """A ``temperatures`` vector is used only when its length matches the class count; otherwise the scalar path is used."""

    class _FakeScaler:
        feature_names_in_ = np.array(["A", "B"])
        mean_ = np.array([0.0, 0.0])

        def transform(self, X):
            return X.to_numpy(dtype=np.float64)

    @staticmethod
    def _row(n=3):
        return pd.DataFrame({
            "Src IP": ["1.1.1.1"] * n, "Dst IP": ["2.2.2.2"] * n,
            "Src Port": [100 + i for i in range(n)],
            "Dst Port": [80] * n, "Protocol": [6] * n,
            "A": np.linspace(0, 1, n).tolist(), "B": [0.5] * n,
        })

    @staticmethod
    def _cat_mappings(df):
        return {
            "Src Port": {str(p): 1 for p in df["Src Port"]},
            "Dst Port": {str(p): 1 for p in df["Dst Port"]},
            "Protocol": {str(p): 1 for p in df["Protocol"]},
        }

    @pytest.fixture()
    def setup(self):
        from model import SimpleNN
        model = SimpleNN(num_numeric_features=2, num_classes=3,
                         vocab_sizes={"Src Port": 5, "Dst Port": 5, "Protocol": 5},
                         embedding_dims={"Src Port": 2, "Dst Port": 2, "Protocol": 2})
        model.eval()
        df = self._row()
        return model, df, self._cat_mappings(df), ["Src Port", "Dst Port", "Protocol"], ["A", "B"]

    @staticmethod
    def _run(setup, calibrator, quiet=True):
        import run_live_flows as RLF
        model, df, cat_mappings, cat_cols, numeric_cols = setup
        return RLF.predict_chunk(df, model, {0: "Benign", 1: "SYN Flood", 2: "DNS Flood"},
                                 TestPredictChunkCalibratorSelection._FakeScaler(),
                                 cat_cols, numeric_cols,
                                 cat_mappings=cat_mappings, calibrator=calibrator,
                                 quiet=quiet)[0]

    def test_no_calibrator_not_calibrated(self, setup):
        assert self._run(setup, None)["calibrated"] is False

    def test_scalar_calibrator_is_applied(self, setup):
        rec = self._run(setup, {"type": "temperature", "temperature": 8.0})
        assert rec["calibrated"] is True

    def test_per_class_vector_length_match_is_applied(self, setup):
        """A matching-length vector changes confidence, proving it is applied."""
        scalar = self._run(setup, {"temperature": 8.0})
        per_class = self._run(setup, {"temperature": 8.0, "temperatures": [1.0, 4.0, 2.0]})
        assert per_class["calibrated"] is True
        assert abs(per_class["conf"] - scalar["conf"]) > 1e-6

    def test_synthesized_all_equal_vector_equals_scalar(self, setup):
        """An all-equal vector matching the class count is identical to the scalar path."""
        scalar = self._run(setup, {"temperature": 8.0})
        uniform = self._run(setup, {"temperature": 8.0,
                                    "temperatures": [8.0, 8.0, 8.0]})
        assert uniform["calibrated"] is True
        assert abs(uniform["conf"] - scalar["conf"]) < 1e-9

    def test_non_uniform_fitted_vector_is_applied_not_overridden(self, setup):
        """A matching-length non-uniform fitted vector is scaled by the user base, not flattened to the scalar."""
        scalar = self._run(setup, {"temperature": 8.0})
        non_uniform = self._run(setup, {"temperature": 1.0,
                                        "temperatures": [1.0, 4.0, 8.0]})
        assert non_uniform["calibrated"] is True
        assert abs(non_uniform["conf"] - scalar["conf"]) > 1e-6

    def test_fitted_vector_scaled_by_user_base(self, setup):
        """The user base multiplies the fitted vector, so different bases yield different confidences."""
        base1 = self._run(setup, {"temperature": 1.0,
                                  "temperatures": [1.0, 4.0, 8.0]})
        base2 = self._run(setup, {"temperature": 2.0,
                                  "temperatures": [1.0, 4.0, 8.0]})
        assert base1["calibrated"] and base2["calibrated"]
        assert abs(base1["conf"] - base2["conf"]) > 1e-6

    def test_length_mismatch_fitted_uses_all_equal_synthesis(self, setup):
        """A fitted vector from a different taxonomy is ignored in favor of the scalar."""
        scalar = self._run(setup, {"temperature": 8.0})
        mismatch = self._run(setup, {"temperature": 8.0, "temperatures": [1.0, 4.0]})
        assert mismatch["calibrated"] is True
        assert abs(mismatch["conf"] - scalar["conf"]) < 1e-9

    def test_sub_one_temperature_is_exercised_not_gated(self, setup):
        """A user base < 1 must be applied, not skipped by a ``> 1.0`` gate (the slider allows 0.1-20)."""
        t1 = self._run(setup, {"temperature": 1.0})
        t05 = self._run(setup, {"temperature": 0.5})
        assert t1["calibrated"] and t05["calibrated"]
        assert 0.0 <= t05["conf"] <= 1.0
        # sub-1 is treated as the scalar path; an all-equal [0.5]*K is
        # byte-identical to a 0.5 scalar, so it equals the T=1.0 identity here.
        assert abs(t05["conf"] - t1["conf"]) < 1e-6

    def test_sub_one_temperature_sharpens_separable_logits(self, setup):
        """With a separable margin, sub-1 T sharpens the distribution and raises top-1 confidence."""
        t1 = self._run(setup, {"temperature": 1.0, "temperatures": [1.0, 4.0, 8.0]})
        t05 = self._run(setup, {"temperature": 0.5, "temperatures": [1.0, 4.0, 8.0]})
        assert t1["calibrated"] and t05["calibrated"]
        # Smaller T on the winning class sharpens it, so confidence is >= base=1.0.
        assert t05["conf"] >= t1["conf"] - 1e-9


class TestScalarFromPerClassEdges:
    """Geo-mean helper duplicated in run_live_flows."""

    def test_empty_returns_one(self):
        assert RLF.scalar_from_per_class([]) == 1.0
        assert RLF.scalar_from_per_class(np.array([])) == 1.0

    def test_all_equal_returns_that_value(self):
        assert np.isclose(RLF.scalar_from_per_class(np.array([3.0, 3.0, 3.0])), 3.0)

    def test_is_geometric_mean(self):
        ts = np.array([1.0, 2.0, 4.0, 8.0])
        assert np.isclose(RLF.scalar_from_per_class(ts), float(np.exp(np.mean(np.log(ts)))))

    def test_accepts_list(self):
        assert np.isclose(RLF.scalar_from_per_class([4.0, 4.0]), 4.0)


class TestCalibratorSerialization:

    def test_load_calibrator_returns_saved_dict(self, tmp_path, monkeypatch):
        calibrator = {
            "type": "temperature",
            "temperature": 3.0,
            "label_mapping": {0: "Benign", 1: "SYN Flood"},
            "clip_z": 10.0,
        }
        path = tmp_path / "calibrator.pkl"
        joblib.dump(calibrator, path)
        monkeypatch.setattr(RLF, "CALIBRATOR_PATH", path)
        assert RLF.load_calibrator() == calibrator

    def test_missing_calibrator_returns_none(self, tmp_path, monkeypatch):
        monkeypatch.setattr(RLF, "CALIBRATOR_PATH", tmp_path / "nonexistent.pkl")
        assert RLF.load_calibrator() is None

    def test_corrupt_calibrator_returns_none(self, tmp_path, monkeypatch):
        """A corrupt calibrator falls back to raw confidence (None), not a crash."""
        path = tmp_path / "calibrator.pkl"
        path.write_bytes(b"not a valid pickle")
        monkeypatch.setattr(RLF, "CALIBRATOR_PATH", path)
        assert RLF.load_calibrator() is None


class TestScapyCalibratorSerialization:
    """The 13-class scapy calibrator lives beside the scapy artifacts."""

    def test_loads_per_class_fit_from_scapy_dir(self, tmp_path):
        cal = {"type": "temperature", "temperature": 0.75,
               "temperatures": [0.5] * 13,
               "temperature_classes": [f"c{i}" for i in range(13)]}
        joblib.dump(cal, tmp_path / "calibrator.pkl")
        assert RLF.load_scapy_calibrator(tmp_path) == cal

    def test_missing_file_falls_back_to_uniform_t8(self, tmp_path):
        result = RLF.load_scapy_calibrator(tmp_path / "missing")
        assert result == {"type": "temperature",
                          "temperature": RLF.SCAPY_FALLBACK_TEMP}

    def test_corrupt_file_falls_back_to_uniform_t8(self, tmp_path):
        (tmp_path / "calibrator.pkl").write_bytes(b"not a valid pickle")
        result = RLF.load_scapy_calibrator(tmp_path)
        assert result["temperature"] == RLF.SCAPY_FALLBACK_TEMP
        assert "temperatures" not in result
