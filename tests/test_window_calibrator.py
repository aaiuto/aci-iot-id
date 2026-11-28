"""Mirror confidence drives the L2 override gate, so temperature calibration
applies only in predict_proba (after logits, before the gate) and checkpoints
must find their sibling .pkl so all entry points agree.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from calibrate_model import softmax  # noqa: E402
from data_prep.window_mirror import WindowRNNMirror  # noqa: E402


def _model(n_class=3):
    return WindowRNNMirror([f"c{i}" for i in range(n_class)],
                           hidden=8, n_buckets=2, seed=0)


def _tokens(n=4):
    return pd.DataFrame({"tok": [np.zeros((2, 23), dtype=np.float32)
                                 for _ in range(n)]})


def test_predict_logits_is_raw_and_reproducible():
    m = _model()
    z = m.predict_logits(_tokens())
    assert z.shape == (4, 3)
    assert np.allclose(z, m.predict_logits(_tokens()))
    p = m.predict_proba(_tokens())
    assert np.allclose(p, softmax(z, 1.0), atol=1e-7)


def test_scalar_calibrator_applies_temperature():
    m = _model()
    z = m.predict_logits(_tokens())
    m.set_calibrator({"type": "temperature", "temperature": 2.0})
    assert np.allclose(m.predict_proba(_tokens()), softmax(z, 2.0), atol=1e-7)
    assert np.allclose(m.predict_logits(_tokens()), z)


def test_per_class_calibrator_uses_vector_not_scalar():
    m = _model()
    z = m.predict_logits(_tokens())
    m.set_calibrator({"type": "temperature", "temperature": 0.5,
                      "temperatures": [0.5, 1.0, 2.0]})
    assert np.allclose(m.predict_proba(_tokens()),
                       softmax(z, [0.5, 1.0, 2.0]), atol=1e-7)
    assert not np.allclose(m.predict_proba(_tokens()), softmax(z, 0.5))


def test_wrong_length_vector_falls_back_to_scalar():
    m = _model()
    z = m.predict_logits(_tokens())
    m.set_calibrator({"type": "temperature", "temperature": 2.0,
                      "temperatures": [0.5, 0.75]})
    assert np.allclose(m.predict_proba(_tokens()), softmax(z, 2.0), atol=1e-7)


def test_load_finds_sibling_calibrator(tmp_path):
    m = _model()
    path = tmp_path / "window.pth"
    m.save(path)
    joblib.dump({"temperature": 2.0, "temperatures": [0.5, 1.0, 2.0],
                 "temperature_classes": m.class_names},
                path.with_name("window_calibrator.pkl"))
    loaded = WindowRNNMirror.load(path)
    assert loaded._calibrator is not None
    assert loaded._calibrator["temperatures"] == [0.5, 1.0, 2.0]


def test_load_without_calibrator_stays_raw(tmp_path):
    m = _model()
    path = tmp_path / "window.pth"
    m.save(path)
    loaded = WindowRNNMirror.load(path)
    assert loaded._calibrator is None
    assert np.allclose(loaded.predict_proba(_tokens()), softmax(
        loaded.predict_logits(_tokens()), 1.0), atol=1e-7)


def test_explicit_missing_calibrator_path_forces_raw(tmp_path):
    m = _model()
    path = tmp_path / "window.pth"
    m.save(path)
    joblib.dump({"temperature": 2.0}, path.with_name("window_calibrator.pkl"))
    loaded = WindowRNNMirror.load(path, calibrator_path=tmp_path / "absent.pkl")
    assert loaded._calibrator is None
