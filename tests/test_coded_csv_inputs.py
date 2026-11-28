"""Regression coverage for the CSV categorical-encoding path.

``Datasets/test_data.csv`` stores categoricals as deployment embedding codes,
not raw ports/protocol numbers. Re-mapping them through ``category_mapping.pkl``
double-encodes every flow and collapses accuracy from ~97% to ~25% (the GUI's
"only 6.7% attacks" report). The CLI and GUI now probe the file once and pass
the result through to ``predict_chunk``.
"""

from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

import gui.server as GUI
import run_live_flows as RLF

CATS = ["Src Port", "Dst Port", "Protocol"]
RAW_TO_CODE = {
    "Src Port": {80: 5, 443: 6},
    "Dst Port": {80: 7, 443: 8},
    "Protocol": {6: 2, 17: 3},
}


class _CatCapture(torch.nn.Module):
    """Record the embedding indices that actually reach the model."""

    def forward(self, numeric_x, cat_idx):
        self.last_cat = {col: idx.clone() for col, idx in cat_idx.items()}
        return torch.zeros(numeric_x.shape[0], 2)


def _scaler():
    return StandardScaler().fit(pd.DataFrame({
        "f1": [0.0, 1.0, 2.0],
        RLF.SRC_PORT_RANGE_COL: [0.0, 1.0, 2.0],
    }))


def _coded_frame():
    return pd.DataFrame({"Src Port": [5, 6], "Dst Port": [7, 8],
                         "Protocol": [2, 3], "f1": [0.0, 1.0]})


def _raw_frame():
    return pd.DataFrame({"Src Port": [80, 443], "Dst Port": [80, 443],
                         "Protocol": [6, 17], "f1": [0.0, 1.0]})


class TestDetectCodedInputs:
    def test_codes_are_detected(self):
        assert RLF.detect_coded_inputs(_coded_frame(), CATS, RAW_TO_CODE) is True

    def test_raw_values_are_detected(self):
        assert RLF.detect_coded_inputs(_raw_frame(), CATS, RAW_TO_CODE) is False

    def test_probe_uses_a_sample_not_the_whole_frame(self):
        # 2999 coded rows + 1 raw row at the end must still read as coded.
        coded = pd.DataFrame({"Src Port": [5] * 2999 + [80],
                              "Dst Port": [7] * 2999 + [80],
                              "Protocol": [2] * 2999 + [6]})
        assert len(coded) > 2000
        assert RLF.detect_coded_inputs(coded, CATS, RAW_TO_CODE) is True

    def test_no_mapping_means_inputs_must_be_codes(self):
        assert RLF.detect_coded_inputs(_coded_frame(), CATS, None) is True

    def test_missing_columns_fall_back_to_raw(self):
        df = pd.DataFrame({"f1": [1.0]})
        assert RLF.detect_coded_inputs(df, CATS, RAW_TO_CODE) is False


class TestCodedValuesPassThrough:
    def test_detected_codes_reach_embeddings_unchanged(self):
        df = _coded_frame()
        assert RLF.detect_coded_inputs(df, CATS, RAW_TO_CODE) is True
        model = _CatCapture()
        scaler = _scaler()
        out = RLF.predict_chunk(
            df, model, {0: "Benign", 1: "Attack"}, scaler,
            CATS, list(scaler.feature_names_in_),
            coded_inputs=True, quiet=True,
        )
        assert len(out) == 2
        assert model.last_cat["Src Port"].tolist() == [5, 6]
        assert model.last_cat["Dst Port"].tolist() == [7, 8]
        assert model.last_cat["Protocol"].tolist() == [2, 3]

    def test_the_old_gui_path_oovs_every_code(self):
        """The bug: mapping already-coded values folds them all to code 0."""
        model = _CatCapture()
        scaler = _scaler()
        RLF.predict_chunk(
            _coded_frame(), model, {0: "Benign", 1: "Attack"}, scaler,
            CATS, list(scaler.feature_names_in_),
            cat_mappings=RAW_TO_CODE, coded_inputs=False, quiet=True,
        )
        assert model.last_cat["Src Port"].tolist() == [0, 0]
        assert model.last_cat["Dst Port"].tolist() == [0, 0]
        assert model.last_cat["Protocol"].tolist() == [0, 0]

    def test_cli_run_csv_autodetects_without_coded_inputs_flag(self, tmp_path):
        path = tmp_path / "coded.csv"
        _coded_frame().to_csv(path, index=False)
        model = _CatCapture()
        scaler = _scaler()
        args = SimpleNamespace(batch=10, num_flows=2, coded_inputs=False,
                               calibrator=None, sessions=False)
        RLF.run_csv(str(path), args, model, {0: "Benign", 1: "Attack"},
                    scaler, RAW_TO_CODE, CATS, list(scaler.feature_names_in_),
                    enricher=None)
        assert model.last_cat["Src Port"].tolist() == [5, 6]
        assert model.last_cat["Protocol"].tolist() == [2, 3]


class _FakeStop:
    def is_set(self):
        return False


class _CsvApp:
    """Bind only the shipped CSV methods onto a stub with no model/event loop."""

    def __init__(self, params, source="csv"):
        self.params = dict(params)
        self.state = {"source": source}
        self.cat_cols = CATS
        self._stop = _FakeStop()
        self._paused = False
        self.seen_coded = []
        for name in ("_run_csv",):
            setattr(self, name, getattr(GUI.App, name).__get__(self, _CsvApp))

    def _set(self, key, val):
        self.state[key] = val

    def _run_inference(self, df, coded_inputs=None):
        self.seen_coded.append(coded_inputs)
        return [{"class": "Benign", "conf": 0.5, "src_ip": None}]

    def _publish(self, rec):
        pass

    def _push_snapshot(self):
        pass

    def _snapshot(self, _chunk_start=None):
        return {"num_classified": len(self.seen_coded)}

    def broadcast(self, msg):
        return msg

    def push_async(self, coro):
        close = getattr(coro, "close", None)
        if close is not None:
            close()


class TestGuiCsvDetection:
    def test_run_csv_passes_detected_code_flag_to_inference(self, tmp_path, capsys):
        path = tmp_path / "coded.csv"
        _coded_frame().to_csv(path, index=False)
        app = _CsvApp({
            "source": "csv", "file": str(path), "num_flows": 2,
            "coded_inputs": False, "cat_mappings": RAW_TO_CODE,
        })
        app._run_csv(app.params)
        assert app.seen_coded == [True, True]
        assert "already codes (pass-through)" in capsys.readouterr().out

    def test_explicit_coded_inputs_flag_still_wins(self, tmp_path):
        path = tmp_path / "raw.csv"
        _raw_frame().to_csv(path, index=False)
        app = _CsvApp({
            "source": "csv", "file": str(path), "num_flows": 2,
            "coded_inputs": True, "cat_mappings": RAW_TO_CODE,
        })
        app._run_csv(app.params)
        assert app.seen_coded == [True, True]


if __name__ == "__main__":
    pytest.main([__file__])
