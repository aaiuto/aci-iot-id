"""Unit tests for the data_prep/windowing_expanded.py schema constants."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_prep.windowing_expanded import (  # noqa: E402
    DEFAULT_WINDOW_S,
    DEFAULT_N_BUCKETS,
    SRC,
    DST,
    PORT,
    TS,
    LABEL,
    _US_TO_S,
    _RATE_CAP,
    _RICH_COLS,
    _DIR_COLS,
    _PROTO_CLASSES,
    _PAYLOAD_RICH_COLS,
    _PROTO_SIG_COLS,
)


class TestWindowingConstants:
    """One contract test for the windowing schema the trainer/tokenizer share."""

    def test_window_schema_contract(self):
        assert DEFAULT_WINDOW_S == 5.0
        assert DEFAULT_N_BUCKETS == 64
        assert (SRC, DST, PORT, TS, LABEL) == ("Src IP", "Dst IP", "Dst Port", "_ts", "Label")
        assert "Flow Duration" in _US_TO_S and "Flow IAT Mean" in _US_TO_S
        assert _RATE_CAP == 3.4e8
        assert _RICH_COLS["Flow Duration"] == ["w_dur_mean", "w_dur_max", "w_dur_std"]
        assert _RICH_COLS["Flow Bytes/s"] == ["w_bytes_s_mean", "w_bytes_s_max", "w_bytes_s_std"]
        assert _DIR_COLS
        assert set(_PROTO_CLASSES) == {("TCP", 6), ("UDP", 17), ("ICMP", 1)}
        assert "payload_len_mean" in _PAYLOAD_RICH_COLS
        assert {"http_frac", "dns_frac"} <= set(_PROTO_SIG_COLS)
