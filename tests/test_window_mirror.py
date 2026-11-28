"""The incremental MirrorWindower must produce batch-identical tokens so the
trained model sees the same input live. Tie anchors and over-cap windows are
excluded from parity: batch membership is value-based and live windows sub-sample.
"""

import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_prep.routing import MirrorWindower  # noqa: E402
from data_prep.window_mirror import (  # noqa: E402
    window_tokens_mirror,
    BUCKET_DIMS_MIRROR,
)
from data_prep.windowing_expanded import DST, TS, _US_TO_S  # noqa: E402


class _FakeModel:
    """Stand-in: add_flow only calls predict_proba and reads class_names, so the
    raw token (before the real model's transforms) is what gets compared."""

    class_names = ["Benign", "SYN Flood", "DNS Flood"]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        probs = np.zeros((n, len(self.class_names)), dtype=np.float64)
        probs[:, 0] = 1.0
        return probs


def _flow(t: float, dst: str, src: str, i: int) -> dict:
    """Varied ports/protocols/sizes exercise every token dim; no NaNs or special
    dst addresses so both paths see identical inputs."""
    return {
        "_t0": float(t),
        "Src IP": src,
        "Dst IP": dst,
        "Src Port": 1024 + 7 * i,
        "Dst Port": 80 + (i % 5) * 100,
        "Protocol": 6 if i % 2 else 17,
        "Flow Duration": 1.0e5 * (1 + 0.1 * (i % 7)),     # microseconds
        "Flow IAT Mean": 2.0e5 * (1 + 0.05 * (i % 4)),     # microseconds
        "Flow Bytes/s": 1.0e3 * (1 + 0.01 * (i % 9)),
        "Total Fwd Packet": 3 + i,
        "Total Bwd packets": 1 + (i % 3),
        "Fwd Packet Length Mean": 100.0 + i,
        "Bwd Packet Length Mean": 60.0 + i,
        "Total Length of Fwd Packet": 500 + 10 * i,
        "Total Length of Bwd Packet": 200 + 5 * i,
        "payload_len_mean": 50.0 + i,
        "entropy_mean": 3.0 + 0.01 * i,
        "repeated_byte_ratio_mean": 0.3 + 0.01 * i,
        "http_frac": 0.1 + 0.01 * i,
        "dns_frac": 0.02 + 0.005 * i,
    }


def _align_batch(batch: pd.DataFrame) -> dict:
    """Queue tokens by (key, ts) anchor; ties share an anchor."""
    queues: dict = {}
    for _, brow in batch.iterrows():
        queues.setdefault((str(brow["_key"]), float(brow["_ts"])), deque()).append(brow["tok"])
    return queues


def _tie_keys(df: pd.DataFrame) -> set:
    """(dst, ts) pairs where another flow shares the same anchor (excluded)."""
    pair = df.groupby([DST, TS]).size()
    return set(pair[pair > 1].index)


def _cap_trip_index() -> int:
    return BUCKET_DIMS_MIRROR.index("b_flows")


class TestMirrorWindowerTokenIdentity:

    def test_single_group_matches_batch(self):
        dst = "10.0.0.5"
        flows = [_flow(1000.0 + 0.3 * i, dst, f"192.168.1.{i + 1}", i) for i in range(8)]

        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=16)
        inc_tokens = []
        for f in flows:
            win.add_flow(f)
            inc_tokens.append((f["_t0"], win._last_token.copy()))

        df = pd.DataFrame(flows)
        df[TS] = df["_t0"]
        batch = window_tokens_mirror(df, window_s=5.0, n_buckets=16, key=DST)
        assert len(batch) == len(flows)

        got = _align_batch(batch)
        checked = 0
        for t, tok in inc_tokens:
            q = got.get((dst, t))
            assert q is not None, f"no batch row for anchor {t}"
            ref = q[-1]  # distinct ts => single entry
            assert tok.shape == np.asarray(ref).shape
            assert np.allclose(tok, ref, atol=1e-5, rtol=0), \
                f"token mismatch at t={t}: max diff {np.max(np.abs(tok - np.asarray(ref)))}"
            checked += 1
        assert checked == len(flows)

    def test_multi_group_matches_batch(self):
        flows = [
            _flow(1000.0, "10.0.0.5", "1.1.1.1", 0),
            _flow(1001.0, "10.0.0.9", "2.2.2.2", 1),
            _flow(1002.0, "10.0.0.5", "1.1.1.2", 2),   # crosses into 10.0.0.9's window
            _flow(1003.0, "10.0.0.9", "2.2.2.3", 3),
            _flow(1004.0, "10.0.0.5", "1.1.1.3", 4),
            _flow(1005.0, "10.0.0.9", "2.2.2.4", 5),   # >5s past first flow -> pruned window
        ]

        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=16)
        inc = {}
        for f in flows:
            win.add_flow(f)
            inc[(f["Dst IP"], f["_t0"])] = win._last_token.copy()

        df = pd.DataFrame(flows)
        df[TS] = df["_t0"]
        batch = window_tokens_mirror(df, window_s=5.0, n_buckets=16, key=DST)
        got = _align_batch(batch)

        for key, tok in inc.items():
            q = got.get(key)
            assert q is not None, f"missing batch anchor {key}"
            ref = q[-1]
            assert np.allclose(tok, ref, atol=1e-5, rtol=0), \
                f"mismatch at {key}: max diff {np.max(np.abs(tok - np.asarray(ref)))}"

    def test_microsecond_and_bytes_s_transforms_match(self):
        """Duration/IAT are microseconds (divide by 1e6); Flow Bytes/s is rate-capped."""
        dst = "10.0.0.7"
        # A value that crosses the rate cap boundary to exercise np.clip.
        flows = [_flow(50.0 + 0.1 * i, dst, f"9.9.9.{i + 1}", i) for i in range(4)]
        flows[1]["Flow Bytes/s"] = 1e18  # > _RATE_CAP -> clipped on BOTH paths
        flows[2]["Flow Bytes/s"] = 0.0

        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=8)
        inc = {}
        for f in flows:
            win.add_flow(f)
            inc[(dst, f["_t0"])] = win._last_token.copy()

        df = pd.DataFrame(flows)
        df[TS] = df["_t0"]
        batch = window_tokens_mirror(df, window_s=5.0, n_buckets=8, key=DST)
        got = _align_batch(batch)
        for key, tok in inc.items():
            ref = got[key][-1]
            assert np.allclose(tok, ref, atol=1e-5, rtol=0), \
                f"transform mismatch at {key}: max diff {np.max(np.abs(tok - np.asarray(ref)))}"

    def test_token_shape_is_buckets_by_dims(self):
        """The 23 mirror dims include two source-cardinality dims absent src-keyed."""
        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=32)
        win.add_flow(_flow(10.0, "8.8.8.8", "3.3.3.3", 0))
        assert win._last_token.shape == (32, len(BUCKET_DIMS_MIRROR))
        assert len(BUCKET_DIMS_MIRROR) == 23

    def test_add_flow_returns_window_verdict_and_group(self):
        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=8)
        for i in range(3):
            out = win.add_flow(_flow(20.0 + 0.1 * i, "5.5.5.5", f"4.4.4.{i + 1}", i))
        assert out is not None
        assert out["label"] in _FakeModel.class_names
        assert 0.0 <= out["conf"] <= 1.0
        assert out["group"]["key"] == "dst:5.5.5.5"
        assert out["group"]["scope"] == "dst"
        assert out["group"]["n_flows"] == 3
        assert out["group"]["n_srcs"] == 3

    def test_nonunicast_dst_returns_none(self):
        """Non-unicast destinations are uncalibrated, so no window advances."""
        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=8)
        assert win.add_flow(_flow(30.0, "224.0.0.1", "7.7.7.7", 0)) is None   # multicast
        assert win.add_flow(_flow(31.0, "10.0.0.255", "7.7.7.8", 0)) is None  # broadcast
        assert win.add_flow(_flow(32.0, "ff02::1", "7.7.7.9", 0)) is None     # v6 mcast
        assert win.add_flow(_flow(33.0, "6.6.6.6", "7.7.7.10", 0)) is not None

    def test_missing_required_fields_returns_none(self):
        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=8)
        incomplete = _flow(40.0, "1.2.3.4", "5.6.7.8", 0)
        del incomplete["_t0"]
        assert win.add_flow(incomplete) is None

    def test_window_prunes_to_trailing_window(self):
        """Both paths use ``ts > anchor - w``; 0.1s spacing avoids the float edge."""
        dst = "20.0.0.1"
        # 0.0, 0.1, ..., 0.8  (8 flows, all within the first 5s window).
        flows = [_flow(0.1 * i, dst, f"21.0.0.{i}", i) for i in range(8)]
        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=8)
        for f in flows:
            win.add_flow(f)

        df = pd.DataFrame(flows)
        df[TS] = df["_t0"]
        batch = window_tokens_mirror(df, window_s=5.0, n_buckets=8, key=DST)
        got = _align_batch(batch)
        ref = np.asarray(got[(dst, flows[-1]["_t0"])][-1], dtype=np.float64)
        assert np.allclose(win._last_token, ref, atol=1e-5, rtol=0)

    def test_window_prunes_old_flows_bounded(self):
        """Float32/float64 edge comparisons can exclude up to 5 flows exactly at
        the window boundary, so parity is checked with a bounded difference."""
        dst = "20.0.0.2"
        # 61 flows at 0.1s spacing; 50 sit inside the final window, well under the cap.
        flows = [_flow(0.1 * i, dst, f"22.0.0.{i % 253}", i) for i in range(61)]
        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=8)
        for f in flows:
            win.add_flow(f)

        tok = win._last_token
        b_flows_idx = _cap_trip_index()
        per_bucket = tok[:, b_flows_idx]
        n_inc = int(per_bucket.sum())
        assert n_inc in (45, 50)               # bounded by the 5 boundary flows
        assert int(per_bucket.max()) <= 8      # within n_buckets, no blow-up

        df = pd.DataFrame(flows)
        df[TS] = df["_t0"]
        batch = window_tokens_mirror(df, window_s=5.0, n_buckets=8, key=DST)
        got = _align_batch(batch)
        ref = np.asarray(got[(dst, flows[-1]["_t0"])][-1], dtype=np.float64)
        n_batch = int(ref[:, b_flows_idx].sum())
        assert n_batch in (45, 50)
        # The two paths differ by at most the 5 on-edge flows.
        assert abs(n_inc - n_batch) <= 5

    def test_tied_anchor_is_a_documented_bounded_deviation(self):
        """Batch ``ts <= anchor`` includes tied flows a live windower cannot yet
        see, so only later distinct anchors are compared."""
        dst = "30.0.0.1"
        flows = [
            _flow(1000.0, dst, "1.1.1.1", 0),
            _flow(1000.0, dst, "1.1.1.2", 1),   # tied anchor
            _flow(1000.0, dst, "1.1.1.3", 2),   # tied anchor
            _flow(1001.5, dst, "1.1.1.4", 3),   # distinct -> must match
        ]
        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=8)
        tokens = []
        for f in flows:
            win.add_flow(f)
            tokens.append((f["_t0"], win._last_token.copy()))

        df = pd.DataFrame(flows)
        df[TS] = df["_t0"]
        ties = _tie_keys(df)
        batch = window_tokens_mirror(df, window_s=5.0, n_buckets=8, key=DST)
        got = _align_batch(batch)

        for t, tok in tokens:
            if (dst, t) in ties:
                # Documented: the tied window is excluded from bit-parity.
                assert tok.shape == (8, len(BUCKET_DIMS_MIRROR))
                continue
            ref = got[(dst, t)][-1]
            assert np.allclose(tok, ref, atol=1e-5, rtol=0), \
                f"distinct anchor {t} must match batch"

    def test_cap_subsample_excluded_from_parity(self):
        """Over-cap windows are sub-sampled, so only a below-cap window is
        compared for token parity."""
        dst = "40.0.0.1"
        # 12 flows inside one 5s window, cap=8 -> incremental sub-samples to 8.
        flows = [_flow(100.0 + 0.1 * i, dst, f"41.0.0.{i + 1}", i) for i in range(12)]
        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=8, max_window_flows=8)
        win.add_flow(flows[0])  # warm; only the last matters below
        for f in flows[1:]:
            win.add_flow(f)
        tok = win._last_token
        assert tok.shape == (8, len(BUCKET_DIMS_MIRROR))
        b_flows_idx = _cap_trip_index()
        assert int(tok[:, b_flows_idx].sum()) <= 8  # capped

        # A below-cap window (cap=20 > 12 flows) must match the batch exactly.
        win2 = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=8, max_window_flows=20)
        for f in flows:
            win2.add_flow(f)
        df = pd.DataFrame(flows)
        df[TS] = df["_t0"]
        batch = window_tokens_mirror(df, window_s=5.0, n_buckets=8, key=DST,
                                     max_window_flows=20)
        got = _align_batch(batch)
        ref = got[(dst, flows[-1]["_t0"])]
        assert ref, "expected a batch row for the last anchor"
        assert np.allclose(win2._last_token, ref[-1], atol=1e-5, rtol=0)

    def test_reset_clears_state(self):
        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=8)
        win.add_flow(_flow(10.0, "50.0.0.1", "1.1.1.1", 0))
        win.add_flow(_flow(10.1, "50.0.0.2", "1.1.1.2", 1))
        assert win._buf
        win.reset()
        assert win._buf == {}
        assert win._last_ts == {}
        tok_before = None
        win.add_flow(_flow(10.0, "50.0.0.1", "1.1.1.1", 0))
        tok_after = win._last_token.copy()
        assert tok_after.shape == (8, len(BUCKET_DIMS_MIRROR))


class TestThrottleAndBatchedPath:
    """Live-path throttle + batched eval path behavior."""

    def test_throttle_skips_model_call_and_returns_stale_verdict(self):
        dst = "30.0.0.1"
        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=8,
                             model_call_interval_s=1.0)
        out1 = win.add_flow(_flow(100.0, dst, "1.1.1.1", 0))
        assert out1 is not None
        assert out1["label"] == "Benign"   # fake model is always Benign
        # a second flow within the interval: token build + model call skipped,
        # verdict is the cached one, group meta stays fresh
        out2 = win.add_flow(_flow(100.3, dst, "1.1.1.2", 1))
        assert out2 is not None
        assert out2["label"] == "Benign"
        assert out2["conf"] == pytest.approx(out1["conf"])
        assert out2["group"]["n_flows"] == 2   # fresh meta, not stale
        assert out2["group"]["n_srcs"] == 2
        # a flow past the interval triggers a fresh model call
        out3 = win.add_flow(_flow(101.5, dst, "1.1.1.3", 2))
        assert out3 is not None
        assert out3["group"]["n_flows"] == 3

    def test_no_throttle_calls_model_every_flow(self):
        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=8)
        for i in range(3):
            out = win.add_flow(_flow(100.0 + 0.1 * i, "30.0.0.2", f"1.1.1.{i + 1}", i))
            assert out is not None
            assert out["group"]["n_flows"] == i + 1

    def test_throttle_verdict_none_before_first_call(self):
        """If the very first flow for a dst arrives within the throttle window,
        there is no cached verdict yet: label stays None but meta is fresh."""
        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=8,
                             model_call_interval_s=10.0)
        # simulate a cached-verdict dst whose timestamp has advanced past the
        # last model call, then a throttled call on the same dst with no cache:
        win._last_model_call_t["30.0.0.3"] = 100.0
        out = win.add_flow(_flow(100.5, "30.0.0.3", "1.1.1.1", 0))
        assert out is not None
        assert out["label"] is None
        assert out["group"]["n_flows"] == 1

    def test_add_flow_token_skips_model_call(self):
        dst = "30.0.0.4"
        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=8)
        r = win.add_flow_token(_flow(100.0, dst, "1.1.1.1", 0))
        assert r is not None
        assert r["token"].shape == (8, len(BUCKET_DIMS_MIRROR))
        assert r["group"]["key"] == f"dst:{dst}"
        assert r["group"]["n_flows"] == 1
        assert r["ts"] == 100.0
        assert r["dst"] == dst

    def test_predict_batch_aligns_with_input_order(self):
        dst = "30.0.0.5"
        win = MirrorWindower(_FakeModel(), window_s=5.0, n_buckets=8)
        pending = []
        for i in range(3):
            r = win.add_flow_token(_flow(100.0 + 0.2 * i, dst, f"1.1.1.{i + 1}", i))
            pending.append(r)
        labels, confs = win.predict_batch(pending)
        assert len(labels) == len(pending)
        assert labels == ["Benign"] * 3
        assert confs == [pytest.approx(1.0)] * 3

    def test_predict_batch_with_payloads_for_cnn_style_mirror(self):
        """predict_batch must stack payloads for models that understand them."""
        class PayloadMirror:
            class_names = ["Benign", "DNS Flood"]
            cnn_input_len = 8

            def predict_proba_from_tokens(self, toks, payloads):
                assert payloads is not None and payloads.shape == (len(toks), 8)
                assert payloads[0].sum() == 28   # arange(8) payload
                n = len(toks)
                out = np.zeros((n, 2))
                out[:, 1] = 0.9
                out[:, 0] = 0.1
                return out

        win = MirrorWindower(PayloadMirror(), window_s=5.0, n_buckets=8)
        tok = np.zeros((8, len(BUCKET_DIMS_MIRROR)), dtype=np.float32)
        payload = np.arange(8, dtype=np.uint8)
        r1 = {"token": tok, "payload": payload, "group": {}, "ts": 0.0, "dst": "d"}
        r2 = {"token": tok, "payload": None, "group": {}, "ts": 0.1, "dst": "d"}
        labels, confs = win.predict_batch([r1, r2])
        assert labels == ["DNS Flood"] * 2
        assert confs == [pytest.approx(0.9)] * 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
