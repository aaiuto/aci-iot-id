"""Two-model routing arbiter: per-flow verdict + gated dst-mirror window + flood gate.

Mirror verdicts are group-scoped and override only trusted classes above threshold;
per-flow class/conf stay untouched, and MirrorWindower tokenizes incrementally.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_prep.windowing_expanded import (
    DST, SRC, PORT, TS,
    _US_TO_S, _RATE_CAP,
    BUCKET_PLEN, BUCKET_PENT, BUCKET_PREPT, BUCKET_PUNIF, BUCKET_HTTP, BUCKET_DNS,
)
from data_prep.window_mirror import BUCKET_DIMS_MIRROR, _SRC_PORT
from taxonomy import SCAN_CLASSES

#: Fail-closed default for the dst-mirror override gate: no class is trusted
#: unless a routing config explicitly names one. Re-evaluation for the
#: promoted CNN stack found no class passing (see artifacts/flow_model/
#: routing.json); the plain-stack trusted set lives only in an explicit
#: rollback routing file, never in a code default.
TRUSTED_OVERRIDE_CLASSES_MIRROR = set()

MIRROR_OVERRIDE_THRESHOLD = 0.95   # confidence required for a mirror override

#: Display-only verdict for the flood gate; intentionally not a trained taxonomy class.
GATE_DISPLAY_CLASS = "Flood/Scan"

#: Opt-in scan-family display class; the window model cannot reliably name a subtype.
SCAN_DISPLAY_CLASS = "Scan"

DEFAULT_WINDOW_S = 5.0
N_BUCKETS = 64
#: Live-safety cap on trailing-window flows; training windows top out near 5,000,
#: so sub-sampling only affects mega-floods and keeps tokens in-distribution.
MAX_WINDOW_FLOWS = 5_000

# Per-flow column -> token dim for the 12 bucket-mean features (batch-tokenizer parity).
MEAN_DIMS = {
    "b_dur": "Flow Duration",
    "b_iat": "Flow IAT Mean",
    "b_bytes_s": "Flow Bytes/s",
    "b_fwd_pk": "Total Fwd Packet",
    "b_bwd_pk": "Total Bwd packets",
    "b_fwd_plen": "Fwd Packet Length Mean",
    "b_bwd_plen": "Bwd Packet Length Mean",
    BUCKET_PLEN: "payload_len_mean",
    BUCKET_PENT: "entropy_mean",
    BUCKET_PREPT: "repeated_byte_ratio_mean",
    BUCKET_HTTP: "http_frac",
    BUCKET_DNS: "dns_frac",
}

# Scalar transforms matching window_tokens_mirror._prep_col_arr (fillna(0) semantics).
def _prep_mean(val, col: str) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        val = 0.0
    val = float(val)
    if col in _US_TO_S:            # microseconds -> seconds (NO nan_to_num after: batch parity)
        return val / 1e6
    if col == "Flow Bytes/s":
        return float(np.clip(np.nan_to_num(val, posinf=_RATE_CAP, neginf=0.0), 0.0, _RATE_CAP))
    return float(np.nan_to_num(val, posinf=0.0, neginf=0.0))


def _prep_total(val) -> float:
    """Batch parity for the four Total-* columns: fillna(0), no further cleaning."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0.0
    return float(val)


def _prep_proto(val) -> int:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0
    return int(val)


def _is_nonunicast(ip: str) -> bool:
    """True for multicast/broadcast/reserved destinations the mirror is uncalibrated on.

    Those addresses are rare in training, so confident labels on them are OOD
    and must not drive the window layer.
    """
    ip = str(ip)
    if ip.lower().startswith("ff"):            # IPv6 multicast (defensive)
        return True
    octets = ip.split(".")
    if len(octets) != 4 or not all(o.isdigit() for o in octets):
        return False
    return int(octets[0]) >= 224 or int(octets[3]) == 255


class MirrorWindower:
    """Incremental dst-keyed 5s/64-bucket windower for the mirror GRU.

    add_flow() returns each flow's group verdict, or None for missing fields or
    non-unicast destinations; token math matches window_tokens_mirror.
    """

    def __init__(self, model, window_s: float = DEFAULT_WINDOW_S,
                 n_buckets: int = N_BUCKETS, max_window_flows: int = MAX_WINDOW_FLOWS,
                 model_call_interval_s: float = 0.0):
        self._model = model
        self._w = float(window_s)
        self._nb = int(n_buckets)
        self._cap = max_window_flows
        self._dim_idx = {d: j for j, d in enumerate(BUCKET_DIMS_MIRROR)}
        self._n_in = len(BUCKET_DIMS_MIRROR)
        self._rng = np.random.default_rng(0)
        self._buf: dict = {}      # dst -> list of per-flow tuples
        self._last_ts: dict = {}  # dst -> last ts seen (cheap prune guard)
        self._now = 0.0
        # Live-path throttle: at most one model call per dst per this many
        # seconds. 0.0 (default) calls the model on every flow. When throttled,
        # the token build and the model call are skipped and the returned
        # verdict is the last-computed one (a slightly stale suggestion).
        self._throttle_s = float(model_call_interval_s or 0.0)
        self._last_model_call_t: dict = {}   # dst -> ts of last model call
        self._last_verdict: dict = {}         # dst -> (label, conf)

    def reset(self) -> None:
        self._buf.clear()
        self._last_ts.clear()
        self._now = 0.0
        self._last_model_call_t.clear()
        self._last_verdict.clear()

    @staticmethod
    def _extract(flow: dict):
        """One flow -> raw tuple, or None when required fields are missing."""
        t = flow.get(TS, flow.get("_t0"))
        dst = flow.get(DST)
        src = flow.get(SRC)
        if t is None or dst is None or src is None:
            return None
        try:
            t = float(t)
        except (TypeError, ValueError):
            return None
        if np.isnan(t):
            return None
        def _f(col):
            v = flow.get(col)
            try:
                return float(v)
            except (TypeError, ValueError):
                return np.nan
        vals = [t, str(dst), str(src), _f(PORT), _f(_SRC_PORT), _prep_proto(flow.get("Protocol"))]
        vals += [_prep_mean(_f(c), c) for c in MEAN_DIMS.values()]
        vals += [_prep_total(flow.get("Total Fwd Packet")), _prep_total(flow.get("Total Bwd packets")),
                 _prep_total(flow.get("Total Length of Fwd Packet")), _prep_total(flow.get("Total Length of Bwd Packet"))]
        vals += [_prep_mean(_f("Flow Bytes/s"), "Flow Bytes/s"),   # for rate reporting (not a token dim)
                 _prep_total(flow.get("Total Fwd Packet")) + _prep_total(flow.get("Total Bwd packets"))]
        # Optional raw payload bytes (per-flow), for CNN window models. Plain
        # mirrors ignore this slot; it rides through unchanged. Live flow dicts
        # carry ``_payload_bytes`` (bytes); eval carries ``_payload`` (uint8).
        payload = flow.get("_payload")
        if payload is None:
            payload = flow.get("_payload_bytes")
        if isinstance(payload, (bytes, bytearray)):
            payload = np.frombuffer(payload, dtype=np.uint8).copy()
        vals.append(payload)
        return tuple(vals)

    # tuple indices
    (T_, DST_, SRC_, DPORT_, SPORT_, PROTO_,
     DUR_, IAT_, BYTES_S_, FPK_, BPK_, FPL_, BPL_, PLEN_, PENT_, PREPT_, HTTP_, DNS_,
     TFP_, TBP_, TLF_, TBLP_, _, PKT_, PAYLOAD_) = range(25)  # slot 22: rate value (not a token dim)

    def _token(self, ts, dst, src, dport, sport, proto,
               dur, iat, bytes_s, fpk, bpk, fpl, bpl,
               plen, pent, prept, http, dns,
               tfp, tbp, tlf, tblp, anchor_t: float) -> np.ndarray:
        """Raw token for the trailing window ending at anchor_t, matching the batch tokenizer.

        Members have ts in (anchor - w, anchor]; buckets use min((fr * nb).astype(int64), nb-1).
        """
        lo = anchor_t - self._w
        m = (ts > lo) & (ts <= anchor_t)
        idx = np.where(m)[0]
        if idx.size == 0:          # cannot happen (self is included) but be safe
            return np.zeros((self._nb, self._n_in), dtype=np.float32)
        if self._cap is not None and idx.size > self._cap:
            idx = np.sort(self._rng.choice(idx, size=self._cap, replace=False))
        fr = (ts[idx] - lo) / self._w
        bi = np.minimum((fr * self._nb).astype(np.int64), self._nb - 1)

        # Sort selected rows by bucket so each bucket is one contiguous slice
        # (replaces 64 full-array np.where scans + per-bucket extraction).
        order = np.argsort(bi, kind="stable")
        sel = idx[order]
        bi_s = bi[order]
        uniq_b = np.unique(bi_s)
        bounds = np.searchsorted(bi_s, uniq_b)

        src_a = src[sel]
        dport_a = dport[sel]
        sport_a = sport[sel]
        proto_a = proto[sel]
        dur_s = dur[sel]
        iat_s = iat[sel]
        bytes_s_s = bytes_s[sel]
        fpk_s = fpk[sel]
        bpk_s = bpk[sel]
        fpl_s = fpl[sel]
        bpl_s = bpl[sel]
        plen_s = plen[sel]
        pent_s = pent[sel]
        prept_s = prept[sel]
        http_s = http[sel]
        dns_s = dns[sel]
        tfp_s = tfp[sel]
        tbp_s = tbp[sel]
        tlf_s = tlf[sel]
        tblp_s = tblp[sel]
        # batch parity: pandas nunique drops NaN -> exclude NaN ports
        dport_valid = ~np.isnan(dport_a)
        sport_valid = ~np.isnan(sport_a)
        dport_v = np.where(dport_valid, dport_a, -1)
        sport_v = np.where(sport_valid, sport_a, -1)
        # -1 is outside the real port range (0..65535), so NaN ports stay distinguishable.

        tok = np.zeros((self._nb, self._n_in), dtype=np.float32)
        di = self._dim_idx
        for j, b in enumerate(uniq_b):
            s = bounds[j]
            e = bounds[j + 1] if j + 1 < len(bounds) else len(bi_s)
            inb = slice(s, e)
            n_inb = e - s
            tok[b, di["b_flows"]] = n_inb
            tok[b, di["b_ddst"]] = 1.0                       # group is one dst
            tok[b, di["b_dport"]] = self._nunique(dport_v[inb], dport_valid[inb])
            tok[b, di["b_ddsrc"]] = len(np.unique(src_a[inb]))
            tok[b, di["b_sport"]] = self._nunique(sport_v[inb], sport_valid[inb])
            for dim, arr in (("b_dur", dur_s), ("b_iat", iat_s), ("b_bytes_s", bytes_s_s),
                             ("b_fwd_pk", fpk_s), ("b_bwd_pk", bpk_s), ("b_fwd_plen", fpl_s),
                             ("b_bwd_plen", bpl_s), (BUCKET_PLEN, plen_s), (BUCKET_PENT, pent_s),
                             (BUCKET_PREPT, prept_s), (BUCKET_HTTP, http_s), (BUCKET_DNS, dns_s)):
                tok[b, di[dim]] = float(np.nanmean(arr[inb]))
            tf, tb = float(np.nansum(tfp_s[inb])), float(np.nansum(tbp_s[inb]))
            tok[b, di["b_dir_pkt"]] = (tf / (tf + tb)) if (tf + tb) > 0 else 0.5
            lf, lb = float(np.nansum(tlf_s[inb])), float(np.nansum(tblp_s[inb]))
            tok[b, di["b_dir_byte"]] = 1.0 if (lf + lb) == 0 else (lf / (lf + lb))
            p = proto_a[inb]
            tok[b, di["b_tcp"]] = float((p == 6).mean())
            tok[b, di["b_udp"]] = float((p == 17).mean())
            tok[b, di["b_icmp"]] = float((p == 1).mean())
            pr = np.round(plen_s[inb])
            if n_inb > 1:
                _, counts = np.unique(pr, return_counts=True)
                tok[b, di[BUCKET_PUNIF]] = float(counts.max() / n_inb)
            else:
                tok[b, di[BUCKET_PUNIF]] = 1.0
        return tok

    @staticmethod
    def _nunique(arr: np.ndarray, valid: np.ndarray) -> float:
        """pandas-``nunique`` parity: count distinct values, dropping NaN."""
        v = arr[valid]
        return float(len(np.unique(v))) if v.size else 0.0

    def _prep_flow(self, flow: dict):
        """Extract, buffer and prune; return (v, t, dst, buf) or None."""
        v = self._extract(flow)
        if v is None:
            return None
        t, dst = v[self.T_], v[self.DST_]
        if _is_nonunicast(str(dst)):
            return None   # window layer uncalibrated on mcast/bcast dsts
        self._now = max(self._now, t)

        buf = self._buf.setdefault(dst, [])
        # keep the buffer time-sorted (pcap/live arrive in order; sort if not)
        if buf and t < buf[-1][self.T_]:
            buf.append(v)
            buf.sort(key=lambda x: x[self.T_])
        else:
            buf.append(v)
        self._last_ts[dst] = t

        # prune this group's window + lazily other groups whose tail is stale
        cutoff = t - self._w
        if buf[0][self.T_] < cutoff:
            self._buf[dst] = [f for f in buf if f[0] >= cutoff]
            buf = self._buf[dst]
        for k in list(self._last_ts):
            if k is not dst and self._last_ts[k] < cutoff:
                b2 = self._buf.get(k)
                if b2 and b2[0][0] < cutoff:
                    keep = [f for f in b2 if f[0] >= cutoff]
                    if keep:
                        self._buf[k] = keep
                    else:
                        self._buf.pop(k, None)
                        self._last_ts.pop(k, None)
        if not buf:
            return None
        return v, t, dst, buf

    def _group_meta(self, dst, buf):
        """Group stats for the GUI card (cohort stats, no verdict)."""
        n = len(buf)
        n_srcs = int(len(np.unique([f[self.SRC_] for f in buf])))
        pkt_rate = float(sum(f[self.PKT_] for f in buf)) / self._w
        return {
            "key": f"dst:{dst}",
            "scope": "dst",
            "dst": dst,
            "n_flows": n,
            "n_srcs": n_srcs,
            "pkt_rate": pkt_rate,
            "span": self._w,
        }

    def _token_for(self, buf, anchor_t):
        """Build the raw (n_buckets, n_in) token for the window ending at anchor_t."""
        ts = np.array([f[self.T_] for f in buf], dtype=np.float64)

        def col(i):
            return np.array([f[i] for f in buf], dtype=np.float64)
        src_a = np.array([f[self.SRC_] for f in buf])

        return self._token(ts, src_a, src_a, col(self.DPORT_), col(self.SPORT_), col(self.PROTO_),
                           col(self.DUR_), col(self.IAT_), col(self.BYTES_S_), col(self.FPK_),
                           col(self.BPK_), col(self.FPL_), col(self.BPL_), col(self.PLEN_),
                           col(self.PENT_), col(self.PREPT_), col(self.HTTP_), col(self.DNS_),
                           col(self.TFP_), col(self.TBP_), col(self.TLF_), col(self.TBLP_), anchor_t)

    def _call_model(self, tok, anchor_payload):
        """Direct single-token model call; skips the DataFrame round-trip."""
        m = self._model
        if hasattr(m, "predict_proba_from_token"):
            return m.predict_proba_from_token(tok, anchor_payload)
        row = {"tok": tok}
        if anchor_payload is not None:
            row["_payload"] = np.asarray(anchor_payload, dtype=np.uint8)
        return m.predict_proba(pd.DataFrame([row]))

    def predict_batch(self, pending):
        """One model call for a chunk of add_flow_token results.

        ``pending`` is a list of dicts with keys token/payload. Returns
        (labels, confs) aligned with the input order.
        """
        m = self._model
        toks = np.stack([r["token"] for r in pending])
        payloads = None
        if any(r["payload"] is not None for r in pending):
            seq = int(getattr(m, "cnn_input_len", 0) or 0)
            if seq:
                payloads = np.zeros((len(pending), seq), dtype=np.uint8)
                for i, r in enumerate(pending):
                    p = r["payload"]
                    if p is None:
                        continue
                    arr = np.asarray(p, dtype=np.uint8)
                    if arr.ndim == 0:
                        continue
                    if len(arr) >= seq:
                        payloads[i] = arr[:seq]
                    else:
                        payloads[i, :len(arr)] = arr
        if hasattr(m, "predict_proba_from_tokens"):
            probs = m.predict_proba_from_tokens(toks, payloads)
        else:
            rows = []
            for r in pending:
                row = {"tok": r["token"]}
                if r["payload"] is not None:
                    row["_payload"] = np.asarray(r["payload"], dtype=np.uint8)
                rows.append(row)
            probs = m.predict_proba(pd.DataFrame(rows))
        labels = [m.class_names[int(p.argmax())] for p in probs]
        confs = [float(p.max()) for p in probs]
        return labels, confs

    def add_flow_token(self, flow: dict) -> dict | None:
        """Fold one flow into its group's window; build the token + group meta
        WITHOUT the model call (the batched eval path consumes these).

        Returns {"token", "payload", "group", "ts", "dst"} or None.
        """
        prep = self._prep_flow(flow)
        if prep is None:
            return None
        v, t, dst, buf = prep
        tok = self._token_for(buf, t)
        self._last_token = tok  # exposed for the self-test vs the batch tokenizer
        anchor_payload = v[self.PAYLOAD_]
        return {"token": tok, "payload": anchor_payload,
                "group": self._group_meta(dst, buf), "ts": t, "dst": dst}

    def add_flow(self, flow: dict) -> dict | None:
        """Fold one flow into its dst group's window; return the verdict + group meta.

        When ``model_call_interval_s`` is set (live path), the token build and
        the model call are skipped between calls; the returned verdict is the
        last-computed one for the dst (a slightly stale suggestion). Group meta
        is always fresh.
        """
        prep = self._prep_flow(flow)
        if prep is None:
            return None
        v, t, dst, buf = prep
        if self._throttle_s > 0.0:
            last = self._last_model_call_t.get(dst)
            if last is not None and (t - last) < self._throttle_s:
                stale = self._last_verdict.get(dst)
                label, conf = stale if stale is not None else (None, 0.0)
                return {"label": label, "conf": conf,
                        "group": dict(self._group_meta(dst, buf), label=label, conf=conf)}
        tok = self._token_for(buf, t)
        self._last_token = tok
        anchor_payload = v[self.PAYLOAD_]
        probs = self._call_model(tok, anchor_payload)
        conf = float(probs.max(axis=1)[0])
        label = self._model.class_names[int(probs.argmax(axis=1)[0])]
        self._last_model_call_t[dst] = t
        self._last_verdict[dst] = (label, conf)
        return {
            "label": label,
            "conf": conf,
            "group": dict(self._group_meta(dst, buf), label=label, conf=conf),
        }


def scan_family_fires(pf_class: str, window_label, window_conf,
                      cfg: dict | None) -> bool:
    """Promote an untrusted scan window to the family class when routing config opts in.

    Requires a Benign per-flow call and no already-trusted verdict; eval and live
    GUI share this function so family verdicts cannot diverge.
    """
    fam = (cfg or {}).get("scan_family") or {}
    if not fam.get("enabled"):
        return False
    if window_label is None or window_label not in SCAN_CLASSES:
        return False
    conf = float(window_conf or 0.0)
    if conf < float(fam.get("threshold", 1.0)):
        return False
    if fam.get("require_no_competing_call", True):
        if (pf_class or "") != "Benign":
            return False
    trusted = set((cfg or {}).get("trusted_classes", TRUSTED_OVERRIDE_CLASSES_MIRROR))
    mirror_threshold = float((cfg or {}).get("mirror_threshold", MIRROR_OVERRIDE_THRESHOLD))
    if window_label in trusted and conf >= mirror_threshold:
        return False
    return True


class RouteArbiter:
    """Combine per-flow, gated mirror and flood-gate verdicts by priority."""

    def __init__(self,
                 trusted: set = TRUSTED_OVERRIDE_CLASSES_MIRROR,
                 mirror_threshold: float = MIRROR_OVERRIDE_THRESHOLD):
        self.trusted = set(trusted)
        self.mirror_threshold = mirror_threshold

    def route(self, pf_class: str, pf_conf: float,
              window: dict | None, gate_flagged: bool) -> dict:
        pf_class = pf_class or ""
        pf_conf = float(pf_conf or 0.0)
        w_label = window["label"] if window else None
        w_conf = float(window["conf"]) if window else 0.0

        w_override = (w_label is not None and w_label != "Benign"
                      and w_label in self.trusted and w_conf >= self.mirror_threshold)
        g = window.get("group") if window else None
        if g is not None:
            # Only trusted mirror verdicts render as alarms; untrusted labels
            # stay suggestions and do not override the per-flow call.
            g["trusted"] = bool(w_override)

        if w_override:
            final_class, final_conf, source = w_label, w_conf, "mirror"
        elif gate_flagged and pf_class in ("Benign", "benign"):
            # Safety net: same semantics as the deployed --flood-gate override.
            final_class, final_conf, source = GATE_DISPLAY_CLASS, max(0.90, pf_conf), "gate"
        else:
            final_class, final_conf, source = pf_class, pf_conf, "per_flow"

        return {
            "final_class": final_class,
            "final_conf": float(final_conf),
            "final_source": source,
            "group": window["group"] if window else None,
        }


def selftest(capture_paths: list, window_s: float = DEFAULT_WINDOW_S,
             n_buckets: int = N_BUCKETS, model=None, verbose: bool = True) -> bool:
    """Replay captures through the incremental windower and compare tokens to batch.

    Returns True when all tokens (and predictions, if a model is given) match.
    """
    from collections import deque
    from data_prep.window_mirror import window_tokens_mirror
    import pyarrow.parquet as pq

    ok = True
    for path in capture_paths:
        pf = pq.ParquetFile(path)
        have = [c for c in (list(BUCKET_DIMS_MIRROR) + ["Src IP", "Dst IP", "Dst Port",
                                                       "Src Port", "Protocol", "_t0", "Label",
                                                       "Flow Duration", "Flow IAT Mean",
                                                       "Flow Bytes/s", "Total Fwd Packet",
                                                       "Total Bwd packets",
                                                       "Fwd Packet Length Mean", "Bwd Packet Length Mean",
                                                       "Total Length of Fwd Packet", "Total Length of Bwd packets",
                                                       "payload_len_mean", "entropy_mean",
                                                       "repeated_byte_ratio_mean", "http_frac", "dns_frac"])
                   if c in pf.schema_arrow.names]
        d = pf.read(columns=have).to_pandas()
        d = d.dropna(subset=["_t0", "Src IP", "Dst IP"]).reset_index(drop=True)
        d = d.sort_values("_t0").reset_index(drop=True)
        if len(d) > 20_000:                      # keep the self-test bounded
            d = d.head(20_000).reset_index(drop=True)
        d[TS] = d["_t0"]                         # trainer _prep parity

        batch = window_tokens_mirror(d, window_s=window_s, n_buckets=n_buckets, key=DST)
        # Batch tokenizer reorders rows; realign via (key, ts) FIFO queues.
        queues: dict = {}
        for _, brow in batch.iterrows():
            queues.setdefault((brow["_key"], float(brow["_ts"])), deque()).append(brow["tok"])

        # Over-cap windows are sub-sampled live, so token parity cannot hold.
        nflows_dim = {d: j for j, d in enumerate(BUCKET_DIMS_MIRROR)}["b_flows"]
        max_win = max(int(np.asarray(t, dtype=np.float64)[:, nflows_dim].sum())
                      for t in batch["tok"])
        if max_win > MAX_WINDOW_FLOWS:
            # Training had no cap, so those windows are OOD; exclude them from the check.
            print(f"  CAP TRIPPED {path}: max batch window {max_win} > {MAX_WINDOW_FLOWS} "
                  f"(those windows are sub-sampled live and excluded from the check)")

        # Equal-ts flows are included by the value-based batch window but not yet
        # visible to the streaming windower; exclude those windows from bit parity.
        _pair = d.groupby([DST, TS]).size()
        _tie_keys = set(_pair[_pair > 1].index)

        win = MirrorWindower(model, window_s=window_s, n_buckets=n_buckets)
        max_diff, n_checked, n_capped, n_tied, n_pred_mismatch = 0.0, 0, 0, 0, 0
        for i in range(len(d)):
            row = d.iloc[i]
            w = win.add_flow(row.to_dict())
            if w is None:
                continue
            q = queues.get((row[DST], float(row[TS])))
            if not q:
                continue
            if (row[DST], float(row[TS])) in _tie_keys:
                n_tied += 1     # equal-ts tie: batch window not comparable
                continue
            bt = np.asarray(q.popleft(), dtype=np.float32)
            if int(bt[:, nflows_dim].sum()) > MAX_WINDOW_FLOWS:
                n_capped += 1     # live path sub-samples; not comparable
                continue
            inc = win._last_token
            max_diff = max(max_diff, float(np.abs(inc - bt).max()))
            n_checked += 1
            if model is not None:
                # proba is deterministic in the token, so this is an exact prediction check.
                p_inc = model.predict_proba(pd.DataFrame({"tok": [inc]}))
                p_bt = model.predict_proba(pd.DataFrame({"tok": [bt]}))
                if int(p_inc.argmax()) != int(p_bt.argmax()):
                    n_pred_mismatch += 1
        excluded = []
        if n_capped: excluded.append(f"{n_capped} cap-subsampled")
        if n_tied: excluded.append(f"{n_tied} equal-ts-tie")
        ex = f"; {', '.join(excluded)} excluded" if excluded else ""
        if max_diff > 1e-6:
            ok = False
            print(f"  MISMATCH {path}: max token diff {max_diff:.2e} over {n_checked} windows "
                  f"(pred flips {n_pred_mismatch}{ex})")
        else:
            print(f"  OK {path}: {n_checked} windows, max token diff {max_diff:.1e}, "
                  f"pred flips {n_pred_mismatch}{ex}")
    return ok


if __name__ == "__main__":
    import glob, os, sys
    import pyarrow.parquet as pq
    from data_prep.window_mirror import WindowRNNMirror
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    frag = os.path.join(root, "Datasets", "real-data", "window-training", "flows")
    # one capture per interesting shape
    picks = []
    for cls, sub in (("SYN Flood", "DoS"), ("ICMP Flood", "DoS"),
                     ("Port Scan", "Recon"), ("Ping Sweep", "Recon"), ("Benign", "Benign")):
        cands = []
        for f in glob.glob(os.path.join(frag, sub, "*.parquet")):
            try:
                lab = pq.ParquetFile(f).read(columns=["Label"]).to_pandas()["Label"].value_counts().idxmax()
            except Exception:
                continue
            if lab == cls:
                cands.append((os.path.getsize(f), f))
        if cands:
            picks.append(max(cands)[1])
    print(f"self-test on {len(picks)} captures:")
    model = None
    mp = os.path.join(root, "Datasets", "window_pcap_model_dst.pth")
    if os.path.exists(mp):
        model = WindowRNNMirror.load(mp)
        print(f"  (model loaded: {mp})")
    sys.exit(0 if selftest(picks, model=model) else 1)
