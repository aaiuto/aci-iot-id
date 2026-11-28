"""Dst-keyed window tokens and GRU for distributed floods.

Source-keyed windows are sparse for many-source/one-victim floods; the mirror
adds source-cardinality dims and must be retrained dst-keyed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from data_prep.windowing_expanded import (
    BUCKET_DIMS, BUCKET_LOG, BUCKET_CAP,
    BUCKET_PLEN, BUCKET_PENT, BUCKET_PREPT, BUCKET_PUNIF, BUCKET_HTTP, BUCKET_DNS,
    DEFAULT_WINDOW_S, DEFAULT_N_BUCKETS,
    TS, LABEL, SRC, DST, PORT,
    _as_seconds, _US_TO_S, _RATE_CAP,
)
from data_prep.window_rnn import _DEVICE


BUCKET_DDSRC = "b_ddsrc"   # distinct source IPs in the bucket
BUCKET_SPORT = "b_sport"   # distinct source ports in the bucket

BUCKET_DIMS_MIRROR = list(BUCKET_DIMS) + [BUCKET_DDSRC, BUCKET_SPORT]

BUCKET_LOG_MIRROR = set(BUCKET_LOG) | {BUCKET_DDSRC, BUCKET_SPORT}

BUCKET_CAP_MIRROR = dict(BUCKET_CAP)
BUCKET_CAP_MIRROR[BUCKET_DDSRC] = 1e6
BUCKET_CAP_MIRROR[BUCKET_SPORT] = 1e6

_SRC_PORT = "Src Port"


def window_tokens_mirror(df: pd.DataFrame, window_s: float = DEFAULT_WINDOW_S,
                         key: str = DST, n_buckets: int = DEFAULT_N_BUCKETS,
                         max_window_flows: int | None = None,
                         passthrough: list[str] | None = None) -> pd.DataFrame:
    """Emit dst-keyed window tokens with source-cardinality dims.

    ``max_window_flows`` bounds dense windows for tractable bucketing and keeps
    train/infer window saturation aligned. ``passthrough`` names extra input
    columns (e.g. per-flow payload tensors) carried verbatim onto the output
    rows, keeping the frame aligned with the caller's payload alignment.
    """
    df = _as_seconds(df)
    n_tokens = n_buckets
    dims = BUCKET_DIMS_MIRROR
    n_in = len(dims)
    out = []
    for _, host in df.groupby(key, sort=False):
        host = host.sort_values(TS).reset_index(drop=True)
        ts = host[TS].to_numpy(dtype=np.float64)
        lo = ts - window_s
        dst_arr = host[DST].to_numpy() if DST in host.columns else None
        src_arr = host[SRC].to_numpy() if SRC in host.columns else None
        port_arr = host[PORT].to_numpy() if PORT in host.columns else None
        sport_arr = host[_SRC_PORT].to_numpy() if _SRC_PORT in host.columns else None

        def _prep_col_arr(vals: pd.Series, colname: str) -> np.ndarray:
            v = vals.to_numpy(dtype=np.float64)
            if colname in _US_TO_S:
                v = v / 1e6
            elif colname == "Flow Bytes/s":
                v = np.nan_to_num(v, posinf=_RATE_CAP, neginf=0.0)
                v = np.clip(v, 0.0, _RATE_CAP)
            else:
                v = np.nan_to_num(v, posinf=0.0, neginf=0.0)
            return v

        def _mean_col(c: str):
            if c not in host.columns:
                return None
            return _prep_col_arr(host[c].fillna(0.0), c)

        m_dur = _mean_col("Flow Duration")
        m_iat = _mean_col("Flow IAT Mean")
        m_byt = _mean_col("Flow Bytes/s")
        m_fpk = _mean_col("Total Fwd Packet")
        m_bpk = _mean_col("Total Bwd packets")
        m_fpl = _mean_col("Fwd Packet Length Mean")
        m_bpl = _mean_col("Bwd Packet Length Mean")
        tfp = host["Total Fwd Packet"].fillna(0).to_numpy(float) if "Total Fwd Packet" in host.columns else None
        tbp = host["Total Bwd packets"].fillna(0).to_numpy(float) if "Total Bwd packets" in host.columns else None
        tlfp = host["Total Length of Fwd Packet"].fillna(0).to_numpy(float) if "Total Length of Fwd Packet" in host.columns else None
        tlbp = host["Total Length of Bwd Packet"].fillna(0).to_numpy(float) if "Total Length of Bwd Packet" in host.columns else None
        proto = host["Protocol"].fillna(0).astype(int).to_numpy() if "Protocol" in host.columns else None

        m_plen = _mean_col("payload_len_mean")
        m_pent = _mean_col("entropy_mean")
        m_prept = _mean_col("repeated_byte_ratio_mean")
        m_http = _mean_col("http_frac")
        m_dns = _mean_col("dns_frac")

        dim_idx = {d: j for j, d in enumerate(dims)}
        rng = np.random.default_rng(0)

        for i in range(len(host)):
            idx = np.where((ts > lo[i]) & (ts <= ts[i]))[0]
            tok = np.zeros((n_tokens, n_in), dtype=np.float32)
            if idx.size:
                if max_window_flows is not None and idx.size > max_window_flows:
                    idx = rng.choice(idx, size=max_window_flows, replace=False)
                    idx = np.sort(idx)  # keep bucket order temporal
                wspan = ts[i] - lo[i]
                if wspan <= 0:
                    bi = np.zeros(idx.size, dtype=np.int64)
                else:
                    fr = (ts[idx] - lo[i]) / wspan
                    bi = np.minimum((fr * n_tokens).astype(np.int64), n_tokens - 1)
                for b in range(n_tokens):
                    inb = idx[bi == b]
                    if inb.size == 0:
                        continue
                    tok[b, dim_idx["b_flows"]] = inb.size
                    tok[b, dim_idx["b_ddst"]] = (pd.Series(dst_arr[inb]).nunique() if dst_arr is not None else 0.0)
                    tok[b, dim_idx["b_dport"]] = (pd.Series(port_arr[inb]).nunique() if port_arr is not None else 0.0)
                    # Source-side cardinality separates floods from single heavy flows.
                    tok[b, dim_idx[BUCKET_DDSRC]] = (pd.Series(src_arr[inb]).nunique() if src_arr is not None else 0.0)
                    tok[b, dim_idx[BUCKET_SPORT]] = (pd.Series(sport_arr[inb]).nunique() if sport_arr is not None else 0.0)
                    for dim, arr in (("b_dur", m_dur), ("b_iat", m_iat),
                                     ("b_bytes_s", m_byt), ("b_fwd_pk", m_fpk),
                                     ("b_bwd_pk", m_bpk), ("b_fwd_plen", m_fpl),
                                     ("b_bwd_plen", m_bpl)):
                        if arr is not None:
                            tok[b, dim_idx[dim]] = np.nanmean(arr[inb])
                    tf = tfp[inb].sum() if tfp is not None else 0.0
                    tb = tbp[inb].sum() if tbp is not None else 0.0
                    tot = tf + tb
                    tok[b, dim_idx["b_dir_pkt"]] = (tf / tot) if tot > 0 else 0.5
                    lf = tlfp[inb].sum() if tlfp is not None else 0.0
                    lb = tlbp[inb].sum() if tlbp is not None else 0.0
                    totl = lf + lb
                    tok[b, dim_idx["b_dir_byte"]] = 1.0 if totl == 0 else (lf / totl)
                    if proto is not None:
                        p = proto[inb]
                        tok[b, dim_idx["b_tcp"]] = (p == 6).mean()
                        tok[b, dim_idx["b_udp"]] = (p == 17).mean()
                        tok[b, dim_idx["b_icmp"]] = (p == 1).mean()
                    if m_plen is not None:
                        tok[b, dim_idx[BUCKET_PLEN]] = np.nanmean(m_plen[inb])
                    if m_pent is not None:
                        tok[b, dim_idx[BUCKET_PENT]] = np.nanmean(m_pent[inb])
                    if m_prept is not None:
                        tok[b, dim_idx[BUCKET_PREPT]] = np.nanmean(m_prept[inb])
                    if m_plen is not None and inb.size > 1:
                        plen_r = np.round(m_plen[inb])
                        counts = pd.Series(plen_r).value_counts()
                        tok[b, dim_idx[BUCKET_PUNIF]] = float(counts.iloc[0] / inb.size) if len(counts) else 0.0
                    elif m_plen is not None:
                        tok[b, dim_idx[BUCKET_PUNIF]] = 1.0
                    if m_http is not None:
                        tok[b, dim_idx[BUCKET_HTTP]] = np.nanmean(m_http[inb])
                    if m_dns is not None:
                        tok[b, dim_idx[BUCKET_DNS]] = np.nanmean(m_dns[inb])
            cur = host.iloc[i]
            row = {"tok": tok}
            if LABEL in host.columns:
                row[LABEL] = cur[LABEL]
            elif "label" in host.columns:
                row["Label"] = cur["label"]
            row["_key"] = cur[key]
            row["_ts"] = ts[i]
            for col in passthrough or ():
                if col in host.columns:
                    row[col] = cur[col]
            out.append(row)
    return pd.DataFrame(out).reset_index(drop=True)


_DIM_IDX = {d: j for j, d in enumerate(BUCKET_DIMS_MIRROR)}
_LOG_DIMS = [j for j, d in enumerate(BUCKET_DIMS_MIRROR) if d in BUCKET_LOG_MIRROR]
_CAP_DIMS = {j: BUCKET_CAP_MIRROR[d] for j, d in enumerate(BUCKET_DIMS_MIRROR) if d in BUCKET_CAP_MIRROR}


class _WindowGRUMirror(nn.Module):
    def __init__(self, time: int, n_in: int, n_class: int, hidden: int = 128,
                 n_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, num_layers=n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Linear(hidden, n_class)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(x)
        return self.head(h[-1])


class WindowRNNMirror:
    """GRU sequence classifier over the 23-dim mirror tokens (dst-keyed)."""

    def __init__(self, class_names, hidden: int = 128, n_layers: int = 1,
                 dropout: float = 0.0, n_buckets: int = DEFAULT_N_BUCKETS,
                 seed: int | None = None):
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self.class_names = list(class_names)
        self.n_class = len(self.class_names)
        self.n_in = len(BUCKET_DIMS_MIRROR)
        self.n_buckets = n_buckets
        self._model = _WindowGRUMirror(n_buckets, self.n_in, self.n_class,
                                       hidden=hidden, n_layers=n_layers, dropout=dropout)
        self._model.to(_DEVICE)
        self._fitted = False
        # None keeps raw softmax for checkpoints without a temperature fit.
        self._calibrator = None

    def _prep(self, toks: np.ndarray) -> np.ndarray:
        x = np.clip(toks, 0.0, None).copy()
        for j, cap in _CAP_DIMS.items():
            x[:, :, j] = np.clip(x[:, :, j], 0.0, cap)
        for j in _LOG_DIMS:
            x[:, :, j] = np.log1p(x[:, :, j])
        return x

    def _tokens(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        out = np.zeros((n, self.n_buckets, self.n_in), dtype=np.float32)
        for i, row in enumerate(df["tok"]):
            t = np.asarray(row, dtype=np.float32)
            if t.shape != (self.n_buckets, self.n_in):
                t2 = np.zeros((self.n_buckets, self.n_in), dtype=np.float32)
                r = min(t.shape[0], self.n_buckets)
                c = min(t.shape[1], self.n_in)
                t2[:r, :c] = t[:r, :c]
                t = t2
            out[i] = t
        return out

    def fit(self, df: pd.DataFrame, y: pd.Series, epochs: int = 8, batch: int = 256,
            lr: float = 1e-3, verbose: bool = True) -> "WindowRNNMirror":
        y = y.to_numpy()
        c2i = {c: i for i, c in enumerate(self.class_names)}
        y_idx = np.array([c2i.get(v, 0) for v in y], dtype=np.int64)
        counts = np.bincount(y_idx, minlength=self.n_class).astype(np.float64)
        counts[counts == 0] = 1.0
        weights = np.clip(counts.sum() / (self.n_class * counts), 0.1, 10.0)
        w_tensor = torch.tensor(weights, dtype=torch.float32, device=_DEVICE)
        X = self._prep(self._tokens(df))
        X_t = torch.tensor(X, dtype=torch.float32, device=_DEVICE)
        y_t = torch.tensor(y_idx, dtype=torch.long, device=_DEVICE)
        opt = torch.optim.Adam(self._model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss(weight=w_tensor)
        self._model.train()
        n = len(X_t)
        for ep in range(epochs):
            perm = torch.randperm(n, device=_DEVICE)
            tot = 0.0
            nb = 0
            for s in range(0, n, batch):
                idx = perm[s:s + batch]
                self._model.zero_grad()
                loss = loss_fn(self._model(X_t[idx]), y_t[idx])
                loss.backward()
                opt.step()
                tot += loss.item()
                nb += 1
            if verbose:
                acc = (self._model(X_t[:min(n, 5000)]).argmax(1) == y_t[:min(n, 5000)]).float().mean()
                print(f"    epoch {ep+1}/{epochs}: loss={tot/nb:.4f} sample_acc={acc:.3f}")
        self._fitted = True
        return self

    def set_calibrator(self, cal: dict | None):
        """Attach a fitted temperature dict (or None to use raw softmax)."""
        self._calibrator = cal if isinstance(cal, dict) and cal.get("temperature") else None

    @staticmethod
    def _temperature_vector(cal: dict, n_class: int) -> np.ndarray:
        """Per-class vector when it matches this model, else the scalar."""
        fitted = cal.get("temperatures")
        if fitted is not None and len(fitted) == n_class:
            vec = np.asarray(fitted, dtype=np.float64)
        else:
            vec = np.full(n_class, float(cal.get("temperature", 1.0) or 1.0))
        return np.clip(vec, 1e-6, None)

    def predict_logits(self, df: pd.DataFrame) -> np.ndarray:
        """Raw (N, K) logits for calibration fitting and audits.

        Ordinary callers use ``predict_proba`` so the calibrator is applied once,
        where the gate sees it.
        """
        self._model.eval()
        X = self._prep(self._tokens(df))
        X_t = torch.tensor(X, dtype=torch.float32, device=_DEVICE)
        with torch.no_grad():
            return self._model(X_t).cpu().numpy().astype(np.float64)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        z = self.predict_logits(df)
        if self._calibrator is None:
            e = np.exp(z - z.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)
        # A vector of equal temperatures is equivalent to a scalar calibrator.
        z = z / self._temperature_vector(self._calibrator, self.n_class)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict_proba_from_token(self, tok, payload=None) -> np.ndarray:
        """Direct single-token call; skips the DataFrame round-trip.

        ``payload`` is accepted for interface parity with the CNN mirror; plain
        mirrors ignore it. ``tok`` is a (n_buckets, n_in) float32 array.
        """
        return self.predict_proba_from_tokens([np.asarray(tok, dtype=np.float32)])

    def predict_proba_from_tokens(self, toks, payloads=None) -> np.ndarray:
        """Direct batched call on pre-built (N, n_buckets, n_in) tokens.

        ``payloads`` is ignored (plain mirrors have no payload branch). Same
        clip/log1p prep and softmax/calibrator as ``predict_proba``.
        """
        self._model.eval()
        X = np.asarray(toks, dtype=np.float32)
        if X.ndim == 2:
            X = X[np.newaxis, ...]
        X = self._prep(X)
        X_t = torch.tensor(X, dtype=torch.float32, device=_DEVICE)
        with torch.no_grad():
            z = self._model(X_t).cpu().numpy().astype(np.float64)
        if self._calibrator is None:
            e = np.exp(z - z.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)
        z = z / self._temperature_vector(self._calibrator, self.n_class)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, df: pd.DataFrame) -> pd.Series:
        probs = self.predict_proba(df)
        idx = probs.argmax(axis=1)
        return pd.Series([self.class_names[i] for i in idx], index=df.index)

    def save(self, path):
        from pathlib import Path
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self._model.state_dict(),
            "class_names": self.class_names, "n_in": self.n_in,
            "n_buckets": self.n_buckets, "hidden": self._model.gru.hidden_size,
            "n_layers": self._model.gru.num_layers, "fitted": self._fitted,
        }, path)

    @classmethod
    def load(cls, path, calibrator_path=None) -> "WindowRNNMirror":
        """Load weights and the sibling ``<stem>_calibrator.pkl`` when present.

        Pass ``calibrator_path`` to override, or a nonexistent path to keep raw softmax.
        """
        from pathlib import Path
        import joblib
        path = Path(path)
        ckpt = torch.load(path, map_location=_DEVICE, weights_only=False)
        obj = cls.__new__(cls)
        obj.class_names = ckpt["class_names"]
        obj.n_class = len(ckpt["class_names"])
        obj.n_in = ckpt["n_in"]
        obj.n_buckets = ckpt["n_buckets"]
        obj._model = _WindowGRUMirror(ckpt["n_buckets"], obj.n_in, obj.n_class,
                                      hidden=ckpt["hidden"], n_layers=ckpt["n_layers"])
        obj._model.load_state_dict(ckpt["state_dict"])
        obj._model.to(_DEVICE)
        obj._model.eval()
        obj._fitted = ckpt.get("fitted", False)
        obj._calibrator = None  # load() uses __new__, so __init__ never ran
        cal_path = (Path(calibrator_path) if calibrator_path is not None
                    else path.with_name(path.stem + "_calibrator.pkl"))
        if cal_path.exists():
            try:
                obj.set_calibrator(joblib.load(cal_path))
            except Exception as exc:  # corrupt fit: raw softmax, don't crash startup
                print(f"(window calibrator at {cal_path} unreadable: {exc}; using raw softmax)")
        return obj


def load_window_mirror(path, calibrator_path=None):
    """Load a window mirror checkpoint, dispatching on the checkpoint type.

    A plain GRU checkpoint (no ``cnn_config``) loads as WindowRNNMirror; a
    CNN checkpoint (with ``cnn_config``) loads as CNNWindowRNNMirror. Both
    classes expose the same ``predict_proba``/``class_names``/``n_class`` API.
    """
    import torch
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("cnn_config"):
        from data_prep.window_mirror_cnn import CNNWindowRNNMirror
        return CNNWindowRNNMirror.load(path, calibrator_path=calibrator_path)
    return WindowRNNMirror.load(path, calibrator_path=calibrator_path)
