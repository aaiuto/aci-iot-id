"""CNN-augmented dst-keyed window GRU.

Sibling of data_prep/window_mirror.py: identical GRU over the same mirror
tokens, plus a parallel 1D CNN branch that encodes the raw payload bytes of
the flow anchoring each window. The two branches are fused before the final
linear layer — the same pattern as data_prep/cnn_model.py (CNN + MLP).

The payload bytes are per-flow (the flow anchoring the window), matched by
5-tuple flow ID from the ACI-IoT payload CSV — the same source and join as the
per-flow CNN trainers. Flows without payload data train and predict on an
all-zero payload tensor.

Checkpoints saved by this module carry a ``cnn_config`` key so
``WindowRNNMirror.load``-style consumers can tell them apart from the plain
deployed mirror; the deployed path is never modified.
"""
from __future__ import annotations

from pathlib import Path

import copy as _copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from data_prep.window_mirror import (  # reuse token prep / mirror constants
    _CAP_DIMS, _DIM_IDX, _LOG_DIMS, _WindowGRUMirror,
    BUCKET_DIMS_MIRROR, BUCKET_DIMS,
    _DEVICE,
)
from data_prep.cnn_payload_encoder import PayloadCNN


class CNNWindowGRU(nn.Module):
    """GRU (window tokens) + 1D CNN (payload bytes), fused before the head."""

    def __init__(self, n_in: int, n_buckets: int, n_class: int, hidden: int = 128,
                 n_layers: int = 1, dropout: float = 0.0,
                 head_dropout: float = 0.0,
                 cnn_input_len: int = 512, cnn_embedding_dim: int = 64,
                 cnn_channels=(32, 64), cnn_kernel_sizes=(8, 5),
                 cnn_strides=(2, 1)):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, num_layers=n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.cnn = PayloadCNN(
            input_len=cnn_input_len,
            embedding_dim=cnn_embedding_dim,
            channels=list(cnn_channels),
            kernel_sizes=list(cnn_kernel_sizes),
            strides=list(cnn_strides),
        )
        # head dropout on the fused embedding — makes the `dropout` arg real
        # even at n_layers=1 (the deployed-mirror-style architecture).
        self.head_dropout = nn.Dropout(head_dropout) if head_dropout > 0 else nn.Identity()
        self.fusion = nn.Linear(hidden + cnn_embedding_dim, n_class)

    def forward(self, x: torch.Tensor, payload: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(x)
        emb = self.cnn(payload)
        return self.fusion(self.head_dropout(torch.cat([h[-1], emb], dim=1)))


class CNNWindowRNNMirror:
    """Drop-in-ish mirror: same API as WindowRNNMirror, plus payloads.

    ``predict_proba(df)`` reads an optional ``_payload`` column (per-row uint8
    tensors) from ``df``; absent or empty columns yield all-zero payloads.
    """

    def __init__(self, class_names, hidden: int = 128, n_layers: int = 1,
                 dropout: float = 0.0, n_buckets: int = 64,
                 cnn_input_len: int = 512, cnn_embedding_dim: int = 64,
                 cnn_channels=(32, 64), cnn_kernel_sizes=(8, 5),
                 cnn_strides=(2, 1),
                 head_dropout: float = 0.0,
                 seed: int | None = None):
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self.class_names = list(class_names)
        self.n_class = len(class_names)
        self.n_in = len(BUCKET_DIMS_MIRROR)
        self.n_buckets = n_buckets
        self.cnn_input_len = cnn_input_len
        self.cnn_embedding_dim = cnn_embedding_dim
        self.cnn_channels = list(cnn_channels)
        self.cnn_kernel_sizes = list(cnn_kernel_sizes)
        self.cnn_strides = list(cnn_strides)
        self._head_dropout_p = float(head_dropout)
        self._model = CNNWindowGRU(
            self.n_in, n_buckets, self.n_class, hidden=hidden,
            n_layers=n_layers, dropout=dropout, head_dropout=head_dropout,
            cnn_input_len=cnn_input_len,
            cnn_embedding_dim=cnn_embedding_dim,
            cnn_channels=self.cnn_channels,
            cnn_kernel_sizes=self.cnn_kernel_sizes,
            cnn_strides=self.cnn_strides,
        )
        self._model.to(_DEVICE)
        self._fitted = False
        self._calibrator = None

    # -- data prep (identical to WindowRNNMirror) ------------------------------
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

    def _payloads(self, df: pd.DataFrame) -> torch.Tensor:
        """Stack the optional _payload column into an (N, seq_len) uint8 tensor."""
        n = len(df)
        seq = self.cnn_input_len
        out = torch.zeros((n, seq), dtype=torch.uint8)
        if "_payload" not in df.columns:
            return out
        col = df["_payload"]
        for i, v in enumerate(col):
            if v is None:
                continue
            arr = np.asarray(v)
            if arr.ndim == 0:
                continue
            if arr.dtype != np.uint8:
                arr = arr.astype(np.uint8)
            if len(arr) >= seq:
                out[i] = torch.tensor(arr[:seq], dtype=torch.uint8)
            else:
                out[i, :len(arr)] = torch.tensor(arr, dtype=torch.uint8)
        return out

    # -- training ---------------------------------------------------------------
    def fit(self, df: pd.DataFrame, y: pd.Series, payloads=None,
            epochs: int = 8, batch: int = 256, lr: float = 1e-3,
            verbose: bool = True, val_df: pd.DataFrame | None = None,
            val_y: pd.Series | None = None, patience: int | None = None,
            lr_schedule: str = "none") -> "CNNWindowRNNMirror":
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
        if payloads is not None:
            P = torch.tensor(np.asarray(payloads), dtype=torch.uint8, device=_DEVICE)
        else:
            P = self._payloads(df).to(_DEVICE)
        P_t = P.float()

        opt = torch.optim.Adam(self._model.parameters(), lr=lr)
        if lr_schedule == "cosine":
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=epochs, eta_min=0.1 * lr)
        else:
            sched = None
        loss_fn = nn.CrossEntropyLoss(weight=w_tensor)
        self._model.train()
        n = len(X_t)

        val_score_fn = None
        if val_df is not None and val_y is not None:
            vy_idx = np.array([c2i.get(v, 0) for v in val_y], dtype=np.int64)
            vX = self._prep(self._tokens(val_df))
            vX_t = torch.tensor(vX, dtype=torch.float32, device=_DEVICE)
            if "_payload" in val_df.columns:
                vP = self._payloads(val_df).to(_DEVICE).float()
            else:
                vP = torch.zeros((len(vX_t), self.cnn_input_len),
                                 dtype=torch.float32, device=_DEVICE)
            vy_t = torch.tensor(vy_idx, dtype=torch.long, device=_DEVICE)

            def val_score_fn():
                self._model.eval()
                with torch.no_grad():
                    pred = self._model(vX_t, vP).argmax(1).cpu().numpy()
                self._model.train()
                per = []
                for c in range(self.n_class):
                    t = vy_idx == c
                    p = pred == c
                    tp = int((t & p).sum())
                    pr = tp / int(p.sum()) if p.sum() else 0.0
                    rc = tp / int(t.sum()) if t.sum() else 0.0
                    per.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
                return float(np.mean(per))

        best_score = -1.0
        best_state = None
        bad = 0
        for ep in range(epochs):
            self._model.train()
            perm = torch.randperm(n, device=_DEVICE)
            tot = 0.0
            nb = 0
            for s in range(0, n, batch):
                idx = perm[s:s + batch]
                self._model.zero_grad()
                loss = loss_fn(self._model(X_t[idx], P_t[idx]), y_t[idx])
                loss.backward()
                opt.step()
                tot += loss.item()
                nb += 1
            if sched is not None:
                sched.step()
            if verbose:
                with torch.no_grad():
                    acc = (self._model(X_t[:min(n, 5000)], P_t[:min(n, 5000)])
                           .argmax(1) == y_t[:min(n, 5000)]).float().mean()
                cur_lr = opt.param_groups[0]["lr"]
                print(f"    epoch {ep+1}/{epochs}: loss={tot/nb:.4f} "
                      f"sample_acc={acc:.3f} lr={cur_lr:.2e}")
            if val_score_fn is not None:
                score = val_score_fn()
                if verbose:
                    print(f"    epoch {ep+1}/{epochs}: val_macro13={score:.4f}")
                if score > best_score + 1e-6:
                    best_score, bad = score, 0
                    best_state = _copy.deepcopy(self._model.state_dict())
                else:
                    bad += 1
                    if patience is not None and bad >= patience:
                        print(f"    early stop at epoch {ep+1} (best val_macro13 {best_score:.4f})")
                        break
        if best_state is not None:
            self._model.load_state_dict(best_state)
        self._fitted = True
        return self

    # -- calibration ----------------------------------------------------------
    def set_calibrator(self, cal: dict | None):
        self._calibrator = cal if isinstance(cal, dict) and cal.get("temperature") else None

    @staticmethod
    def _temperature_vector(cal: dict, n_class: int) -> np.ndarray:
        fitted = cal.get("temperatures")
        if fitted is not None and len(fitted) == n_class:
            vec = np.asarray(fitted, dtype=np.float64)
        else:
            vec = np.full(n_class, float(cal.get("temperature", 1.0) or 1.0))
        return np.clip(vec, 1e-6, None)

    def predict_logits(self, df: pd.DataFrame) -> np.ndarray:
        self._model.eval()
        X = self._prep(self._tokens(df))
        X_t = torch.tensor(X, dtype=torch.float32, device=_DEVICE)
        P = self._payloads(df).to(_DEVICE).float()
        with torch.no_grad():
            return self._model(X_t, P).cpu().numpy().astype(np.float64)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        z = self.predict_logits(df)
        if self._calibrator is None:
            e = np.exp(z - z.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)
        z = z / self._temperature_vector(self._calibrator, self.n_class)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict_proba_from_token(self, tok, payload=None) -> np.ndarray:
        """Direct single-token call; skips the DataFrame round-trip.

        ``tok`` is a (n_buckets, n_in) float32 array; ``payload`` is a uint8
        byte sequence (the anchoring flow), or None for an empty payload.
        """
        return self.predict_proba_from_tokens(
            [np.asarray(tok, dtype=np.float32)],
            self._payload_batch([payload], self.cnn_input_len),
        )

    def predict_proba_from_tokens(self, toks, payloads=None) -> np.ndarray:
        """Direct batched call on pre-built (N, n_buckets, n_in) tokens.

        ``payloads`` is an (N, cnn_input_len) uint8 array (or None for all-zero
        payloads). Same clip/log1p prep and softmax/calibrator as predict_proba.
        """
        self._model.eval()
        X = np.asarray(toks, dtype=np.float32)
        if X.ndim == 2:
            X = X[np.newaxis, ...]
        X = self._prep(X)
        X_t = torch.tensor(X, dtype=torch.float32, device=_DEVICE)
        P = payloads
        if P is None:
            P = torch.zeros((len(X), self.cnn_input_len), dtype=torch.uint8, device=_DEVICE)
        else:
            P = torch.as_tensor(np.asarray(P), dtype=torch.uint8, device=_DEVICE)
        with torch.no_grad():
            z = self._model(X_t, P.float()).cpu().numpy().astype(np.float64)
        if self._calibrator is None:
            e = np.exp(z - z.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)
        z = z / self._temperature_vector(self._calibrator, self.n_class)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    @staticmethod
    def _payload_batch(payloads, seq):
        """Stack per-row payload arrays into an (N, seq) uint8 tensor."""
        n = len(payloads)
        out = np.zeros((n, seq), dtype=np.uint8)
        for i, p in enumerate(payloads):
            if p is None:
                continue
            arr = np.asarray(p, dtype=np.uint8)
            if arr.ndim == 0:
                continue
            if len(arr) >= seq:
                out[i] = arr[:seq]
            else:
                out[i, :len(arr)] = arr
        return out

    def predict(self, df: pd.DataFrame) -> pd.Series:
        probs = self.predict_proba(df)
        idx = probs.argmax(axis=1)
        return pd.Series([self.class_names[i] for i in idx], index=df.index)

    # -- serialization --------------------------------------------------------
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": self._model.state_dict(),
            "class_names": self.class_names,
            "n_in": self.n_in,
            "n_buckets": self.n_buckets,
            "hidden": self._model.gru.hidden_size,
            "n_layers": self._model.gru.num_layers,
            "fitted": self._fitted,
            "cnn_config": {
                "cnn_input_len": self.cnn_input_len,
                "cnn_embedding_dim": self.cnn_embedding_dim,
                "cnn_channels": self.cnn_channels,
                "cnn_kernel_sizes": self.cnn_kernel_sizes,
                "cnn_strides": self.cnn_strides,
                "head_dropout": float(self._head_dropout_p),
            },
        }, path)

    @classmethod
    def load(cls, path, calibrator_path=None) -> "CNNWindowRNNMirror":
        from pathlib import Path
        import joblib
        path = Path(path)
        ckpt = torch.load(path, map_location=_DEVICE, weights_only=False)
        cnn = ckpt.get("cnn_config") or {}
        obj = cls.__new__(cls)
        obj.class_names = ckpt["class_names"]
        obj.n_class = len(ckpt["class_names"])
        obj.n_in = ckpt["n_in"]
        obj.n_buckets = ckpt["n_buckets"]
        obj.cnn_input_len = int(cnn.get("cnn_input_len", 512))
        obj.cnn_embedding_dim = int(cnn.get("cnn_embedding_dim", 64))
        obj.cnn_channels = list(cnn.get("cnn_channels", [32, 64]))
        obj.cnn_kernel_sizes = list(cnn.get("cnn_kernel_sizes", [8, 5]))
        obj.cnn_strides = list(cnn.get("cnn_strides", [2, 1]))
        obj._head_dropout_p = float(cnn.get("head_dropout", 0.0))
        obj._model = CNNWindowGRU(
            ckpt["n_in"], ckpt["n_buckets"], obj.n_class,
            hidden=ckpt["hidden"], n_layers=ckpt["n_layers"],
            cnn_input_len=obj.cnn_input_len,
            cnn_embedding_dim=obj.cnn_embedding_dim,
            cnn_channels=obj.cnn_channels,
            cnn_kernel_sizes=obj.cnn_kernel_sizes,
            cnn_strides=obj.cnn_strides,
            head_dropout=obj._head_dropout_p,
        )
        obj._model.load_state_dict(ckpt["state_dict"])
        obj._model.to(_DEVICE)
        obj._model.eval()
        obj._fitted = ckpt.get("fitted", False)
        obj._calibrator = None
        cal_path = (Path(calibrator_path) if calibrator_path is not None
                    else path.with_name(path.stem + "_calibrator.pkl"))
        if cal_path.exists():
            try:
                obj.set_calibrator(joblib.load(cal_path))
            except Exception:  # noqa: BLE001 - calibrator is optional
                pass
        return obj
