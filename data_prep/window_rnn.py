"""GRU classifier for expanded window tokens.

Self-contained so it does not depend on the archived module's 15-dim constants.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import torch
from torch import nn

from data_prep.windowing_expanded import (
    BUCKET_DIMS, BUCKET_LOG, BUCKET_CAP, DEFAULT_N_BUCKETS,
)

_DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

_DIM_IDX = {d: j for j, d in enumerate(BUCKET_DIMS)}
_LOG_DIMS = [j for j, d in enumerate(BUCKET_DIMS) if d in BUCKET_LOG]
_CAP_DIMS = {j: BUCKET_CAP[d] for j, d in enumerate(BUCKET_DIMS) if d in BUCKET_CAP}


class _WindowGRU(nn.Module):
    def __init__(self, time: int, n_in: int, n_class: int, hidden: int = 128,
                 n_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, num_layers=n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Linear(hidden, n_class)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(x)
        return self.head(h[-1])


class WindowRNN:
    """Train and predict attack-class windows.

    Expects a DataFrame with ``tok`` (n_buckets × n_in) and ``Label``.
    """

    def __init__(self, class_names: list[str], hidden: int = 128, n_layers: int = 1,
                 dropout: float = 0.0, n_buckets: int = DEFAULT_N_BUCKETS,
                 seed: int | None = None):
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self.class_names = list(class_names)
        self.n_class = len(class_names)
        self.n_in = len(BUCKET_DIMS)
        self.n_buckets = n_buckets
        self._model = _WindowGRU(n_buckets, self.n_in, self.n_class,
                                  hidden=hidden, n_layers=n_layers, dropout=dropout)
        self._model.to(_DEVICE)
        self._fitted = False

    def _prep(self, toks: np.ndarray) -> np.ndarray:
        """Cap heavy-tailed dims, log1p them; shares pass through raw."""
        x = np.clip(toks, 0.0, None).copy()
        for j, cap in _CAP_DIMS.items():
            x[:, :, j] = np.clip(x[:, :, j], 0.0, cap)
        for j in _LOG_DIMS:
            x[:, :, j] = np.log1p(x[:, :, j])
        return x

    def _tokens(self, df: pd.DataFrame) -> np.ndarray:
        """Stack the tok column into (n, n_buckets, n_in), padding/trimming as needed."""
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

    def fit(self, df: pd.DataFrame, y: pd.Series, epochs: int = 8,
            batch: int = 256, lr: float = 1e-3, verbose: bool = True) -> "WindowRNN":
        """Train the GRU with inverse-class-frequency CE weights."""
        y = y.to_numpy()
        class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        y_idx = np.array([class_to_idx.get(v, 0) for v in y], dtype=np.int64)

        counts = np.bincount(y_idx, minlength=self.n_class).astype(np.float64)
        counts[counts == 0] = 1.0
        weights = counts.sum() / (self.n_class * counts)
        weights = np.clip(weights, 0.1, 10.0)
        w_tensor = torch.tensor(weights, dtype=torch.float32, device=_DEVICE)

        X = self._tokens(df)
        X = self._prep(X)
        X_t = torch.tensor(X, dtype=torch.float32, device=_DEVICE)
        y_t = torch.tensor(y_idx, dtype=torch.long, device=_DEVICE)

        opt = torch.optim.Adam(self._model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss(weight=w_tensor)

        self._model.train()
        n = len(X_t)
        for epoch in range(epochs):
            perm = torch.randperm(n, device=_DEVICE)
            total_loss = 0.0
            n_batches = 0
            for start in range(0, n, batch):
                idx = perm[start:start + batch]
                xb, yb = X_t[idx], y_t[idx]
                opt.zero_grad()
                logits = self._model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()
                total_loss += loss.item()
                n_batches += 1
            if verbose:
                acc = (self._model(X_t[:min(n, 5000)]).argmax(1) == y_t[:min(n, 5000)]).float().mean()
                print(f"    epoch {epoch + 1}/{epochs}: loss={total_loss / n_batches:.4f} "
                      f"sample_acc={acc:.3f}")

        self._fitted = True
        return self

    def predict_proba(self, df: pd.DataFrame, batch: int = 4096) -> np.ndarray:
        """Softmax probabilities (n, n_class)."""
        self._model.eval()
        X = self._prep(self._tokens(df))
        X_t = torch.tensor(X, dtype=torch.float32, device=_DEVICE)
        with torch.no_grad():
            probs = torch.softmax(self._model(X_t), dim=1).cpu().numpy()
        return probs

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """Argmax class-name Series."""
        probs = self.predict_proba(df)
        idx = probs.argmax(axis=1)
        return pd.Series([self.class_names[i] for i in idx], index=df.index)

    def save(self, path: str | Path) -> None:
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
        }, path)

    @classmethod
    def load(cls, path: str | Path) -> "WindowRNN":
        path = Path(path)
        ckpt = torch.load(path, map_location=_DEVICE, weights_only=False)
        obj = cls.__new__(cls)
        obj.class_names = ckpt["class_names"]
        obj.n_class = len(ckpt["class_names"])
        obj.n_in = ckpt["n_in"]
        obj.n_buckets = ckpt["n_buckets"]
        obj._model = _WindowGRU(
            ckpt["n_buckets"], ckpt["n_in"], obj.n_class,
            hidden=ckpt["hidden"], n_layers=ckpt["n_layers"],
        )
        obj._model.load_state_dict(ckpt["state_dict"])
        obj._model.to(_DEVICE)
        obj._model.eval()
        obj._fitted = ckpt.get("fitted", False)
        return obj
