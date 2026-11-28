"""CNN payload encoder for automated feature extraction from raw packet bytes.

This module provides a lightweight 1D CNN that converts raw packet payloads
into fixed-dimension feature vectors, replacing the hand-crafted payload
features (entropy, ascii_ratio, protocol flags, etc.) used in the expanded
model.

Design choices:
  - 1D conv over byte values (0-255) rather than 2D images: preserves
    temporal ordering, simpler, fewer parameters.
  - Adaptive pooling → fixed output dim regardless of input length.
  - Normalised to [0, 1] float so conv kernels see consistent scale.
  - Configurable depth / width for ablation studies.

Usage:
    from cnn_payload_encoder import PayloadCNN
    model = PayloadCNN(input_len=512, embedding_dim=64)
    # x: (batch, seq_len) byte indices
    features = model(x)  # (batch, embedding_dim)
"""

import torch
import torch.nn as nn


class PayloadCNN(nn.Module):
    """1D CNN that maps raw byte sequences to a fixed-dimension embedding.

    Architecture (default):
        Conv1d(1, 32, k=8, s=2) -> ReLU -> MaxPool(2)
        Conv1d(32, 64, k=5, s=1, p=2) -> ReLU -> AdaptiveMaxPool(1)
        -> output dim = 64

    Parameters
    ----------
    input_len : int
        Expected byte-sequence length (used for padding/truncation at load time).
    embedding_dim : int
        Output dimension of the CNN feature vector.
    channels : list[int]
        Conv channel sizes per layer. Defaults to [32, 64].
    kernel_sizes : list[int]
        Kernel sizes per conv layer. Defaults to [8, 5].
    strides : list[int]
        Strides per conv layer. Defaults to [2, 1].
    pool_size : int
        Pooling window after each conv (2 = half the length).
    """

    def __init__(
        self,
        input_len: int = 512,
        embedding_dim: int = 64,
        channels: list = None,
        kernel_sizes: list = None,
        strides: list = None,
        pool_size: int = 2,
    ):
        super().__init__()
        self.input_len = input_len
        self.embedding_dim = embedding_dim
        channels = channels or [32, 64]
        kernel_sizes = kernel_sizes or [8, 5]
        strides = strides or [2, 1]

        assert len(channels) == len(kernel_sizes) == len(strides), (
            "channels, kernel_sizes, and strides must have the same length"
        )

        layers = []
        in_ch = 1  # single channel: byte values
        for i, (ch, k, s) in enumerate(zip(channels, kernel_sizes, strides)):
            pad = k // 2  # keep length (after pooling) predictable
            layers.append(nn.Conv1d(in_ch, ch, kernel_size=k, stride=s, padding=pad))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool1d(kernel_size=pool_size))
            in_ch = ch

        # Compute output length after conv+pool stack
        seq_len = input_len
        for k, s in zip(kernel_sizes, strides):
            seq_len = ((seq_len + 2 * (k // 2) - k) // s) + 1
            seq_len = seq_len // pool_size
        assert seq_len >= 1, f"Input length {input_len} too short for {channels} layers"

        layers.append(nn.AdaptiveMaxPool1d(1))
        self.backbone = nn.Sequential(*layers)

        # Final projection to target embedding_dim
        self.projection = nn.Linear(in_ch, embedding_dim)
        self.relu = nn.ReLU(inplace=True)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convert byte sequences to fixed-dimension embeddings.

        Parameters
        ----------
        x : torch.Tensor
            Byte indices of shape (batch, seq_len) with values in [0, 255].

        Returns
        -------
        torch.Tensor
            Feature embeddings of shape (batch, embedding_dim).
        """
        # Normalise to [0, 1] and add channel dim -> (B, 1, L)
        x = x.float() / 255.0
        x = x.unsqueeze(1)
        x = self.backbone(x)          # (B, channels[-1], 1)
        x = x.squeeze(-1)             # (B, channels[-1])
        return self.relu(self.projection(x))  # (B, embedding_dim)


class PayloadCNN2D(nn.Module):
    """2D CNN variant: reshapes byte sequence into a square-ish image.

    Useful when you want to exploit spatial correlations in the byte layout.
    Reshapes (B, L) -> (B, H, W, 1) -> (B, 1, H, W) for Conv2d.

    Parameters
    ----------
    input_len : int
        Total number of bytes per sequence (must be a perfect square).
    embedding_dim : int
        Output dimension.
    """

    def __init__(self, input_len: int = 256, embedding_dim: int = 64):
        super().__init__()
        side = int(input_len**0.5)
        assert side * side == input_len, f"input_len={input_len} must be a perfect square"

        self.backbone = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # (side/2) x (side/2)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveMaxPool2d(1),
        )
        self.projection = nn.Sequential(
            nn.Linear(64, embedding_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float() / 255.0
        B, L = x.shape
        side = int(L**0.5)
        x = x.view(B, side, side).unsqueeze(1)  # (B, 1, side, side)
        x = self.backbone(x).squeeze(-1).squeeze(-1)  # (B, 64)
        return self.projection(x)


def build_cnn_for_payload_csv(payload_csv_path: str, max_bytes: int = 512) -> PayloadCNN:
    """Detect the max payload size in the ACI-IoT Payload CSV and build a CNN.

    Reads a sample of rows to determine the typical max byte length, then
    constructs a PayloadCNN with matching input_len.

    Parameters
    ----------
    payload_csv_path : str
        Path to ACI-IoT-2023-Payload.csv (or similar CSV with a 'payload' hex column).
    max_bytes : int
        Upper bound for input_len (default 512). Used as a cap.

    Returns
    -------
    PayloadCNN
        Configured CNN ready for training.
    """
    import pandas as pd
    from pathlib import Path

    df = pd.read_csv(payload_csv_path, usecols=["payload"], nrows=10_000)
    max_len = 0
    for hex_str in df["payload"].dropna().astype(str):
        if len(hex_str) >= 2:
            try:
                n_bytes = len(bytes.fromhex(hex_str))
                max_len = max(max_len, n_bytes)
            except ValueError:
                pass
    input_len = min(max_len, max_bytes)
    # Round up to a convenient size (power of 2 or multiple of 8)
    input_len = ((input_len + 7) // 8) * 8
    return PayloadCNN(input_len=input_len, embedding_dim=64)
