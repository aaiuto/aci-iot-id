"""Shared model definition and dataset adapter for the ACI-IoT classifier."""

import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


# Ephemeral client ports are unseen by the embedding, so the IANA port range is
# added as a numeric feature. One shared derivation keeps training and inference
# in agreement.

SRC_PORT_RANGE_COL = "Src Port Range"
DST_PORT_RANGE_COL = "Dst Port Range"


def _bucket_port(port):
    """Map a raw port to its IANA range bucket.

      0  dynamic / ephemeral  49152-65535
      1  registered           1024-49151
      2  well-known           0-1023
      3  unassigned           non-numeric / NaN (keeps the scaler input complete)

    """
    try:
        p = int(port)
    except (TypeError, ValueError):
        return 3
    if 0 <= p < 1024:
        return 2
    if 1024 <= p < 49152:
        return 1
    if 49152 <= p <= 65535:
        return 0
    return 3


def derive_src_port_range(df, src_port_col="Src Port", dst_port_col="Dst Port"):
    """Add both IANA range columns from the raw port columns.

    Share this derivation between training and inference. Invalid ports get
    bucket 3 rather than NaN so the scaler input stays complete, and columns
    already present are preserved so preprocessed files are unchanged.
    """
    existing = {c: df[c] for c in df.columns}
    if src_port_col in df.columns and SRC_PORT_RANGE_COL not in existing:
        existing[SRC_PORT_RANGE_COL] = df[src_port_col].map(_bucket_port).astype("int64")
    if dst_port_col in df.columns and DST_PORT_RANGE_COL not in existing:
        existing[DST_PORT_RANGE_COL] = df[dst_port_col].map(_bucket_port).astype("int64")
    return df.__class__(existing)


# Alias for older call sites.
bucket_src_port = _bucket_port


class SimpleNN(nn.Module):
    """Embed categorical codes, concatenate numeric features, and output logits.

    ``vocab_sizes`` and ``embedding_dims`` are keyed by categorical column name;
    code 0 is the reserved unseen slot. Keep ``dropout_p=0`` at inference so the
    layer layout matches existing checkpoints.
    """

    def __init__(self, num_numeric_features, num_classes, vocab_sizes,
                 embedding_dims, hidden_layers=[256, 128], dropout_p=0.0):
        super(SimpleNN, self).__init__()

        # Keyed by column name so forward() can look them up in any input order.
        self.embeddings = nn.ModuleDict({
            col: nn.Embedding(vocab_sizes[col], embedding_dims[col])
            for col in vocab_sizes
        })

        total_emb_dim = sum(embedding_dims.values())
        input_dim = num_numeric_features + total_emb_dim

        layers = []
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout_p and dropout_p > 0.0:
                layers.append(nn.Dropout(dropout_p))
            input_dim = hidden_dim

        # Logits only; nn.CrossEntropyLoss applies the softmax.
        layers.append(nn.Linear(input_dim, num_classes))

        self.stack = nn.Sequential(*layers)

    def forward(self, numeric_x, cat_indices):
        """Return per-class logits of shape (B, num_classes).

        Out-of-range categorical codes map to the unseen embedding (index 0)
        rather than crashing or aliasing a real category.
        """
        clamped = {}
        for col, idx in cat_indices.items():
            n = self.embeddings[col].num_embeddings
            out_of_range = (idx < 0) | (idx >= n)
            clamped[col] = torch.where(out_of_range, torch.zeros_like(idx), idx)
        embedded = [self.embeddings[col](clamped[col]) for col in cat_indices]
        combined_x = torch.cat([numeric_x] + embedded, dim=1)
        return self.stack(combined_x)


class CSVDataset(Dataset):
    """Serve preprocessed DataFrame rows as tensors.

    A supplied scaler is only applied, so test data uses training statistics.
    IP columns are returned for graph storage but never fed to the model.
    ``__getitem__`` returns (numeric, cat_features, label, ips).
    """

    def __init__(self, dataframe, numeric_cols, cat_cols, label_col, ip_cols=['Src IP', 'Dst IP'], scaler=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.numeric_cols = numeric_cols
        self.cat_cols = cat_cols
        self.label_col = label_col
        self.ip_cols = ip_cols
        self.scaler = scaler

        # Select by name so values stay in the scaler's fitted order even when
        # derived columns were appended after fitting.
        if self.scaler is None:
            self.scaler = StandardScaler()
            self.numeric_cols_df = pd.DataFrame(
                self.scaler.fit_transform(self.dataframe[self.numeric_cols]),
                columns=numeric_cols, index=self.dataframe.index,
            )
        else:
            self.numeric_cols_df = pd.DataFrame(
                self.scaler.transform(self.dataframe[self.numeric_cols]),
                columns=numeric_cols, index=self.dataframe.index,
            )
        self.cat_data = self.dataframe[self.cat_cols].values
        self.labels = self.dataframe[self.label_col].values

        self.ip_data = self.dataframe[self.ip_cols].values

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        numeric_features = torch.tensor(self.numeric_cols_df.iloc[idx].to_numpy(),
                                        dtype=torch.float32)

        cat_features = {}
        for i, col in enumerate(self.cat_cols):
            cat_features[col] = torch.tensor(self.cat_data[idx, i], dtype=torch.long)

        label = torch.tensor(self.labels[idx], dtype=torch.long)

        ips = {}
        for i, col in enumerate(self.ip_cols):
            ips[col] = self.ip_data[idx, i]

        return numeric_features, cat_features, label, ips


def validate_feature_profile(scaler, data_columns, *, cat_cols, ip_cols,
                             label_col, context="scaler"):
    """Check that an input frame supplies every fitted numeric feature.

    Reserved categorical/IP/label columns must not appear among fitted features;
    returns the fitted feature names in fitted order.
    """
    fitted = list(scaler.feature_names_in_)
    reserved = set(cat_cols) | set(ip_cols) | {label_col}
    non_numeric = [c for c in fitted if c in reserved]
    if non_numeric:
        raise ValueError(
            f"{context} profile mismatch: fitted features include "
            f"{len(non_numeric)} non-numeric/reserved column(s) "
            f"{non_numeric[:5]}; re-run training to regenerate consistent artifacts."
        )
    available = set(data_columns)
    missing = [c for c in fitted if c not in available]
    if missing:
        raise ValueError(
            f"{context} profile mismatch: {len(missing)} fitted feature(s) "
            f"absent from the input data {missing[:5]}; "
            "re-run training or supply a matching feature file."
        )
    return fitted
