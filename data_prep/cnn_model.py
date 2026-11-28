"""Combined CNN + MLP model for intrusion detection.

This model extends SimpleNN from model.py by adding a parallel CNN branch
that processes raw payload byte sequences. The CNN output is concatenated
with the numeric + embedding features before the final classifier.

Architecture:
    Numeric features  ──┐
                        ├──→ Concat → MLP → Logits
    Cat embeddings  ───┘
    Payload bytes  ──→ CNN → Embedding ─┘

Usage:
    from cnn_model import CNNMLP
    model = CNNMLP(
        num_numeric_features=54,
        num_classes=10,
        vocab_sizes=vocab_sizes,
        embedding_dims=embedding_dims,
        cnn_embedding_dim=64,
        cnn_input_len=512,
        hidden_layers=[256, 128],
        dropout_p=0.3,
    )
    # forward(numeric_x, cat_indices, payload)
    logits = model(numeric_x, cat_indices, payload)
"""

import torch
import torch.nn as nn
from model import SimpleNN  # reuses embedding logic
from cnn_payload_encoder import PayloadCNN


class CNNMLP(nn.Module):
    """Combined CNN (payload) + MLP (tabular) classifier.

    Parameters
    ----------
    num_numeric_features : int
        Number of standardised numeric columns.
    num_classes : int
        Number of output classes.
    vocab_sizes : dict
        Mapping categorical column name -> vocabulary size.
    embedding_dims : dict
        Mapping categorical column name -> embedding dimension.
    cnn_embedding_dim : int
        Output dimension of the CNN payload encoder.
    cnn_input_len : int
        Byte-sequence length expected by the CNN.
    cnn_channels : list[int], optional
        CNN channel sizes. Defaults to [32, 64].
    cnn_kernel_sizes : list[int], optional
        CNN kernel sizes. Defaults to [8, 5].
    cnn_strides : list[int], optional
        CNN strides. Defaults to [2, 1].
    hidden_layers : list[int], optional
        MLP hidden layer sizes. Defaults to [256, 128].
    dropout_p : float, optional
        Dropout probability for the MLP. Defaults to 0.0 at inference.
    """

    def __init__(
        self,
        num_numeric_features: int,
        num_classes: int,
        vocab_sizes: dict,
        embedding_dims: dict,
        cnn_embedding_dim: int = 64,
        cnn_input_len: int = 512,
        cnn_channels: list = None,
        cnn_kernel_sizes: list = None,
        cnn_strides: list = None,
        hidden_layers: list = None,
        dropout_p: float = 0.0,
    ):
        super().__init__()

        # CNN payload encoder
        self.cnn = PayloadCNN(
            input_len=cnn_input_len,
            embedding_dim=cnn_embedding_dim,
            channels=cnn_channels,
            kernel_sizes=cnn_kernel_sizes,
            strides=cnn_strides,
        )

        # Tabular branch (reuses SimpleNN's embedding + MLP)
        self.tabular = SimpleNN(
            num_numeric_features=num_numeric_features,
            num_classes=num_classes,
            vocab_sizes=vocab_sizes,
            embedding_dims=embedding_dims,
            hidden_layers=hidden_layers,
            dropout_p=dropout_p,
        )

        # Fuse CNN output with the tabular branch's last hidden layer
        # We intercept the tabular stack before the final logits layer
        # and concatenate the CNN embedding there.
        #
        # Strategy: rebuild the tabular stack up to the penultimate layer,
        # then add a fusion layer that takes (tabular_hidden, cnn_embedding).

        # Extract the tabular layers up to (but not including) the logits
        tabular_layers = list(self.tabular.stack[:-1])  # all but the final Linear
        # Find the last Linear layer to determine the output dimension
        last_hidden_dim = hidden_layers[-1]
        for layer in reversed(tabular_layers):
            if isinstance(layer, nn.Linear):
                last_hidden_dim = layer.out_features
                break

        # Fusion: concatenate tabular hidden + CNN embedding → classifier
        fusion_input_dim = last_hidden_dim + cnn_embedding_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_input_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_p),
            nn.Linear(fusion_input_dim // 2, num_classes),
        )

        # Store for forward pass
        self._tabular_backbone = nn.Sequential(*tabular_layers)

    def forward(self, numeric_x, cat_indices, payload):
        """Forward pass through CNN + MLP fusion.

        Parameters
        ----------
        numeric_x : torch.Tensor
            Standardised numeric features, shape (B, num_numeric_features).
        cat_indices : dict
            Categorical column indices, keyed by column name.
        payload : torch.Tensor
            Raw byte sequences, shape (B, seq_len).

        Returns
        -------
        torch.Tensor
            Per-class logits, shape (B, num_classes).
        """
        # CNN branch: payload → embedding
        cnn_emb = self.cnn(payload)  # (B, cnn_embedding_dim)

        # Tabular branch: numeric + embeddings → hidden
        # Clamp out-of-range categorical codes to the unseen embedding (index 0)
        clamped = {}
        for col, idx in cat_indices.items():
            n = self.tabular.embeddings[col].num_embeddings
            out_of_range = (idx < 0) | (idx >= n)
            clamped[col] = torch.where(out_of_range, torch.zeros_like(idx), idx)
        embedded = [self.tabular.embeddings[col](clamped[col]) for col in cat_indices]
        tabular_hidden = self._tabular_backbone(
            torch.cat([numeric_x] + embedded, dim=1)
        )  # (B, last_hidden_dim)

        # Fuse and classify
        combined = torch.cat([tabular_hidden, cnn_emb], dim=1)
        return self.fusion(combined)  # (B, num_classes)


def build_cnn_mlp(
    num_numeric_features: int,
    num_classes: int,
    vocab_sizes: dict,
    embedding_dims: dict,
    cnn_input_len: int = 512,
    cnn_embedding_dim: int = 64,
    cnn_channels: list = None,
    cnn_kernel_sizes: list = None,
    cnn_strides: list = None,
    hidden_layers: list = None,
    dropout_p: float = 0.3,
    device: str = "cpu",
) -> CNNMLP:
    """Factory: build a CNNMLP from the same vocab/numeric profile as train_model.py.

    Parameters
    ----------
    num_numeric_features : int
        Number of numeric features (e.g. 54 for tshark, 67 for expanded).
    num_classes : int
        Number of classes (10 for ACI-IoT).
    vocab_sizes : dict
        Categorical vocab sizes from vocab_sizes.pkl.
    embedding_dims : dict
        Embedding dimensions per categorical column.
    cnn_input_len : int
        Byte-sequence length for the CNN.
    cnn_embedding_dim : int
        CNN output embedding dimension.
    cnn_channels : list, optional
        CNN channel sizes. Defaults to [32, 64].
    cnn_kernel_sizes : list, optional
        CNN kernel sizes. Defaults to [8, 5].
    cnn_strides : list, optional
        CNN strides. Defaults to [2, 1].
    hidden_layers : list, optional
        MLP hidden dims. Defaults to [256, 128].
    dropout_p : float, optional
        Dropout rate. Defaults to 0.3 for training.
    device : str
        Device to build on.

    Returns
    -------
    CNNMLP
        Ready-to-train model on the given device.
    """
    hidden_layers = hidden_layers or [256, 128]
    # Default embedding dims: 4 for small vocabs, 8 for large
    embedding_dims = {
        col: min(8, max(4, (vocab_sizes[col] // 4)))
        for col in vocab_sizes
    }

    model = CNNMLP(
        num_numeric_features=num_numeric_features,
        num_classes=num_classes,
        vocab_sizes=vocab_sizes,
        embedding_dims=embedding_dims,
        cnn_input_len=cnn_input_len,
        cnn_embedding_dim=cnn_embedding_dim,
        cnn_channels=cnn_channels,
        cnn_kernel_sizes=cnn_kernel_sizes,
        cnn_strides=cnn_strides,
        hidden_layers=hidden_layers,
        dropout_p=dropout_p,
    ).to(device)

    return model
