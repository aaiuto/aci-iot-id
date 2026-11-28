"""Model-agnostic classification metrics operating on integer label arrays."""

import json
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

DATA = Path(__file__).resolve().parent / "Datasets"
DEFAULT_OUT_DIR = str(DATA / "outputs")


def evaluate(y_true, y_pred, label_names, out_dir=DEFAULT_OUT_DIR, metadata=None):
    """Report metrics for integer label codes and write a PNG heatmap plus JSON.

    ``metadata`` is stored under the ``run`` key; returns the metrics dict.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    n = len(label_names)
    # confusion_matrix silently drops out-of-range codes, so validate up front.
    for name, arr in (("y_true", y_true), ("y_pred", y_pred)):
        invalid = arr[(arr < 0) | (arr >= n)]
        if invalid.size:
            raise ValueError(
                f"{name} contains label codes outside 0..{n - 1}: "
                f"{np.unique(invalid)[:5].tolist()}"
            )

    # zero_division=0 keeps metrics defined for classes with no predictions.
    cm = confusion_matrix(y_true, y_pred, labels=range(n))
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(n), average=None, zero_division=0
    )
    m_p, m_r, m_f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(n), average="macro", zero_division=0
    )
    w_p, w_r, w_f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(n), average="weighted", zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)

    print(f"\n=== Model Evaluation (N={len(y_true):,} test samples) ===")
    print(f"{'Class':<22}{'Precision':>12}{'Recall':>12}{'F1':>12}{'Support':>12}")
    for name, p, r, f, s in zip(label_names, prec, rec, f1, support):
        print(f"{name:<22}{p:>12.4f}{r:>12.4f}{f:>12.4f}{int(s):>12,}")
    print("-" * 70)
    print(f"{'macro avg':<22}{m_p:>12.4f}{m_r:>12.4f}{m_f:>12.4f}{int(support.sum()):>12,}")
    print(f"{'weighted avg':<22}{w_p:>12.4f}{w_r:>12.4f}{w_f:>12.4f}{int(support.sum()):>12,}")
    print(f"\nOverall accuracy: {acc * 100:.2f}%")

    # Attack detection matters independently of the specific class.
    benign_mask = np.array([str(nm).strip().lower() == "benign" for nm in label_names])
    y_true_attack = (1 - benign_mask[y_true]).astype(int)
    y_pred_attack = (1 - benign_mask[y_pred]).astype(int)
    b_p, b_r, b_f, b_s = precision_recall_fscore_support(
        y_true_attack, y_pred_attack, labels=[0, 1], average=None, zero_division=0
    )
    attack_rate = y_true_attack.mean() * 100

    print("\nBinary benign-vs-attack (positive = attack):")
    print(f"{'Class':<22}{'Precision':>12}{'Recall':>12}{'F1':>12}{'Support':>12}")
    for i, name in ((1, "Attack"), (0, "Benign")):
        print(f"{name:<22}{b_p[i]:>12.4f}{b_r[i]:>12.4f}{b_f[i]:>12.4f}{int(b_s[i]):>12,}")
    print(f"Attack share of test set: {attack_rate:.2f}%")

    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, "confusion_matrix.png")
    _plot_confusion_matrix(cm, label_names, png_path)

    metrics = {
        "n_samples": int(len(y_true)),
        "accuracy": round(float(acc), 6),
        "per_class": {
            name: {
                "precision": round(float(p), 6),
                "recall": round(float(r), 6),
                "f1": round(float(f), 6),
                "support": int(s),
            }
            for name, p, r, f, s in zip(label_names, prec, rec, f1, support)
        },
        "macro": {
            "precision": round(float(m_p), 6),
            "recall": round(float(m_r), 6),
            "f1": round(float(m_f), 6),
        },
        "weighted": {
            "precision": round(float(w_p), 6),
            "recall": round(float(w_r), 6),
            "f1": round(float(w_f), 6),
        },
        "binary": {
            "attack": {
                "precision": round(float(b_p[1]), 6),
                "recall": round(float(b_r[1]), 6),
                "f1": round(float(b_f[1]), 6),
                "support": int(b_s[1]),
            },
            "benign": {
                "precision": round(float(b_p[0]), 6),
                "recall": round(float(b_r[0]), 6),
                "f1": round(float(b_f[0]), 6),
                "support": int(b_s[0]),
            },
        },
        # Keep both scales explicit so JSON readers can't confuse them.
        "attack_rate": round(float(attack_rate / 100), 6),
        "attack_rate_percent": round(float(attack_rate), 4),
        "run": metadata or {},
        "label_names": list(label_names),
        "confusion_matrix": cm.tolist(),
    }
    json_path = os.path.join(out_dir, "metrics.json")
    with open(json_path, "w") as fh:
        json.dump(metrics, fh, indent=2)

    print(f"\nSaved confusion matrix: {png_path}")
    print(f"Saved metrics:          {json_path}")
    return metrics


def _plot_confusion_matrix(cm, label_names, path):
    """Save a row-normalized heatmap: the diagonal is each class's detection rate."""
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm,
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums > 0,
    ) * 100

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm_norm, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(label_names)), label_names, rotation=45, ha="right")
    ax.set_yticks(range(len(label_names)), label_names)
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            # Dark cells need white text to stay legible.
            color = "white" if cm_norm[i, j] > 60 else "black"
            ax.text(j, i, f"{cm_norm[i, j]:.1f}", ha="center", va="center",
                    color=color, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (rows normalized to 100%)")
    fig.colorbar(im, ax=ax, label="% of row")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
