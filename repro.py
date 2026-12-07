"""Shared reproducibility helpers: seeded splits, provenance, and eval-split resolution."""

from __future__ import annotations

import math
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split


def git_commit() -> str | None:
    """Short HEAD commit, or None outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def run_metadata(*, model=None, data=None, seed=None, split=None, **extra) -> dict:
    """Environment + artifact provenance to embed alongside results/metrics."""
    meta = {
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "seed": seed,
        "model": str(model) if model is not None else None,
        "data": str(data) if data is not None else None,
        "split": str(split) if split is not None else None,
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    try:
        import torch
        meta["torch"] = torch.__version__
    except ImportError:
        meta["torch"] = None
    meta.update(extra)
    return meta


def stratified_train_test_split(df, label_col, test_size, seed):
    """Stratified split, falling back to unstratified when a class is too small.

    sklearn cannot stratify classes with fewer than two members or partitions
    too small to hold every class. ``info`` records whether stratification was
    used and the per-class test counts.
    """
    counts = df[label_col].value_counts()
    n_classes = len(counts)
    n_test = math.ceil(len(df) * float(test_size))
    can_stratify = (
        n_classes > 0
        and int(counts.min()) >= 2
        and n_test >= n_classes
        and len(df) - n_test >= n_classes
    )
    if not can_stratify:
        print(
            f"[repro] WARNING: cannot stratify {label_col} "
            f"(min class count {int(counts.min()) if n_classes else 0}, "
            f"{n_classes} classes, {n_test} test rows); using an unstratified split."
        )
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=seed,
        stratify=df[label_col] if can_stratify else None,
    )
    info = {
        "stratified": can_stratify,
        "min_class_count": int(counts.min()) if n_classes else 0,
        "n_classes": n_classes,
        "test_class_counts": {
            str(c): int(n) for c, n in test_df[label_col].value_counts().items()
        },
    }
    return train_df, test_df, info


def seeded_sample_indices(n: int, k: int, seed: int) -> list[int]:
    """Reproducible random sample of ``min(k, n)`` indices from ``range(n)``."""
    return random.Random(seed).sample(range(n), min(k, n))


def resolve_eval_split(data_dir, explicit=None, checkpoint=None):
    """Resolve the eval CSV, warning when a retrained split is newer than the checkpoint.

    Without that warning the canonical file would silently score the old model
    on old data. Returns the path plus an optional warning.
    """
    data_dir = Path(data_dir)
    if explicit:
        return Path(explicit), None
    canonical = data_dir / "test_data.csv"
    retrain = data_dir / "outputs" / "train_test_split.csv"
    if checkpoint is None:
        checkpoint = data_dir / "intrusion_detection_model.pth"
    if retrain.exists() and checkpoint.exists() and retrain.stat().st_mtime > checkpoint.stat().st_mtime:
        return canonical, (
            f"[repro] WARNING: {retrain} is newer than {checkpoint.name}; "
            "you are evaluating a retrained checkpoint on the stale canonical "
            f"split. Use --test-data {retrain} to score the retrain on its own split."
        )
    return canonical, None


def host_split_with_fallback(df, key_col, train_frac, seed, label_col="Label"):
    """Host-disjoint split with a row-level fallback for classes absent from test.

    A pure host split can put every host of a rare class on one side, making
    recall unmeasurable. Single-row classes stay in train; both cases are reported.
    """
    hosts = list(df[key_col].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(hosts)
    cut = int(len(hosts) * train_frac)
    train_hosts, test_hosts = set(hosts[:cut]), set(hosts[cut:])
    tr = df[df[key_col].isin(train_hosts)]
    te = df[df[key_col].isin(test_hosts)]

    fallback_classes: list[str] = []
    single_row_classes: list[str] = []
    for label in df[label_col].unique():
        subset = df[df[label_col] == label]
        if label in te[label_col].values:
            continue
        if len(subset) < 2:
            single_row_classes.append(str(label))
            continue
        # Not necessarily host-disjoint: that is the point of the fallback.
        cls_tr, cls_te = train_test_split(
            subset, test_size=round(1.0 - train_frac, 4), random_state=seed
        )
        tr = pd.concat([tr[tr[label_col] != label], cls_tr])
        te = pd.concat([te, cls_te])
        fallback_classes.append(str(label))

    info = {
        "key": key_col,
        "train_hosts": len(train_hosts),
        "test_hosts": len(test_hosts),
        "fallback_classes": fallback_classes,
        "single_row_classes": single_row_classes,
    }
    if fallback_classes:
        print(f"[repro] WARNING: row-level split fallback for {fallback_classes} "
              f"(too few {key_col} values for a host-disjoint holdout).")
    if single_row_classes:
        print(f"[repro] WARNING: single-row classes kept in train only: "
              f"{single_row_classes} (no holdout possible).")
    return tr.reset_index(drop=True), te.reset_index(drop=True), info


def host_split(df, key_col, train_frac, seed, label_col="Label"):
    """Two-value host split that keeps the older trainers' public signature."""
    tr, te, _ = host_split_with_fallback(
        df, key_col, train_frac, seed, label_col=label_col
    )
    return tr, te
