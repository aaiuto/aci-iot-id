"""Inference on simulated CSV, recorded pcap, or live-captured ACI-IoT flows.

Reassembled flows use the dataset's units (IAT in microseconds); columns a raw
capture cannot reproduce are neutralized on the pcap/live path only.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Datasets"
# Deployed trained artifacts + embedded KG + committed test inputs live in
# top-level artifacts/ (tracked in git, baked into the Docker image).
ARTIFACTS = ROOT / "artifacts"

# Both roots must be importable so model and rag_system resolve.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rag_system"))

from model import (SimpleNN, derive_src_port_range, bucket_src_port,
                     SRC_PORT_RANGE_COL)  # noqa: E402
sys.path.insert(0, str(ROOT / "data_prep"))
from cnn_model import CNNMLP  # noqa: E402
from payload_features import (  # noqa: E402
    FLOW_PAYLOAD_COLS,
    aggregate_flow_payload_features,
    extract_payload_features,
)

# Bookkeeping columns dropped by training before feature selection.
DROP_COLS = ["Flow ID", "Timestamp", "Connection Type"]
IP_COLS = ["Src IP", "Dst IP"]
CAT_COLS = ["Src Port", "Dst Port", "Protocol"]
LABEL_COL = "Label"

FLOW_TIMEOUT_S = 60.0   # idle gap that ends a 5-tuple flow
IDLE_GAP_S = 0.1        # tstat convention: a >=100 ms inter-arrival gap is "idle"
MAX_FLOW_PKS = 5000     # packet cap per flow before force-closing
#: High-water mark on open 5-tuples: a pooled flood creates millions of flows
#: and would OOM. The bound is far above normal traffic; 0/None restores
#: unbounded behavior.
DEFAULT_MAX_OPEN_FLOWS = 250_000
DEFAULT_BATCH = 250     # inference chunk size for the pcap source
LIVE_BATCH = 1          # live source: one inference per closed flow
FULL_SWEEP_BATCH = 4096  # for large CSV sweeps

# Columns a raw capture cannot reproduce; predict_chunk replaces them with the
# scaler's training mean (z=0). CSV values are already in-distribution.
PCAP_NEUTRAL_COLS = ["Idle Mean", "Idle Std", "Idle Max", "Idle Min",
                     "Subflow Fwd Packets", "Subflow Fwd Bytes",
                     "Subflow Bwd Packets", "Subflow Bwd Bytes"]
PCAP_CLIP_Z = 10.0  # bound scaled features to +/-10 sigma on the pcap path only
#: Cap on persisted raw payload bytes per flow (temporal order). The CNN
#: branches consume at most 1024 bytes (seq_len); flows truncated here
#: keep their first 1024 bytes across both directions.
PAYLOAD_BYTES_MAX = 1024


def _pcap_neutral_clip(args):
    """Return (neutral_cols, clip_z) for a model set on the reassembled-flow path.

    Scapy was trained on real idle stats, so it needs no mean imputation;
    other models neutralize the uncomputable columns.
    """
    if getattr(args, "model_set", None) == "scapy":
        return SCAPY_NEUTRAL_COLS, SCAPY_CLIP_Z
    return PCAP_NEUTRAL_COLS, PCAP_CLIP_Z

# Scapy is trained on real idle stats + zero subflow placeholders, so it needs
# no mean imputation; scaled features still use the training clip.
SCAPY_BASELINE_MODEL_DIR = DATA / "real-data-idle" / "scapy_full_allw"
# The CLI defaults to these deployed artifacts; SCAPY_BASELINE_MODEL_DIR remains for baseline evaluation.
# 44-feature promotion (user-approved): gate44 (scapy_cnn_v44_relabel, seed 42,
# content-relabeled vuln_synth_train, Flow Duration removed so the Dictionary
# Attack relabeling gate no longer uses a model input). Rollback = flip this
# back to ARTIFACTS / "scapy_cnn_v3_relabel" (45-feature Arm A).
SCAPY_MODEL_DIR = ARTIFACTS / "scapy_cnn_v44_relabel"
MIRROR_MODEL = ARTIFACTS / "flow_model" / "window_pcap_model_dst_cnn_v2.pth"
ROUTING_CONFIG = ARTIFACTS / "flow_model" / "routing.json"
SCAPY_NEUTRAL_COLS: list = []   # scapy: nothing to mean-impute
SCAPY_CLIP_Z = 10.0             # matches the training clip (-10, 10)

# Raw softmax is near-saturated, so temperatures scale the logits to make the
# RAG confidence gate discriminative; scaling can only lower confidence.
CALIBRATOR_PATH = ARTIFACTS / "flow_model" / "calibrator.pkl"
# Last-resort uniform temperature when a scapy artifact dir has no fitted
# calibrator; the real per-class fit is stored beside the artifacts.
SCAPY_FALLBACK_TEMP = 8.0
# Capture-level ARP detector gate (fit_arp_gate.py; train-split pcaps only).
# Used by the GUI shadow mode to replicate the evaluated ARP override.
ARP_GATE_PATH = ARTIFACTS / "arp_gate.pkl"
ARP_GATE_THRESHOLD = 0.5  # fixed as evaluated; never tune in the live path


def load_arp_gate(path=None):
    """Load the persisted ARP detector gate pipeline, or None if absent."""
    p = Path(path) if path else ARP_GATE_PATH
    if not p.exists():
        return None
    try:
        import joblib
        return joblib.load(p)
    except Exception as exc:  # corrupt gate must never take the console down
        print(f"[arp_gate] unreadable at {p}: {exc}; ARP override disabled")
        return None


def _scapy_layout(model_set_dir):
    """Resolve the scapy artifact directory, with a helpful error if absent."""
    p = Path(model_set_dir)
    if not (p / "layout.pkl").exists():
        raise SystemExit(
            f"No scapy model at {p}. Rebuild it with:\n"
            "    python ablation/scapy_cnn_train.py --frag-root <fragments> --out-dir <dir>"
        )
    return p


def _shim_legacy_model_2():
    """Make pre-refactor pickled scapy models (module ``model_2``) loadable.

    The deployed artifact set was pickled when the repo's model module was
    ``model_2`` (now ``model``). The pickled ``SimpleNN`` references that stale
    module name, so unpickling fails with ``ModuleNotFoundError``. Aliasing the
    current module under the old name makes the deployed model load without
    re-saving or modifying any artifact.
    """
    import sys as _sys
    import model as _model
    _sys.modules.setdefault("model_2", _model)


def is_cnn_scapy_dir(dir) -> bool:
    """True when the artifact dir holds a CNN scapy model (not a pickled SimpleNN)."""
    return (Path(dir) / "cnn_config.json").exists()


def is_cnn_model(model) -> bool:
    """True when ``model`` is a CNNMLP (payload-aware scapy model)."""
    return isinstance(model, CNNMLP)


def is_cnn_mirror(model) -> bool:
    """True when ``model`` is a CNN window mirror (payload-aware)."""
    from data_prep.window_mirror_cnn import CNNWindowRNNMirror
    return isinstance(model, CNNWindowRNNMirror)


def load_cnn_scapy_artifacts(dir) -> dict:
    """Load a CNN scapy artifact directory (CNNMLP + tabular profile).

    Same artifact layout as the plain scapy set, plus ``cnn_config.json``; the
    model is a torch state_dict rather than a pickled model.
    """
    import json
    dir = Path(dir)
    with open(dir / "cnn_config.json") as fh:
        cnn_config = json.load(fh)
    scaler = joblib.load(dir / "scaler.pkl")
    layout = joblib.load(dir / "layout.pkl")
    model = CNNMLP(
        num_numeric_features=int(cnn_config["num_numeric_features"]),
        num_classes=int(cnn_config["num_classes"]),
        vocab_sizes={k: int(v) for k, v in cnn_config["vocab_sizes"].items()},
        embedding_dims={k: int(v) for k, v in cnn_config["embedding_dims"].items()},
        cnn_embedding_dim=int(cnn_config["cnn_embedding_dim"]),
        cnn_input_len=int(cnn_config["cnn_input_len"]),
        cnn_channels=[int(x) for x in cnn_config["cnn_channels"]],
        cnn_kernel_sizes=[int(x) for x in cnn_config["cnn_kernel_sizes"]],
        cnn_strides=[int(x) for x in cnn_config["cnn_strides"]],
        hidden_layers=[int(x) for x in cnn_config["hidden_layers"]],
        dropout_p=float(cnn_config.get("dropout", 0.0)),
    )
    try:
        model.load_state_dict(torch.load(dir / "model.pth", map_location="cpu",
                                         weights_only=True))
    except Exception as exc:
        raise RuntimeError(f"could not load the CNN scapy model {dir/'model.pth'}: {exc}") from exc
    model.eval()
    classes = list(layout["classes"])
    label_mapping = {i: c for i, c in enumerate(classes)}
    return dict(model=model, label_mapping=label_mapping, scaler=scaler,
                vocab_sizes={k: int(v) for k, v in cnn_config["vocab_sizes"].items()},
                cat_cols=list(cnn_config["cat_cols"]),
                numeric_cols=list(cnn_config["numeric_cols"]),
                labels=classes,
                cnn_input_len=int(cnn_config["cnn_input_len"]),
                cnn_dir=str(dir))


def load_scapy_artifacts(args):
    """Load scapy artifacts and return the same 6-tuple as the tshark loader.

    Scapy keeps layout/cat-mappings/scaler/model in one directory, so callers
    stay model-agnostic; numeric columns come from the scaler's fitted names.
    CNN artifact dirs (``cnn_config.json`` present) load as CNNMLP; the caller
    is then responsible for feeding raw payload bytes via the ``_payload_bytes``
    column.
    """
    _shim_legacy_model_2()
    d = _scapy_layout(getattr(args, "scapy_model_dir", None) or SCAPY_MODEL_DIR)
    if is_cnn_scapy_dir(d):
        arts = load_cnn_scapy_artifacts(d)
        return (arts["model"], arts["label_mapping"], arts["scaler"],
                arts["vocab_sizes"], arts["cat_cols"], arts["numeric_cols"])
    layout = joblib.load(d / "layout.pkl")
    cat_cols = list(layout["cat_cols"])
    scaler = joblib.load(d / "scaler.pkl")
    vocab_sizes = {k: int(v) for k, v in layout["vocab_sizes"].items()}
    # code -> class name; predict_chunk indexes by prediction code.
    label_mapping = {i: c for i, c in enumerate(layout["classes"])}
    numeric_cols = [c for c in scaler.feature_names_in_
                    if c not in cat_cols and c not in IP_COLS and c != LABEL_COL]
    fitted = list(scaler.feature_names_in_)
    if sorted(fitted) != sorted(numeric_cols):
        missing = [c for c in fitted if c not in numeric_cols]
        extra = [c for c in numeric_cols if c not in fitted]
        raise ValueError(
            f"scapy scaler/profile mismatch: {len(missing)} fitted feature(s) missing "
            f"{missing[:5]}; {len(extra)} extra {extra[:5]}. The saved scapy_full_allw "
            "scaler does not match this pipeline - regenerate the baseline scaler."
        )
    # Scapy's model.pth is a pickled model, not a state_dict.
    try:
        model = joblib.load(d / "model.pth")
    except Exception as exc:
        raise RuntimeError(f"could not load the scapy model {d/'model.pth'}: {exc}") from exc
    model.eval()
    return model, label_mapping, scaler, vocab_sizes, cat_cols, numeric_cols


def load_expanded_artifacts(args):
    """Load the expanded model set (tshark features + 13 payload features).

    It shares the tshark taxonomy; ``args.expanded_model_dir`` keeps retrained
    artifacts separate from the deployed files.
    """
    root = Path(getattr(args, "expanded_model_dir", None) or DATA)
    label_mapping = joblib.load(root / "label_mapping_expanded.pkl")
    scaler = joblib.load(root / "scaler_expanded.pkl")
    vocab_sizes = joblib.load(root / "vocab_sizes_expanded.pkl")
    cat_mappings = joblib.load(root / "category_mapping_expanded.pkl")

    cat_cols = list(CAT_COLS)
    numeric_cols = [c for c in scaler.feature_names_in_
                    if c not in cat_cols and c not in IP_COLS and c != LABEL_COL]
    fitted = list(scaler.feature_names_in_)
    if sorted(fitted) != sorted(numeric_cols):
        missing = [c for c in fitted if c not in numeric_cols]
        extra = [c for c in numeric_cols if c not in fitted]
        raise ValueError(
            f"expanded scaler/profile mismatch: {len(missing)} fitted feature(s) missing "
            f"{missing[:5]}; {len(extra)} extra {extra[:5]}. "
            "Re-run data_prep/train_expanded.py to regenerate a consistent artifact set."
        )
    embedding_dims = {col: min(50, (size + 1) // 2) for col, size in vocab_sizes.items()}

    model = SimpleNN(
        num_numeric_features=len(numeric_cols),
        num_classes=len(label_mapping),
        vocab_sizes=vocab_sizes,
        embedding_dims=embedding_dims,
    )
    try:
        model.load_state_dict(torch.load(root / "intrusion_detection_model_expanded.pth",
                                         map_location="cpu"))
    except RuntimeError as exc:
        raise RuntimeError(
            f"the expanded model does not match its artifact set "
            f"({len(numeric_cols)} numeric features, {len(label_mapping)} classes, "
            f"vocab {vocab_sizes}). Re-run data_prep/train_expanded.py."
        ) from exc
    model.eval()
    return model, label_mapping, scaler, vocab_sizes, cat_cols, numeric_cols


def load_model_artifacts(args):
    """Load the model set named by ``args.model_set`` (tshark/scapy/expanded).

    ``main`` resolves the auto choice from the source before calling this.
    """
    if getattr(args, "model_set", None) == "scapy":
        return load_scapy_artifacts(args)
    if getattr(args, "model_set", None) == "expanded":
        return load_expanded_artifacts(args)
    label_mapping = joblib.load(args.label_mapping)
    scaler = joblib.load(args.scaler)
    vocab_sizes = joblib.load(args.vocab)

    cat_cols = list(CAT_COLS)
    # Derive numeric columns with training's exclusion rule so scaler feature-name
    # validation passes; mismatched artifacts fail loudly here.
    numeric_cols = [c for c in scaler.feature_names_in_
                    if c not in cat_cols and c not in IP_COLS and c != LABEL_COL]
    fitted = list(scaler.feature_names_in_)
    if sorted(fitted) != sorted(numeric_cols):
        missing = [c for c in fitted if c not in numeric_cols]
        extra = [c for c in numeric_cols if c not in fitted]
        raise ValueError(
            f"scaler profile mismatch: {len(missing)} fitted feature(s) missing from "
            f"numeric_cols {missing[:5]}; {len(extra)} extra {extra[:5]}. "
            "The saved scaler.pkl does not match the current model layout -- "
            "re-run train_model.py to regenerate a consistent artifact set."
        )
    embedding_dims = {col: min(50, (size + 1) // 2) for col, size in vocab_sizes.items()}

    model = SimpleNN(
        num_numeric_features=len(numeric_cols),
        num_classes=len(label_mapping),
        vocab_sizes=vocab_sizes,
        embedding_dims=embedding_dims,
    )
    try:
        model.load_state_dict(torch.load(args.model, map_location="cpu"))
    except RuntimeError as exc:
        raise RuntimeError(
            f"the saved model ({args.model}) does not match the artifact set it is "
            f"being loaded with ({len(numeric_cols)} numeric features, "
            f"{len(label_mapping)} classes, vocab {vocab_sizes}). "
            f"Each model .pth is only compatible with the scaler/vocab/label-mapping "
            f"saved by the SAME training run — e.g. the main "
            f"intrusion_detection_model.pth requires scaler.pkl + vocab_sizes.pkl + "
            f"label_mapping.pkl. (The Datasets/*_pcap files are a separate, earlier "
            f"5-class capture model and do NOT load into the main 10-class model.)"
        ) from exc
    model.eval()
    return model, label_mapping, scaler, vocab_sizes, cat_cols, numeric_cols


def load_calibrator():
    """Load the optional temperature calibrator, or None (raw softmax)."""
    if not CALIBRATOR_PATH.exists():
        return None
    try:
        return joblib.load(CALIBRATOR_PATH)
    except Exception as exc:  # corrupt/old-shape file: fall back to raw
        print(f"(calibrator at {CALIBRATOR_PATH} unreadable: {exc}; using raw confidence)")
        return None


def load_scapy_calibrator(scapy_model_dir=None):
    """Load the scapy calibrator beside the scapy artifacts, or a uniform-T fallback.

    It is separate from the tshark calibrator (different classes and ordering).
    A per-class isotonic fit (calibrator_isotonic.pkl, written by
    fit_honest_isotonic.py) is preferred over the per-class Platt fit
    (calibrator_platt.pkl), which is preferred over the deployed temperature
    fit (calibrator.pkl) when present; the temperature fit is the rollback.
    """
    directory = Path(scapy_model_dir) if scapy_model_dir else SCAPY_MODEL_DIR
    isotonic_path = directory / "calibrator_isotonic.pkl"
    if isotonic_path.exists():
        try:
            cal = joblib.load(isotonic_path)
            if (isinstance(cal, dict) and cal.get("type") == "isotonic"
                    and cal.get("isotonic_classes")):
                return cal
        except Exception as exc:  # corrupt/old-shape file: fall through
            print(f"(scapy isotonic calibrator at {isotonic_path} unreadable: {exc}; "
                  "falling back to the Platt fit)")
    platt_path = directory / "calibrator_platt.pkl"
    if platt_path.exists():
        try:
            cal = joblib.load(platt_path)
            if (isinstance(cal, dict) and cal.get("type") == "platt"
                    and cal.get("platt_classes")):
                return cal
        except Exception as exc:  # corrupt/old-shape file: fall through
            print(f"(scapy Platt calibrator at {platt_path} unreadable: {exc}; "
                  "falling back to the temperature fit)")
    path = directory / "calibrator.pkl"
    if path.exists():
        try:
            cal = joblib.load(path)
            if (isinstance(cal, dict) and cal.get("temperature") is not None
                    and cal.get("temperatures")):
                return cal
        except Exception as exc:  # corrupt/old-shape file: use the fallback
            print(f"(scapy calibrator at {path} unreadable: {exc}; "
                  "using uniform T=8 fallback)")
    return {"type": "temperature", "temperature": SCAPY_FALLBACK_TEMP}


def scalar_from_per_class(temperatures):
    """Geometric mean of per-class temperatures, used to reset the GUI slider.

    Duplicated here so the GUI can call it via ``RLF`` without importing the fit script.
    """
    import math
    t = np.asarray(temperatures, dtype=np.float64).ravel()
    t = np.clip(t, 1e-6, None)
    if t.size == 0:
        return 1.0
    return float(math.exp(np.mean(np.log(t))))


def detect_coded_inputs(df, cat_cols, cat_mappings):
    """Detect whether categorical columns already hold deployed embedding codes.

    ``Datasets/test_data.csv`` stores Src Port/Dst Port/Protocol as training-time
    codes, while reassembled pcap/live frames carry raw ports and protocol
    numbers. Feeding coded values through ``category_mapping.pkl`` double-encodes
    them (accuracy collapses from ~97% to ~25%), so callers must probe the file
    before calling :func:`predict_chunk`. A low hit rate against the raw->code
    map keys means the values are already codes. Mirrors the heuristic in
    ``rag_system/run_inference_with_rag.py``.

    Returns True for codes (pass straight to the embeddings), False for raw
    values (map via ``cat_mappings`` inside :func:`predict_chunk`).
    """
    if cat_mappings is None:
        # No raw->code map exists, so the values must already be codes.
        return True
    cols = [c for c in cat_cols if c in df.columns and c in cat_mappings]
    if not cols:
        return False
    probe = df[cols].head(2000)
    total = len(probe) * len(cols)
    if total == 0:
        return False
    hits = 0
    for col in cols:
        hits += int(probe[col].isin(set(cat_mappings[col])).sum())
    return (hits / total) < 0.5


def apply_platt_calibrator(logits, platt, labels):
    """Per-class Platt probabilities: sigmoid(a*z_c + b), renormalized.

    Classes without fitted params fall back to the raw softmax. Returns a
    (n, C) float32 tensor of probabilities (already renormalized to sum 1).
    """
    z = logits.detach().cpu().numpy().astype(np.float64)
    raw = torch.softmax(logits, dim=1).cpu().numpy().astype(np.float64)
    p = np.zeros_like(z)
    for c, name in enumerate(labels):
        params = platt.get(name) if platt else None
        if params is not None:
            a, b = params
            p[:, c] = 1.0 / (1.0 + np.exp(-(a * z[:, c] + b)))
        else:
            p[:, c] = raw[:, c]
    p = np.clip(p, 1e-6, None)
    p = p / p.sum(axis=1, keepdims=True)
    return torch.tensor(p, dtype=torch.float32, device=logits.device)


def apply_isotonic_calibrator(logits, isotonic, labels):
    """Per-class isotonic probabilities, renormalized.

    Classes without fitted isotonic fits fall back to the raw softmax.
    Returns a (n, C) float32 tensor of probabilities (already renormalized).
    """
    z = logits.detach().cpu().numpy().astype(np.float64)
    raw = torch.softmax(logits, dim=1).cpu().numpy().astype(np.float64)
    p = np.zeros_like(z)
    for c, name in enumerate(labels):
        iso = isotonic.get(name) if isotonic else None
        if iso is not None:
            p[:, c] = iso.predict(z[:, c])
        else:
            p[:, c] = raw[:, c]
    p = np.clip(p, 1e-6, None)
    p = p / p.sum(axis=1, keepdims=True)
    return torch.tensor(p, dtype=torch.float32, device=logits.device)


def _cnn_payloads(keep, seq_len):
    """Stack per-row raw payload bytes into a (n, seq_len) uint8 tensor.

    Reads a ``_payload_bytes`` (bytes) or ``_payload`` (uint8 array) column;
    rows without payloads get zeros (the CNN sees an empty byte sequence).
    """
    n = len(keep)
    payloads = np.zeros((n, seq_len), dtype=np.uint8)
    col = None
    if "_payload_bytes" in keep.columns:
        col = keep["_payload_bytes"]
    elif "_payload" in keep.columns:
        col = keep["_payload"]
    if col is None:
        return payloads
    for i in range(n):
        v = col.iloc[i]
        if v is None:
            continue
        try:
            if isinstance(v, (bytes, bytearray)):
                arr = np.frombuffer(v, dtype=np.uint8).copy()
            else:
                arr = np.asarray(v)
                if arr.dtype != np.uint8:
                    arr = arr.astype(np.uint8)
        except (ValueError, TypeError):
            continue
        if len(arr) >= seq_len:
            payloads[i] = arr[:seq_len]
        else:
            payloads[i, :len(arr)] = arr
    return payloads


def _predict_chunk_cnn(df, model, label_mapping, scaler, cat_cols, numeric_cols,
                       enricher=None, quiet=False,
                       cat_mappings=None, coded_inputs=False,
                       neutral_cols=None, clip_z=0.0, calibrator=None,
                       kg_graph=None, stop_check=None):
    """Classify a chunk with a CNN scapy model (raw payload + tabular branch).

    Same preprocessing and return shape as ``predict_chunk``; the payload
    branch is fed per-row bytes from the ``_payload_bytes``/``_payload`` column.
    """
    seq_len = int(getattr(model.cnn, "input_len", 512))
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")
    df = df.replace([np.inf, -np.inf], np.nan)

    if SRC_PORT_RANGE_COL not in df.columns and not coded_inputs:
        df = derive_src_port_range(df)

    if neutral_cols:
        mean_by_name = dict(zip(scaler.feature_names_in_, scaler.mean_))
        for col in [c for c in neutral_cols if c in df.columns and c in mean_by_name]:
            df[col] = float(mean_by_name[col])

    for col in cat_cols:
        if col not in df.columns:
            df[col] = np.nan

    raw_cats = {col: df[col].copy() for col in cat_cols}

    oov_counts = {}
    if not coded_inputs:
        if cat_mappings is None:
            raise ValueError("cat_mappings is required to encode categorical columns "
                             "(or pass coded_inputs=True for pre-encoded files)")
        for col in cat_cols:
            mapped = df[col].map(cat_mappings[col])
            n_oov = int(mapped.isna().sum())
            oov_counts[col] = n_oov
            df[col] = mapped.fillna(0.0).astype(np.int64)

    missing_numeric = [c for c in numeric_cols if c not in df.columns]
    if missing_numeric:
        for c in missing_numeric:
            df[c] = 0.0

    keep = df.dropna(subset=numeric_cols + cat_cols)
    if keep.empty:
        return []

    fitted = [c for c in scaler.feature_names_in_ if c in numeric_cols]
    scaled = np.asarray(scaler.transform(keep[numeric_cols].rename(columns=dict(zip(numeric_cols, fitted)))), dtype=np.float64)
    if clip_z:
        scaled = np.clip(scaled, -clip_z, clip_z)
    numeric_x = torch.tensor(scaled, dtype=torch.float32)
    cat_idx = {c: torch.tensor(keep[c].to_numpy(dtype=np.int64), dtype=torch.long)
               for c in cat_cols}
    payload_t = torch.tensor(_cnn_payloads(keep, seq_len), dtype=torch.uint8)
    raw_keep = {c: raw_cats[c].loc[keep.index] for c in cat_cols}

    results = []
    with torch.no_grad():
        logits = model(numeric_x, cat_idx, payload_t)
        if calibrator is not None:
            if calibrator.get("type") == "platt":
                probs = apply_platt_calibrator(
                    logits, calibrator.get("platt_classes"), label_mapping)
                _cal_applied = True
            elif calibrator.get("type") == "isotonic":
                probs = apply_isotonic_calibrator(
                    logits, calibrator.get("isotonic_classes"), label_mapping)
                _cal_applied = True
            else:
                n_classes = len(label_mapping)
                fitted_cal = calibrator.get("temperatures")
                if fitted_cal is None or len(fitted_cal) != n_classes or np.ptp(fitted_cal) < 1e-9:
                    fitted_cal = None
                scalar = float(calibrator.get("temperature", 1.0) or 1.0)
                if scalar <= 1.0:
                    scalar = 1.0
                if fitted_cal is not None:
                    tvec = [float(t) * scalar for t in fitted_cal]
                else:
                    tvec = [scalar] * n_classes
                tvec = torch.tensor(tvec, dtype=torch.float32,
                                    device=logits.device).unsqueeze(0)
                tvec = torch.clamp(tvec, min=1e-6)
                logits = logits / tvec
                probs = torch.softmax(logits, dim=1)
                _cal_applied = True
        else:
            _cal_applied = False
            probs = torch.softmax(logits, dim=1)
        confs, preds = torch.max(probs, dim=1)
        confs = confs.numpy()
        preds = preds.numpy()

    names = [label_mapping[int(p)] for p in preds]
    src_ip_arr = keep["Src IP"].to_numpy() if "Src IP" in keep.columns else None
    dst_ip_arr = keep["Dst IP"].to_numpy() if "Dst IP" in keep.columns else None
    src_port_arr = raw_keep["Src Port"].to_numpy() if "Src Port" in raw_keep else None
    dst_port_arr = raw_keep["Dst Port"].to_numpy() if "Dst Port" in raw_keep else None

    def _port(arr, j):
        if coded_inputs or arr is None:
            return None
        v = arr[j]
        return None if pd.isna(v) else int(v)

    for j in range(len(keep)):
        if stop_check is not None and stop_check():
            break
        name = names[j]
        conf = float(confs[j])

        rec = {
            "class": name,
            "conf": conf,
            "calibrated": _cal_applied,
            "src_ip": src_ip_arr[j] if src_ip_arr is not None else None,
            "dst_ip": dst_ip_arr[j] if dst_ip_arr is not None else None,
            "src_port": _port(src_port_arr, j),
            "dst_port": _port(dst_port_arr, j),
        }
        if enricher is not None:
            enriched = enricher.enrich_prediction(name, conf)
            if enriched["rag_triggered"]:
                rec["rag_status"] = f"RAG: {enriched['mapping_status']}"
                rec["context"] = enriched["enriched_context"]
            else:
                rec["rag_status"] = f"no RAG ({enriched['skip_reason']})"
                rec["context"] = None
        else:
            rec["rag_status"] = None
            rec["context"] = None

        if kg_graph is not None:
            kg = enricher.enrich_with_graph(name, kg_graph) if enricher is not None \
                else _kg_brief(kg_graph, name)
            if kg["kg_enabled"] and kg["enriched_context"]:
                rec["kg_status"] = kg["kg_status"]
                rec["kg_context"] = kg["enriched_context"]
            else:
                rec["kg_status"] = None
                rec["kg_context"] = None
        else:
            rec["kg_status"] = None
            rec["kg_context"] = None
        results.append(rec)

    if not quiet:
        for col, n in oov_counts.items():
            if n:
                print(f"  ({n} flow(s) with an unseen {col} value folded to the "
                      f"unseen token (code 0); kept, not dropped)")
        dropped = len(df) - len(keep)
        if dropped:
            print(f"  (dropped {dropped} flow(s) with missing/NaN features)")
    return results


def predict_chunk(df, model, label_mapping, scaler, cat_cols, numeric_cols,
                  enricher=None, quiet=False,
                  cat_mappings=None, coded_inputs=False,
                  neutral_cols=None, clip_z=0.0, calibrator=None,
                  kg_graph=None, stop_check=None):
    """Classify a chunk, returning one dict per kept row.

    Unknown categoricals map to code 0 (kept); uncomputable numeric rows are dropped.
    Pcap-only imputation/clipping and optional temperature scaling match training.
    """
    if isinstance(model, CNNMLP):
        return _predict_chunk_cnn(
            df, model, label_mapping, scaler, cat_cols, numeric_cols,
            enricher=enricher, quiet=quiet, cat_mappings=cat_mappings,
            coded_inputs=coded_inputs, neutral_cols=neutral_cols,
            clip_z=clip_z, calibrator=calibrator, kg_graph=kg_graph,
            stop_check=stop_check)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")
    df = df.replace([np.inf, -np.inf], np.nan)

    # Derive from raw Src Port before encoding collapses it; coded inputs lack
    # the raw port, so the missing-numeric fill supplies the bucket instead.
    if SRC_PORT_RANGE_COL not in df.columns and not coded_inputs:
        df = derive_src_port_range(df)

    if neutral_cols:
        mean_by_name = dict(zip(scaler.feature_names_in_, scaler.mean_))
        # Impute only fitted features; other placeholders are already in-range
        # and would raise a KeyError if imputed.
        for col in [c for c in neutral_cols if c in df.columns and c in mean_by_name]:
            df[col] = float(mean_by_name[col])  # z = 0: neither helps nor hurts

    for col in cat_cols:
        if col not in df.columns:
            df[col] = np.nan

    # Snapshot raw categoricals for the 5-tuple display before encoding.
    raw_cats = {col: df[col].copy() for col in cat_cols}

    oov_counts = {}
    if not coded_inputs:
        if cat_mappings is None:
            raise ValueError("cat_mappings is required to encode categorical columns "
                             "(or pass coded_inputs=True for pre-encoded files)")
        for col in cat_cols:
            mapped = df[col].map(cat_mappings[col])
            n_oov = int(mapped.isna().sum())  # live values outside the training vocab
            # Unknown values use code 0 (reserved unseen slot), keeping the flow;
            # astype avoids float 0.0 in an int64 column, which breaks embedding lookup.
            oov_counts[col] = n_oov
            df[col] = mapped.fillna(0.0).astype(np.int64)

    # Fill missing numeric columns with 0.0 (neutral after scaling) rather than
    # dropping rows.
    missing_numeric = [c for c in numeric_cols if c not in df.columns]
    if missing_numeric:
        for c in missing_numeric:
            df[c] = 0.0

    keep = df.dropna(subset=numeric_cols + cat_cols)
    if keep.empty:
        return []

    # Pass a DataFrame with the fitted column names so scikit-learn's feature-name
    # check passes (transform still returns an ndarray).
    fitted = [c for c in scaler.feature_names_in_ if c in numeric_cols]
    scaled = np.asarray(scaler.transform(keep[numeric_cols].rename(columns=dict(zip(numeric_cols, fitted)))), dtype=np.float64)
    if clip_z:
        scaled = np.clip(scaled, -clip_z, clip_z)
    numeric_x = torch.tensor(scaled, dtype=torch.float32)
    cat_idx = {c: torch.tensor(keep[c].to_numpy(dtype=np.int64), dtype=torch.long)
               for c in cat_cols}
    raw_keep = {c: raw_cats[c].loc[keep.index] for c in cat_cols}

    results = []
    with torch.no_grad():
        logits = model(numeric_x, cat_idx)
        if calibrator is not None:
            # Always route temperature through the vector path: a non-uniform
            # fitted vector is scaled by the slider base, while an all-equal or
            # missing vector falls back to the legacy scalar (no double scaling).
            n_classes = len(label_mapping)
            fitted = calibrator.get("temperatures")
            if fitted is None or len(fitted) != n_classes or np.ptp(fitted) < 1e-9:
                fitted = None
            scalar = float(calibrator.get("temperature", 1.0) or 1.0)
            if scalar <= 1.0:
                scalar = 1.0  # treat a missing/<=0 scalar as the identity (raw)
            if fitted is not None:
                tvec = [float(t) * scalar for t in fitted]
            else:
                tvec = [scalar] * n_classes
            tvec = torch.tensor(tvec, dtype=torch.float32,
                                device=logits.device).unsqueeze(0)
            tvec = torch.clamp(tvec, min=1e-6)
            logits = logits / tvec
            _cal_applied = True
        else:
            _cal_applied = False
        probs = torch.softmax(logits, dim=1)
        confs, preds = torch.max(probs, dim=1)
        confs = confs.numpy()
        preds = preds.numpy()

    # Hoist per-row scalars out of the loop: label names, IP/port columns and
    # the port parser are all positionally indexed, so pre-extract them once.
    names = [label_mapping[int(p)] for p in preds]
    src_ip_arr = keep["Src IP"].to_numpy() if "Src IP" in keep.columns else None
    dst_ip_arr = keep["Dst IP"].to_numpy() if "Dst IP" in keep.columns else None
    src_port_arr = raw_keep["Src Port"].to_numpy() if "Src Port" in raw_keep else None
    dst_port_arr = raw_keep["Dst Port"].to_numpy() if "Dst Port" in raw_keep else None

    def _port(arr, j):
        if coded_inputs or arr is None:  # the file holds codes, not real ports
            return None
        v = arr[j]
        return None if pd.isna(v) else int(v)

    for j in range(len(keep)):
        if stop_check is not None and stop_check():
            break  # caller (GUI) signalled stop; return results gathered so far
        name = names[j]
        conf = float(confs[j])

        rec = {
            "class": name,
            "conf": conf,
            "calibrated": _cal_applied,
            "src_ip": src_ip_arr[j] if src_ip_arr is not None else None,
            "dst_ip": dst_ip_arr[j] if dst_ip_arr is not None else None,
            "src_port": _port(src_port_arr, j),
            "dst_port": _port(dst_port_arr, j),
        }
        if enricher is not None:
            enriched = enricher.enrich_prediction(name, conf)
            if enriched["rag_triggered"]:
                rec["rag_status"] = f"RAG: {enriched['mapping_status']}"
                rec["context"] = enriched["enriched_context"]
            else:
                rec["rag_status"] = f"no RAG ({enriched['skip_reason']})"
                rec["context"] = None
        else:
            rec["rag_status"] = None
            rec["context"] = None

        if kg_graph is not None:
            kg = enricher.enrich_with_graph(name, kg_graph) if enricher is not None \
                else _kg_brief(kg_graph, name)
            if kg["kg_enabled"] and kg["enriched_context"]:
                rec["kg_status"] = kg["kg_status"]
                rec["kg_context"] = kg["enriched_context"]
            else:
                rec["kg_status"] = None
                rec["kg_context"] = None
        else:
            rec["kg_status"] = None
            rec["kg_context"] = None
        results.append(rec)

    if not quiet:
        for col, n in oov_counts.items():
            if n:
                print(f"  ({n} flow(s) with an unseen {col} value folded to the "
                      f"unseen token (code 0); kept, not dropped)")
        dropped = len(df) - len(keep)
        if dropped:
            print(f"  (dropped {dropped} flow(s) with missing/NaN features)")
    return results


def print_flow(i, rec, timestamp=None):
    when = f"  t={timestamp}" if timestamp is not None else ""
    flow = ""
    if rec["src_ip"] is not None:
        def _port(p):
            return f":{int(p)}" if p is not None else ""
        flow = f"  {rec['src_ip']}{_port(rec['src_port'])} -> {rec['dst_ip']}{_port(rec['dst_port'])}"
    status = f"   {rec['rag_status']}" if rec["rag_status"] else ""
    # Calibrated confidences need 4 decimals to be distinguishable; raw doesn't.
    nd = 4 if rec.get("calibrated") else 2
    print(f"[{i}] {rec['class']:<22} conf {rec['conf']:.{nd}f}{status}{when}")
    if flow:
        print(f"    {flow}")
    if rec.get("context"):
        for line in rec["context"].splitlines():
            print(f"    {line}" if line else "")
    if rec.get("kg_context"):
        for line in rec["kg_context"].splitlines():
            print(f"    {line}" if line else "")
    print()


def run_csv(path, args, model, label_mapping, scaler, cat_mappings, cat_cols,
            numeric_cols, enricher, kg_graph=None):
    """Stream an ACI-IoT-shaped CSV in chunks; infer on each."""
    # Probe once before chunking: the canonical eval CSV stores embedding codes,
    # so mapping them again through category_mapping.pkl corrupts every score.
    # --coded-inputs still forces pass-through when explicitly requested.
    coded_inputs = bool(getattr(args, "coded_inputs", False))
    if not coded_inputs:
        try:
            probe = pd.read_csv(path, nrows=2000)
            coded_inputs = detect_coded_inputs(probe, cat_cols, cat_mappings)
        except Exception:  # unreadable/odd CSV: keep the documented default
            coded_inputs = False
    batch = args.batch
    seen = 0
    chunk_i = 0
    kg_records = []  # accumulate across chunks so sessions span the whole run
    for chunk in pd.read_csv(path, chunksize=batch):
        if chunk.empty:
            continue
        got = len(chunk)
        if args.num_flows and seen + got > args.num_flows:
            chunk = chunk.iloc[: args.num_flows - seen]
        results = predict_chunk(chunk, model, label_mapping, scaler,
                                cat_cols, numeric_cols,
                                enricher=enricher,
                                quiet=True, cat_mappings=cat_mappings,
                                coded_inputs=coded_inputs,
                                calibrator=args.calibrator,
                                kg_graph=kg_graph)
        for rec in results:
            seen += 1
            print_flow(seen, rec)
            if args.num_flows and seen >= args.num_flows:
                break
        if kg_graph is not None:
            recs = _kg_flow_records(results)
            kg_records.extend(recs)
            kg_graph.ingest_flows(recs)
        chunk_i += 1
        if args.num_flows and seen >= args.num_flows:
            break
    print(f"Done: {seen} flow(s) from {path} ({chunk_i} chunk(s)).")
    if kg_graph is not None:
        if args.sessions:
            _print_sessions(kg_graph, kg_records, args)
        _print_situation(kg_graph)


def make_enricher(args):
    """Build the RAG enricher, or None for --no-rag."""
    if not args.rag:
        return None
    try:
        from embedding_generator import EmbeddingGenerator
        from rag_integration import RAGIntegrator
    except ImportError as exc:
        print(f"RAG components unavailable ({exc}); continuing with --no-rag.")
        return None
    gen = EmbeddingGenerator(db_path=str(DATA / "rag_data" / "vector_store"))
    return RAGIntegrator(gen)


def _kg_brief(graph, predicted_class):
    """Minimal KG brief with the same graceful-miss contract as the RAG path."""
    if predicted_class.lower() == "benign":
        return {"kg_enabled": False, "enriched_context": None, "kg_status": "benign"}
    try:
        brief = graph.class_brief(predicted_class)
    except Exception:
        return {"kg_enabled": False, "enriched_context": None,
                "kg_status": "KG query error"}
    if not brief or not brief.get("found"):
        return {"kg_enabled": False, "enriched_context": None,
                "kg_status": "no KG profile"}
    parts = [f"KG ({brief.get('dataset', '')} {brief.get('label', predicted_class)!r}):", ""]
    if brief["tactics"]:
        parts.append("  tactics: " + ", ".join(t["tactic"] for t in brief["tactics"][:5]))
    if brief["shared_classes"]:
        parts.append("  shared classes: " + ", ".join(
            f"{c['other_label']} ({c['other_dataset']})" for c in brief["shared_classes"][:5]))
    if brief["kev"]:
        parts.append("  KEV: " + ", ".join(k["cve"] for k in brief["kev"][:5]))
    if len(parts) == 2:
        return {"kg_enabled": False, "enriched_context": None,
                "kg_status": "in KG, nothing to add"}
    return {"kg_enabled": True, "enriched_context": "\n".join(parts), "kg_status": "graphed"}


def _kg_flow_records(results):
    """Shape ``predict_chunk`` results into rows for ``ingest_flows``."""
    import uuid as _uuid
    flows = []
    for i, r in enumerate(results):
        if not (r.get("src_ip") and r.get("dst_ip")):
            continue
        # Prefer the routed final verdict so KG rows agree with the ATTACKS
        # counter.
        flows.append({
            "flow_id": str(_uuid.uuid4()),
            "src_ip": r.get("src_ip"), "dst_ip": r.get("dst_ip"),
            "src_port": int(r.get("src_port") or 0),
            "dst_port": int(r.get("dst_port") or 0),
            "label": r.get("final_class") or r.get("class", ""),
            "confidence": float(r.get("final_conf", r.get("conf", 0.0))),
            "ts": int(time.time()),
        })
    return flows


def _print_situation(graph, window_s=3600):
    """Print a best-effort tactic/target report over a trailing window."""
    try:
        since = int(time.time()) - window_s
        rows = graph.tactic_report(since, attack_only=True)
        print(f"\n=== Knowledge-graph situation (attacks, last {window_s // 60}m) ===")
        if not rows:
            print("  no attack tactics active in the window.")
        for r in rows:
            sample = ", ".join(r.get("sample_hosts", [])[:3])
            print(f"  {r['tactic']:<24} hosts={r.get('hosts')} flows={r.get('flows')}")
            if sample:
                print(f"      targeted: {sample}")
        targeted = graph.targeted_report(since, limit=5)
        if targeted:
            print("  top targeted hosts:")
            for r in targeted:
                print(f"    {r['host']}  ({r['subnet']})  {r['flows']} flows")
    except Exception as e:  # noqa: BLE001 - the report is a bonus, never fatal
        print(f"  (KG situational report unavailable: {e})")


def _print_sessions(graph, kg_records, args, top=5):
    """Write session paths to the KG and report playbooks/novel TTPs; failures are silent."""
    try:
        sessions = graph.ingest_sessions(
            kg_records,
            confidence_floor=args.session_confidence,
            group_key=args.session_group)
        print(f"\n=== Session paths (Feature 2) ===")
        print(f"  {len(sessions)} session(s) written (group={args.session_group}, "
              f"steps=attack flows with confidence >= {args.session_confidence}).")
        playbooks = graph.recurring_playbooks(limit=top)
        if playbooks:
            print(f"  top {len(playbooks)} recurring playbooks:")
            for r in playbooks:
                path = r.get("path") or []
                print(f"    {' -> '.join(path)}   ({r.get('sessions')} session(s))")
        else:
            print("  no multi-step playbooks yet (need >=3 attack steps per session).")
        # Novel-TTP: a session whose ordered class shape no other session shares.
        flagged = 0
        for s in sessions:
            res = graph.novel_ttp(s["id"])
            if res.get("novel") and len(res.get("path") or []) >= 1:
                flagged += 1
                if flagged <= top:
                    print(f"    novel TTP (src {s.get('src_ip')}): "
                          f"{' -> '.join(res['path'])}")
        if flagged:
            print(f"  {flagged} novel-TTP session(s) (shape unique to that session).")
        else:
            print("  no novel-TTP sessions (every observed shape recurs).")
    except Exception as e:  # noqa: BLE001 - the session report is a bonus, never fatal
        print(f"  (KG session report unavailable: {e})")


class FlowReassembler:
    """Reassemble 5-tuples from packets and call ``on_flush`` with each closed flow.

    A file relies on later packets or :meth:`flush_all`; live capture also calls
    :meth:`flush_stale` so idle flows close without new packets.
    """

    def __init__(self, timeout_s=FLOW_TIMEOUT_S, max_pkts=MAX_FLOW_PKS,
                 on_flush=None, include_payload=False,
                 include_payload_bytes=False,
                 max_open_flows=DEFAULT_MAX_OPEN_FLOWS,
                 include_arp_context=False):
        from scapy.all import IP, TCP, UDP  # optional import: csv source needs none
        self._IP, self._TCP, self._UDP = IP, TCP, UDP
        self.timeout_s = timeout_s
        self.max_pkts = max_pkts
        self.on_flush = on_flush
        self.include_payload = include_payload
        self.include_payload_bytes = include_payload_bytes
        self.include_arp_context = include_arp_context
        # Trailing-60s ARP event window + global request-target history,
        # used only when include_arp_context is set.
        from collections import deque as _deque
        self._arp_win = _deque()
        self._arp_req_targets = set()
        # Bound open 5-tuples: a pooled flood would OOM. The mark is far above
        # normal traffic, so ordinary flows stay lossless; 0/None restores
        # unbounded behavior. Excess flows are force-flushed oldest-first.
        self.max_open_flows = (None if (max_open_flows is None or max_open_flows <= 0)
                               else max_open_flows)
        self.open_flows = {}
        self.last_t = None

    def _icmp_type_code(self, pkt):
        """Extract ICMP type and code from a packet, or (None, None)."""
        from scapy.all import ICMP
        icmp = pkt.getlayer(ICMP)
        if icmp is None:
            return None, None
        # Some ICMP sub-classes (e.g. ICMPv6) may not have .type/.code attrs.
        try:
            return int(icmp.type), int(icmp.code)
        except (AttributeError, ValueError):
            return None, None

    def _ckey(self, src, sport, dst, dport, proto):
        """Return an orientation-invariant flow key.

        Sorting endpoints merges replies into one flow; the initiator
        orientation is preserved separately by ``handle``.
        """
        e0 = (src, sport, proto)
        e1 = (dst, dport, proto)
        return (e0, e1) if e0 <= e1 else (e1, e0)

    def _flush(self, f):
        if f is None:
            return
        if any(d["pkts"] for d in f["dirs"].values()):
            row = aggregate_flow(f, include_payload=self.include_payload,
                                 include_payload_bytes=self.include_payload_bytes,
                                 arp=f.get("arp"))
            if row is not None and self.on_flush is not None:
                self.on_flush(row)

    def _arp_record(self, pkt, t):
        """Record one ARP packet into the trailing window; never makes a flow."""
        from scapy.all import ARP
        a = pkt.getlayer(ARP)
        if a is None:
            return
        try:
            hwtype, ptype, hlen, plen = int(a.hwtype), int(a.ptype), int(a.hwlen), int(a.plen)
        except (AttributeError, ValueError):
            return
        if hwtype != 1 or ptype != 0x0800 or hlen != 6 or plen != 4:
            return
        op = int(a.op)
        unsol = 0
        if op == 1:
            self._arp_req_targets.add(a.pdst)
        elif op == 2 and a.psrc not in self._arp_req_targets:
            unsol = 1
        self._arp_win.append((t, op, a.hwsrc, a.psrc, a.pdst, unsol))

    def _arp_snapshot(self, t, dst_ip):
        """Trailing-60s ARP context features relative to flow start t.

        Same semantics as the offline precomputer (arp_context.py): window
        (t-60, t]; unsolicited judged against all requests seen so far.
        """
        win = self._arp_win
        while win and win[0][0] <= t - 60.0:
            win.popleft()
        n_rep = n_unsol = 0
        ip_macs, mac_ips = {}, {}
        for _ts, op, hwsrc, psrc, _pdst, unsol in win:
            ip_macs.setdefault(psrc, set()).add(hwsrc)
            mac_ips.setdefault(hwsrc, set()).add(psrc)
            if op == 2:
                n_rep += 1
                n_unsol += unsol
        return {
            "arp_count_60": float(len(win)),
            "arp_unsolicited_ratio_60": (n_unsol / n_rep) if n_rep else 0.0,
            "arp_ip_mac_conflicts_60": float(sum(1 for v in ip_macs.values() if len(v) >= 2)),
            "arp_mac_ip_conflicts_60": float(sum(1 for v in mac_ips.values() if len(v) >= 2)),
            "arp_dst_mac_count_60": float(len(ip_macs.get(dst_ip, ()))),
        }

    def handle(self, pkt):
        """Fold one packet into its open flow, flushing it first if required."""
        if self.include_arp_context:
            self._arp_record(pkt, float(pkt.time))
        ip = pkt.getlayer(self._IP)
        if ip is None:
            return
        t = float(pkt.time)
        src, dst = ip.src, ip.dst
        if self.last_t is not None and t < self.last_t:  # clock hiccup: ignore
            return
        self.last_t = t

        proto = ip.proto
        sport = dport = None
        tcp = pkt.getlayer(self._TCP)
        if tcp is not None:
            proto, sport, dport = 6, int(tcp.sport), int(tcp.dport)
        else:
            udp = pkt.getlayer(self._UDP)
            if udp is not None:
                proto, sport, dport = 17, int(udp.sport), int(udp.dport)

        # ICMP has no ports; record type/code on the flow row instead.
        icmp_type, icmp_code = None, None
        if proto == 1 and not (tcp or udp):  # ICMP only: no TCP/UDP layer
            icmp_type, icmp_code = self._icmp_type_code(pkt)

        key = self._ckey(src, sport, dst, dport, proto)

        # Look up before popping so steady same-tuple packets keep accumulating.
        f = self.open_flows.get(key)
        if f is None or t - f["tlast"] > self.timeout_s or \
                sum(x["pkts"] for x in f["dirs"].values()) >= self.max_pkts:
            self.open_flows.pop(key, None)
            self._flush(f)
            def _dir(t):
                d = {"pkts": 0, "bytes": 0, "plen": [], "iat": [], "first": t, "last": t,
                     "hdr": 0, "flags": None, "seg_size": [], "init_win": None,
                     "payloads": []}
                if self.include_payload_bytes:
                    d["payload_times"] = []
                return d
            f = {"src": src, "dst": dst, "proto": proto, "sport": sport, "dport": dport,
                 "icmp_type": icmp_type, "icmp_code": icmp_code,  # ICMP fields (None for TCP/UDP)
                 "t0": t, "tlast": t,
                 "dirs": {1: _dir(t), 0: _dir(t)}}
            if self.include_arp_context:
                f["arp"] = self._arp_snapshot(t, dst)
            self.open_flows[key] = f

        # Direction: 1 = client->server (the flow's stored orientation).
        # Synthesized packets may lack ihl/len/dataofs; use IPv4/TCP defaults so
        # both wire and add_payload packets reassemble.
        ihl = ip.ihl if ip.ihl is not None else 5
        ip_len = ip.len if ip.len is not None else 0
        if tcp is not None and tcp.dataofs is not None:
            hdr = ihl * 4 + tcp.dataofs * 4
        else:
            hdr = ihl * 4 + (8 if tcp is not None else 0)
        plen = max(0, ip_len - hdr)
        fwd = (src, dst) == (f["src"], f["dst"])
        d = f["dirs"][1 if fwd else 0]
        d["pkts"] += 1
        d["bytes"] += plen
        d["plen"].append(plen)
        d["hdr"] += hdr
        if tcp is not None:
            if d["flags"] is None:
                d["flags"] = {"fin": 0, "syn": 0, "rst": 0, "psh": 0,
                               "ack": 0, "urg": 0, "cwr": 0, "ece": 0}
            if d["init_win"] is None:
                d["init_win"] = int(tcp.window)
            fl = d["flags"]
            if tcp.flags.F: fl["fin"] += 1
            if tcp.flags.S: fl["syn"] += 1
            if tcp.flags.R: fl["rst"] += 1
            if tcp.flags.P: fl["psh"] += 1
            if tcp.flags.A: fl["ack"] += 1
            if tcp.flags.U: fl["urg"] += 1
            if tcp.flags.E: fl["ece"] += 1
            if tcp.flags.C: fl["cwr"] += 1
            if plen > 0:
                d["seg_size"].append(plen)
        # Store the packet's payload bytes for both TCP and UDP: ip.len can be
        # stale/truncated in captured packets, so use scapy's actual payload
        # bytes. (UDP used to be unreachable from the TCP-only block below.)
        if tcp is not None:
            _pb = bytes(tcp.payload)
        elif udp is not None:
            _pb = bytes(udp.payload)
        else:
            _pb = b""
        if len(_pb) > 0:
            d["payloads"].append(_pb)
            if "payload_times" in d:
                d["payload_times"].append(t)
        if t > d["last"]:
            d["iat"].append(t - d["last"])
        d["first"] = min(d["first"], t)
        d["last"] = max(d["last"], t)
        f["tlast"] = t

        # Allow 2x the mark before evicting so each sort amortizes over ~mark
        # new flows.
        if self.max_open_flows is not None and \
                len(self.open_flows) > 2 * self.max_open_flows:
            self._evict_oldest(len(self.open_flows) - self.max_open_flows)

    def _evict_oldest(self, n):
        """Force-flush the ``n`` oldest flows (by ``t0``) when the mark is exceeded."""
        if n <= 0 or len(self.open_flows) <= n:
            # Flushing (almost) everything: just flush_all (cheaper than sort).
            self.flush_all()
            return
        oldest = sorted(self.open_flows.items(), key=lambda kv: kv[1]["t0"])[:n]
        for key, _ in oldest:
            self._flush(self.open_flows.pop(key, None))

    def flush_stale(self, now):
        """Close flows idle past the timeout; live capture calls this each sniff round."""
        for key in [k for k, f in self.open_flows.items()
                    if now - f["tlast"] > self.timeout_s]:
            self._flush(self.open_flows.pop(key))
    def flush_all(self):
        """Close everything still open (EOF / graceful shutdown)."""
        for f in self.open_flows.values():
            self._flush(f)
        self.open_flows.clear()


class ArpGateAccumulator:
    """Streaming counterpart of ``arp_gate.arp_features`` (whole-capture file).

    Observes scapy packets and maintains exactly the counters/sets the
    file-based reader computes, so ``features()`` returns the same 10-key
    dict for the window observed since the last ``reset()``. Thread-safe:
    the GUI producer taps packets while the consumer evaluates the gate.
    """

    def __init__(self):
        import threading
        from collections import Counter, defaultdict
        self._lock = threading.Lock()
        self._Counter = Counter
        self._defaultdict = defaultdict
        self.reset()

    def reset(self):
        with self._lock:
            self.req = self.rep = self.gratuitous = self.unsolicited = 0
            self.ip_to_macs = self._defaultdict(set)
            self.mac_to_ips = self._defaultdict(set)
            self.req_targets = set()
            self.sender_mac_counts = self._Counter()
            self.t_first = self.t_last = None

    def observe(self, pkt):
        """Fold one scapy packet into the window.

        The time window spans every packet (as in the file reader); only
        valid ARP packets contribute to the ARP counters.
        """
        try:
            t = float(pkt.time)
        except (AttributeError, TypeError, ValueError):
            return
        with self._lock:
            self.t_first = t if self.t_first is None else self.t_first
            self.t_last = t
        from scapy.all import ARP
        a = pkt.getlayer(ARP)
        if a is None:
            return
        try:
            if int(a.hwtype) != 1 or int(a.ptype) != 0x0800 or int(a.hwlen) != 6 or int(a.plen) != 4:
                return
            hwsrc, psrc, pdst, op = str(a.hwsrc), str(a.psrc), str(a.pdst), int(a.op)
        except (AttributeError, TypeError, ValueError):
            return
        with self._lock:
            self.sender_mac_counts[hwsrc] += 1
            self.ip_to_macs[psrc].add(hwsrc)
            self.mac_to_ips[hwsrc].add(psrc)
            if op == 1:
                self.req += 1
                self.req_targets.add(pdst)
            elif op == 2:
                self.rep += 1
                if psrc == pdst:
                    self.gratuitous += 1
                if psrc not in self.req_targets:
                    self.unsolicited += 1

    def features(self):
        """Same 10-key dict as ``arp_gate.arp_features`` for the window."""
        with self._lock:
            req, rep = self.req, self.rep
            total = req + rep
            dur = max(self.t_last - self.t_first, 1.0) if self.t_last else 1.0
            return {
                "n_arp": total,
                "req_share": req / total if total else 0.0,
                "gratuitous_ratio": self.gratuitous / rep if rep else 0.0,
                "unsolicited_ratio": self.unsolicited / rep if rep else 0.0,
                "ip_mac_conflicts": sum(1 for v in self.ip_to_macs.values() if len(v) >= 2),
                "mac_ip_conflicts": sum(1 for v in self.mac_to_ips.values() if len(v) >= 2),
                "arp_rate": total / dur,
                "distinct_sender_macs": len(self.sender_mac_counts),
                "distinct_sender_ips": len(self.ip_to_macs),
                "top_sender_mac_share": (max(self.sender_mac_counts.values()) / total
                                         if self.sender_mac_counts else 0.0),
            }


def flows_from_pcap(path, timeout_s=FLOW_TIMEOUT_S, max_pkts=MAX_FLOW_PKS,
                    include_payload=False, include_payload_bytes=False):
    """Reassemble flows from a capture; flush everything at EOF.

    ``include_payload`` computes the expanded model's payload features at flush
    time; ``include_payload_bytes`` also persists the flow's raw payload bytes
    (temporal order, truncated to PAYLOAD_BYTES_MAX) as ``_payload_bytes``.
    ICMP flows get NaN ports so encoding treats them as unseen.
    """
    flows = []
    reas = FlowReassembler(timeout_s=timeout_s, max_pkts=max_pkts,
                           on_flush=flows.append,
                           include_payload=include_payload,
                           include_payload_bytes=include_payload_bytes)
    for pkt in iter_packets(path):
        reas.handle(pkt)
    reas.flush_stale(reas.last_t or 0.0)  # close flows that idled out before the file's end
    reas.flush_all()
    return flows


def iter_packets(path):
    """Yield packets from a capture; accepts str, Path, or open binary file.

    Coerce Path to str: scapy branches on isinstance(str), and a Path reads the
    magic without rewinding, corrupting the parse.
    """
    from pathlib import Path as _Path
    from scapy.utils import PcapReader, PcapNgReader
    if isinstance(path, _Path):
        path = str(path)
    readers = [PcapNgReader, PcapReader]
    for reader in readers:
        try:
            rf = reader(path)
            for pkt in rf:
                yield pkt
            rf.close()
            return
        except Exception:
            continue
    raise SystemExit(f"Could not read {path} as a pcap/pcapng capture "
                     "(is scapy installed and the file a capture?)")



def payload_bytes_of(f):
    """Concatenate a flow's payload bytes in packet-time order, truncated.

    Direction-grouped storage (``dirs[*]["payloads"]``) is merged across
    directions by the per-packet timestamps recorded alongside them (only
    present when the reassembler was built with ``include_payload_bytes=True``);
    the result is truncated to PAYLOAD_BYTES_MAX. Falls back to direction
    order for rows that carry no timestamps (e.g. synthetic probes).
    """
    packets = []
    for d in f["dirs"].values():
        times = d.get("payload_times")
        payloads = d.get("payloads", [])
        if times and len(times) == len(payloads):
            packets.extend(zip(times, payloads))
        else:
            packets.extend((0.0, p) for p in payloads)
    if not packets:
        return b""
    packets.sort(key=lambda item: item[0])
    out = b""
    for _, p in packets:
        out += p
        if len(out) >= PAYLOAD_BYTES_MAX:
            break
    return out[:PAYLOAD_BYTES_MAX]


def aggregate_flow(f, include_payload=False, include_payload_bytes=False, arp=None):
    """Build one ACI-IoT-shaped row for a reassembled flow.

    IAT/Active are in microseconds (scapy times are seconds); uncomputable
    Idle/Subflow columns stay 0 and are neutralized on the pcap path.
    """
    fwd, bwd = f["dirs"][1], f["dirs"][0]
    if fwd["pkts"] == 0 and bwd["pkts"] == 0:
        return None

    def stats(d):
        iat = np.asarray(d["iat"], dtype=np.float64) * 1e6  # seconds -> microseconds
        dur_us = max(d["last"] - d["first"], 1e-6) * 1e6
        return {
            "iat_mean": iat.mean() if len(iat) else dur_us,
            "iat_std": iat.std() if len(iat) else 0.0,
            "iat_max": iat.max() if len(iat) else dur_us,
            "iat_min": iat.min() if len(iat) else 0.0,
            "iat_total": iat.sum() if len(iat) else dur_us,
        }

    fs, bs = stats(fwd), stats(bwd)
    t0, tlast = f["t0"], max(f["tlast"], f["t0"] + 1e-6)
    dur = tlast - t0
    ffl = fwd["flags"] or {"fin": 0, "syn": 0, "rst": 0, "psh": 0,
                           "ack": 0, "urg": 0, "cwr": 0, "ece": 0}
    bfl = bwd["flags"] or {"fin": 0, "syn": 0, "rst": 0, "psh": 0,
                           "ack": 0, "urg": 0, "cwr": 0, "ece": 0}
    # Sum per-direction counters; no separate flow-level counter is maintained.
    fl = {k: ffl[k] + bfl[k] for k in ffl}
    fwd_segs, bwd_segs = len(fwd["seg_size"]), len(bwd["seg_size"])
    seg = np.asarray(fwd["seg_size"] + bwd["seg_size"], dtype=np.float64)
    init_win = fwd["init_win"] if fwd["init_win"] is not None else bwd["init_win"]
    init_win = int(init_win) if init_win is not None else 0

    fwd_plen = np.asarray(fwd["plen"], dtype=np.float64)
    bwd_plen = np.asarray(bwd["plen"], dtype=np.float64)
    pktlen_all = np.concatenate([fwd_plen, bwd_plen])
    total_pk = len(fwd["plen"]) + len(bwd["plen"])
    total_by = int(fwd["bytes"]) + int(bwd["bytes"])

    def agg_mean_std(v):
        return (v.mean() if len(v) else 0.0, v.std() if len(v) else 0.0,
                v.max() if len(v) else 0.0, v.min() if len(v) else 0.0)

    f_mean, f_std, f_max, f_min = agg_mean_std(fwd_plen)
    b_mean, b_std, b_max, b_min = agg_mean_std(bwd_plen)
    p_mean, p_std, p_max, p_min = agg_mean_std(pktlen_all)

    # All-packet inter-arrivals, merged across directions, in microseconds.
    all_iat_s = np.asarray(fwd["iat"] + bwd["iat"], dtype=np.float64)
    active = all_iat_s * 1e6
    dur_us = max(dur, 1e-6) * 1e6

    active_mean = active.mean() if len(active) else dur_us
    active_std = active.std() if len(active) else 0.0
    active_max = active.max() if len(active) else dur_us
    active_min = active.min() if len(active) else 0.0
    # Idle/active split uses the tstat convention: gaps >= IDLE_GAP_S are idle.
    # Dataset Idle columns are windowed capture-clock artifacts, so compute
    # unit-honest idle durations in microseconds; Subflow columns can't be derived.
    idle_gaps_us = all_iat_s[all_iat_s >= IDLE_GAP_S] * 1e6
    if len(idle_gaps_us):
        idle_mean = float(idle_gaps_us.mean())
        idle_std = float(idle_gaps_us.std())
        idle_max = float(idle_gaps_us.max())
        idle_min = float(idle_gaps_us.min())
    else:
        idle_mean = idle_std = idle_max = idle_min = 0.0

    # Cap down/up at the dataset's max (~9); no backward bytes gives 0.
    down_up = min(int(bwd["bytes"]) / int(fwd["bytes"]), 9.0) if fwd["bytes"] else 0.0
    avg_pkt = total_by / total_pk if total_pk else 0.0

    row = {
        # Bookkeeping times, not model features; the sequence path needs flow
        # start times (seconds) to bucket a host's recent flows.
        "_t0": t0, "_tlast": tlast,
        "Src IP": f["src"], "Src Port": f["sport"], "Dst IP": f["dst"],
        "Dst Port": f["dport"], "Protocol": f["proto"],
        "Src Port Range": bucket_src_port(f["sport"]),
        "Dst Port Range": bucket_src_port(f["dport"]),  # the scaler fits it on the raw capture
        "Flow Duration": int(dur * 1e6),
        "Total Fwd Packet": len(fwd["plen"]), "Total Bwd packets": len(bwd["plen"]),
        "Total Length of Fwd Packet": float(fwd["bytes"]),
        "Total Length of Bwd Packet": float(bwd["bytes"]),
        "Fwd Packet Length Max": f_max, "Fwd Packet Length Min": f_min,
        "Fwd Packet Length Mean": f_mean, "Fwd Packet Length Std": f_std,
        "Bwd Packet Length Max": b_max, "Bwd Packet Length Min": b_min,
        "Bwd Packet Length Mean": b_mean, "Bwd Packet Length Std": b_std,
        "Flow Bytes/s": total_by / dur,
        "Flow Packets/s": total_pk / dur,
        "Flow IAT Mean": active_mean, "Flow IAT Std": active_std,
        "Flow IAT Max": active_max, "Flow IAT Min": active_min,
        "Fwd IAT Total": fs["iat_total"], "Fwd IAT Mean": fs["iat_mean"],
        "Fwd IAT Std": fs["iat_std"], "Fwd IAT Max": fs["iat_max"],
        "Fwd IAT Min": fs["iat_min"],
        "Bwd IAT Total": bs["iat_total"], "Bwd IAT Mean": bs["iat_mean"],
        "Bwd IAT Std": bs["iat_std"], "Bwd IAT Max": bs["iat_max"],
        "Bwd IAT Min": bs["iat_min"],
        # 0/1 indicators, matching the dataset (these columns never exceed 1).
        "Fwd PSH Flags": 1 if ffl["psh"] else 0, "Bwd PSH Flags": 1 if bfl["psh"] else 0,
        "Fwd URG Flags": 1 if ffl["urg"] else 0, "Bwd URG Flags": 1 if bfl["urg"] else 0,
        "Fwd Header Length": int(fwd["hdr"]), "Bwd Header Length": int(bwd["hdr"]),
        "Fwd Packets/s": len(fwd["plen"]) / dur,
        "Bwd Packets/s": len(bwd["plen"]) / dur,
        "Packet Length Min": p_min, "Packet Length Max": p_max,
        "Packet Length Mean": p_mean, "Packet Length Std": p_std,
        "Packet Length Variance": p_std ** 2,
        "FIN Flag Count": fl["fin"], "SYN Flag Count": fl["syn"], "RST Flag Count": fl["rst"],
        "PSH Flag Count": fl["psh"], "ACK Flag Count": fl["ack"], "URG Flag Count": fl["urg"],
        "CWR Flag Count": fl["cwr"], "ECE Flag Count": fl["ece"],
        "Down/Up Ratio": down_up, "Average Packet Size": avg_pkt,
        "Fwd Segment Size Avg": (fwd["bytes"] / fwd_segs) if fwd_segs else 0.0,
        "Bwd Segment Size Avg": (bwd["bytes"] / bwd_segs) if bwd_segs else 0.0,
        "Fwd Bytes/Bulk Avg": 0, "Fwd Packet/Bulk Avg": 0, "Fwd Bulk Rate Avg": 0,
        "Bwd Bytes/Bulk Avg": 0, "Bwd Packet/Bulk Avg": 0, "Bwd Bulk Rate Avg": 0,
        # Subflow stats describe one windowed subflow, not the whole flow; the
        # pcap path replaces these zeros with the scaler mean.
        "Subflow Fwd Packets": 0.0, "Subflow Fwd Bytes": 0.0,
        "Subflow Bwd Packets": 0.0, "Subflow Bwd Bytes": 0.0,
        "FWD Init Win Bytes": init_win, "Bwd Init Win Bytes": init_win,
        "Fwd Act Data Pkts": fwd_segs,
        "Fwd Seg Size Min": float(seg.min()) if len(seg) else 0.0,
        "Active Mean": active_mean, "Active Std": active_std,
        "Active Max": active_max, "Active Min": active_min,
        "Idle Mean": idle_mean, "Idle Std": idle_std,
        "Idle Max": idle_max, "Idle Min": idle_min,
    }
    if include_payload_bytes:
        row["_payload_bytes"] = payload_bytes_of(f)
    if arp is not None:
        row.update(arp)
    if include_payload:
        return _add_payload_features(row, f)
    return row


def _add_payload_features(row, f):
    """Add the 13 payload features; flows without payload get zeros (neutral z)."""
    all_payloads = []
    for d in f["dirs"].values():
        all_payloads.extend(d.get("payloads", []))

    if all_payloads:
        packet_feats = [extract_payload_features(pb) for pb in all_payloads]
        agg = aggregate_flow_payload_features(packet_feats)
    else:
        agg = {col: 0.0 for col in FLOW_PAYLOAD_COLS}

    row.update(agg)
    return row


def run_pcap(path, args, model, label_mapping, scaler, cat_mappings, cat_cols,
             numeric_cols, enricher, kg_graph=None):
    """Read a capture, reassemble flows, infer in chunks of --batch."""
    if not Path(path).exists():
        raise SystemExit(f"Capture file not found: {path}")
    print(f"Reading capture {path} and reassembling TCP flows "
          f"(idle timeout {FLOW_TIMEOUT_S:.0f}s, max {MAX_FLOW_PKS} pkts/flow)...\n")
    t0 = time.time()
    include_payload = getattr(args, "model_set", None) == "expanded"
    flows = flows_from_pcap(path, include_payload=include_payload,
                           include_payload_bytes=is_cnn_model(model))
    print(f"{len(flows)} flow(s) in {time.time() - t0:.1f}s\n")

    neutral_cols, clip_z = _pcap_neutral_clip(args)
    seen = 0
    for start in range(0, len(flows), args.batch):
        chunk_flows = flows[start:start + args.batch]
        df = pd.DataFrame(chunk_flows)
        results = predict_chunk(df, model, label_mapping, scaler,
                                cat_cols, numeric_cols,
                                enricher=enricher,
                                cat_mappings=cat_mappings,
                                neutral_cols=neutral_cols,
                                clip_z=clip_z,
                                calibrator=args.calibrator,
                                kg_graph=kg_graph)
        for rec in results:
            seen += 1
            print_flow(seen, rec)
            if args.num_flows and seen >= args.num_flows:
                break
        if args.num_flows and seen >= args.num_flows:
            break
    print(f"Done: {seen} flow(s) from {path}.")
    if kg_graph is not None:
        _print_situation(kg_graph)


def detect_default_interface():
    """The interface holding the default route, or None (scapy's own default)."""
    import subprocess
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["route", "-n", "get", "default"],
                                 capture_output=True, text=True, timeout=5).stdout
            for line in out.splitlines():
                if line.strip().startswith("interface:"):
                    return line.split(":", 1)[1].strip()
        else:
            out = subprocess.run(["ip", "-o", "route", "get", "8.8.8.8"],
                                 capture_output=True, text=True, timeout=5).stdout
            toks = out.split()
            for i, tok in enumerate(toks):
                if tok == "dev" and i + 1 < len(toks):
                    return toks[i + 1]
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def run_live(args, model, label_mapping, scaler, cat_mappings, cat_cols,
             numeric_cols, enricher, kg_graph=None):
    """Sniff live traffic and classify flows as they close.

    Unlike file capture, idle closing is wall-clock driven; flows flush after
    ``FLOW_TIMEOUT_S`` without a packet, checked each sniff round.
    """
    from scapy.all import sniff, wrpcap  # optional import: csv source needs none

    iface = args.interface or detect_default_interface()
    where = f"{iface}" if iface else "scapy's default interface (auto-detection failed)"
    filt = f"  [BPF filter: {args.filter}]" if args.filter else ""
    print(f"Capturing on {where}{filt}.")
    print(f"Flows close after {FLOW_TIMEOUT_S:.0f}s idle or {MAX_FLOW_PKS} packets; "
          f"results print in batches of {args.batch}.")
    if args.num_flows:
        print(f"Stopping after {args.num_flows} classified flows. Ctrl+C to stop early.\n")
    else:
        print("Running until Ctrl+C.\n")

    buffer = []
    neutral_cols, clip_z = _pcap_neutral_clip(args)
    include_payload = getattr(args, "model_set", None) == "expanded"
    reas = FlowReassembler(on_flush=buffer.append, include_payload=include_payload,
                           include_payload_bytes=is_cnn_model(model))
    sniff_kwargs = {"timeout": 1.0}  # return at most 1s so idle flows can close
    if iface:
        sniff_kwargs["iface"] = iface
    if args.filter:
        sniff_kwargs["filter"] = args.filter

    seen = 0
    pkts = 0
    t_start = time.time()

    def drain(limit=None):
        nonlocal seen
        if not buffer:
            return
        limit = len(buffer) if limit is None else min(limit, len(buffer))
        ready = buffer[:limit]
        del buffer[:limit]
        results = predict_chunk(pd.DataFrame(ready), model, label_mapping, scaler,
                                cat_cols, numeric_cols,
                                enricher=enricher,
                                cat_mappings=cat_mappings,
                                neutral_cols=neutral_cols,
                                clip_z=clip_z,
                                calibrator=args.calibrator,
                                kg_graph=kg_graph)
        for rec in results:
            seen += 1
            print_flow(seen, rec)

    save_pkts = [] if args.save else None
    try:
        while True:
            batch = sniff(**sniff_kwargs)
            if args.save:
                save_pkts.extend(batch)
            for pkt in batch:
                pkts += 1
                reas.handle(pkt)
            reas.flush_stale(time.time())
            if buffer:
                drain(args.batch)
            if args.num_flows and seen >= args.num_flows:
                break
            if args.seconds and (time.time() - t_start) >= args.seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        # Match the file path's EOF flush, then score the remainder.
        still_open = len(reas.open_flows)
        reas.flush_all()
        drain()
        if args.save:
            try:
                wrpcap(args.save, save_pkts)  # one atomic write; wrpcap([]) is a valid empty pcap
                print(f"Capture saved to {args.save} ({len(save_pkts)} packets). Re-run with "
                      f"--source pcap {args.save} to validate the live path.")
            except Exception as e:
                print(f"WARNING: failed to save capture to {args.save}: {e}")
        print(f"\nStopped after {time.time() - t_start:.0f}s: {pkts} packet(s), "
              f"{still_open} flow(s) closed at stop, {seen} flow(s) classified.")
        if kg_graph is not None:
            _print_situation(kg_graph)


def main():
    parser = argparse.ArgumentParser(
        description="Run the ACI-IoT intrusion-detection model on live or simulated flows, "
                    "with optional RAG enrichment.")
    parser.add_argument("--source", choices=["csv", "pcap", "live"], default=None,
                        help="Flow source. Default: inferred from the file "
                             "extension (.pcap/.pcapng -> pcap, else csv). "
                             "live needs no file; it sniffs --interface")
    parser.add_argument("file", nargs="?", default=None,
                        help="Input file: an ACI-IoT CSV (--source csv) or a "
                             "pcap/pcapng capture (--source pcap); not used by "
                             "--source live; overrides --file")
    parser.add_argument("--file", dest="file_opt",
                        default=str(DATA / "ACI-IoT" / "ACI-IoT-2023.csv"),
                        help="Input file when no positional is given. Default: "
                             "the raw 2023 capture CSV (simulated source)")
    parser.add_argument("--interface", default=None,
                        help="Interface for --source live (e.g. en0, lo0). "
                             "Default: the one holding the default route")
    parser.add_argument("--filter", default=None,
                        help="BPF filter expression for --source live "
                             "(e.g. 'tcp port 80')")
    parser.add_argument("--save", default=None,
                        help="(live only) write sniffed packets to this .pcap/.pcapng "
                             "so the capture can be re-run via --source pcap for "
                             "live-vs-file validation")
    parser.add_argument("--seconds", type=float, default=None,
                        help="(live only) stop after this many seconds of capture "
                             "(a bounded run; the capture still saves via --save)")
    parser.add_argument("--num-flows", type=int, default=None,
                        help="Stop after this many classified flows (default: "
                             "2000 for csv/pcap, run until Ctrl+C for live; "
                             "0 = all / until Ctrl+C)")
    parser.add_argument("--batch", type=int, default=None,
                        help="Rows per inference chunk (default: 1 for live, "
                             "250 for pcap, 4096 for csv)")
    parser.add_argument("--rag", action="store_true", default=True,
                        help="Attach the RAG explanation (default on)")
    parser.add_argument("--no-rag", dest="rag", action="store_false",
                        help="Skip RAG enrichment (model predictions only)")
    parser.add_argument("--kg", action="store_true", default=False,
                        help="Also attach knowledge-graph context: a per-class KG brief "
                             "(tactics / shared classes / KEV) and a live tactic-aware "
                             "situational report. Requires the KG to be built "
                             "(python -m kg). Does not affect the model or the RAG.")
    parser.add_argument("--sessions", action="store_true", default=True,
                        help="Feature 2: with --kg, also write per-source-IP session "
                             "paths (:Session -[:STEP]-> :AttackClass) into the KG and "
                             "report recurring playbooks / novel TTPs (default on with --kg)")
    parser.add_argument("--no-sessions", dest="sessions", action="store_false",
                        help="Disable Feature-2 session paths even when --kg is set")
    parser.add_argument("--session-confidence", type=float, default=0.5,
                        help="Minimum confidence for an attack flow to count as a "
                             "session STEP (default 0.5)")
    parser.add_argument("--session-group", default="src_ip",
                        choices=["src_ip", "src->dst", "src->dst/24"],
                        help="Feature-2 session grouping key: 'src_ip' = one session "
                             "per source IP (default); 'src->dst' = per source->target "
                             "host; 'src->dst/24' = per source->target /24 subnet")
    parser.add_argument("--no-calibration", dest="calibration", action="store_false",
                        default=True,
                        help="Skip temperature calibration (calibrate_model.py for "
                             "tshark, calibrate_scapy.py for scapy) and use the raw "
                             "softmax confidence (default: calibrate when present)")
    parser.add_argument("--model-set", choices=["tshark", "scapy", "expanded", "auto"],
                        default="auto",
                        help="which trained model to run. auto (default) picks by "
                             "--source: csv -> tshark (10-class), pcap/live -> scapy "
                             "(13-class). expanded = tshark + 13 payload features.")
    parser.add_argument("--scapy-model-dir", default=str(SCAPY_MODEL_DIR),
                        help="directory holding the scapy model set; defaults to the "
                             "deployed 13-class CNN set for pcap/live (pass the plain "
                             "SimpleNN set to run the pre-CNN model)")
    parser.add_argument("--expanded-model-dir", default=str(DATA),
                        help="directory holding the expanded model set "
                             "(*_expanded artifacts); used when --model-set expanded")
    parser.add_argument("--model", default=str(ARTIFACTS / "flow_model" / "intrusion_detection_model.pth"))
    parser.add_argument("--scaler", default=str(ARTIFACTS / "flow_model" / "scaler.pkl"))
    parser.add_argument("--vocab", default=str(ARTIFACTS / "flow_model" / "vocab_sizes.pkl"))
    parser.add_argument("--label-mapping", default=str(ARTIFACTS / "flow_model" / "label_mapping.pkl"))
    parser.add_argument("--category-mapping", default=str(ARTIFACTS / "flow_model" / "category_mapping.pkl"),
                        help="Path to the training-time value->code maps for the "
                             "categorical columns (artifacts/flow_model/category_mapping.pkl)")
    parser.add_argument("--coded-inputs", action="store_true",
                        help="csv only: the categorical columns already hold "
                             "training-time codes (e.g. Datasets/test_data.csv); "
                             "pass them to the embeddings without mapping")
    args = parser.parse_args()

    if args.source is None:
        args.file = args.file or args.file_opt
        args.source = "pcap" if str(args.file).lower().endswith((".pcap", ".pcapng")) else "csv"
    if args.source == "live" and args.file is not None:
        raise SystemExit("--source live takes --interface/--filter, not a file")
    if args.source != "live" and args.file is None:
        args.file = args.file_opt
    if args.batch is None:
        args.batch = {"csv": FULL_SWEEP_BATCH, "pcap": DEFAULT_BATCH,
                      "live": LIVE_BATCH}[args.source]
    if args.num_flows is None:
        args.num_flows = 2000  # csv/pcap; live: 2000 is a natural cap too
    if args.num_flows == 0:
        args.num_flows = None  # 0 = all (live: until Ctrl+C)

    # pcap/live wire flows use scapy; CSV uses tshark; --model-set overrides.
    if args.model_set == "auto":
        args.model_set = "scapy" if args.source in ("pcap", "live") else "tshark"

    model, label_mapping, scaler, vocab_sizes, cat_cols, numeric_cols = \
        load_model_artifacts(args)

    if args.coded_inputs and args.source in ("pcap", "live"):
        raise SystemExit("--coded-inputs only applies to --source csv "
                         "(a capture's/wire ports are raw values, not codes)")

    # Each model set has its own category map; scapy ships cat_mappings.pkl
    # beside its weights, tshark/expanded use Datasets maps.
    if args.model_set == "scapy":
        cat_map_path = _scapy_layout(getattr(args, "scapy_model_dir", None) or SCAPY_MODEL_DIR) / "cat_mappings.pkl"
    elif args.model_set == "expanded":
        cat_map_path = DATA / "category_mapping_expanded.pkl"
    else:
        cat_map_path = Path(args.category_mapping)
    cat_mappings = None
    if args.source in ("pcap", "live") or not args.coded_inputs:
        if not cat_map_path.exists():
            raise SystemExit(f"No category mapping at {cat_map_path}.\n"
                             "(regenerate the model's training run to rebuild it)")
        cat_mappings = joblib.load(cat_map_path)

    encoding = "coded pass-through" if args.coded_inputs else f"mapped via {cat_map_path.name}"
    print(f"Model ready ({args.model_set}): {len(numeric_cols)} numeric features, "
          f"{sum(vocab_sizes.values())} vocab entries, {len(label_mapping)} classes, "
          f"categories {encoding}\n")

    # Scapy uses its own per-class calibrator (different taxonomy); tshark and
    # expanded share tshark's. --no-calibration disables both.
    if args.model_set == "scapy":
        args.calibrator = (load_scapy_calibrator(getattr(args, "scapy_model_dir", None))
                           if args.calibration else None)
    else:
        args.calibrator = load_calibrator() if args.calibration else None
    if args.calibrator is not None:
        if args.calibrator.get("type") == "platt":
            print("Calibration on: per-class Platt "
                  f"(fit by calibrate_scapy_cnn_platt.py, "
                  f"{args.calibrator.get('fit_rows', '?'):,} fit rows)\n")
        else:
            fitted = args.calibrator.get("temperatures") or []
            kind = "per-class" if len(fitted) == len(label_mapping) else "scalar"
            if args.model_set == "scapy":
                fitted_by = ("calibrate_scapy_cnn.py"
                             if is_cnn_scapy_dir(getattr(args, "scapy_model_dir", None) or SCAPY_MODEL_DIR)
                             else "calibrate_scapy.py")
            else:
                fitted_by = "calibrate_model.py"
            print(f"Calibration on: temperature {args.calibrator['temperature']:g} "
                  f"({kind}, fit by {fitted_by})\n")

    enricher = make_enricher(args)

    # KG_REBUILD=0 preserves the built store; only flow rows are appended.
    # The graph is independent of the model and RAG.
    kg_graph = None
    if args.kg:
        try:
            os.environ["KG_REBUILD"] = "0"
            from kg.store import GraphIntegrator, get_engine
            kg_graph = GraphIntegrator(get_engine())
            # Print the target DB: Neo4j reports the same "ACCESS not allowed"
            # error for a missing DB and a permission failure. The KG DB is
            # separate from aci-iot.
            db = getattr(kg_graph.engine, "database", None)
            if db:
                print("Knowledge graph loaded (--kg) -> Neo4j database %r." % db)
                print("  (a dedicated KG database; your existing aci-iot flow graph is a")
                print("   separate database and is left untouched.)\n")
            else:
                print("Knowledge graph loaded (--kg).\n")
        except Exception as e:
            print(f"--kg requested but the KG is unavailable ({e}); "
                  "run `python -m kg` first. Continuing without KG.\n")
            kg_graph = None

    if args.source == "csv":
        run_csv(args.file, args, model, label_mapping, scaler,
                cat_mappings, cat_cols, numeric_cols, enricher, kg_graph)
    elif args.source == "pcap":
        run_pcap(args.file, args, model, label_mapping, scaler,
                 cat_mappings, cat_cols, numeric_cols, enricher, kg_graph)
    else:
        run_live(args, model, label_mapping, scaler,
                 cat_mappings, cat_cols, numeric_cols, enricher, kg_graph)


if __name__ == "__main__":
    main()
