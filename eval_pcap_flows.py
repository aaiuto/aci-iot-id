#!/usr/bin/env python3
"""Held-out evaluation of the deployed models on ACI-IoT pcap-derived flows.

Whole 5s windows come from a versioned pcap-level holdout so sequence models see
real cohorts; every path is scored on the same sample.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import eval_metrics  # noqa: E402
import run_live_flows as RLF  # noqa: E402
from data_prep.cnn_model import CNNMLP  # noqa: E402
from data_prep.cnn_dataset import build_payload_dict, bytes_to_tensor  # noqa: E402
from data_prep.window_mirror_cnn import CNNWindowRNNMirror  # noqa: E402
from data_prep.flood_gate import FloodGate, FloodGateConfig  # noqa: E402
from data_prep.routing import (  # noqa: E402
    GATE_DISPLAY_CLASS,
    MEAN_DIMS,
    MIRROR_OVERRIDE_THRESHOLD,
    SCAN_DISPLAY_CLASS,
    MirrorWindower,
    RouteArbiter,
    TRUSTED_OVERRIDE_CLASSES_MIRROR,
    scan_family_fires,
)
from data_prep.scan_actor_route import (  # noqa: E402
    load_scan_actor_artifacts,
    load_scan_actor_config,
    pcap_verdict,
)
from data_prep.window_mirror import load_window_mirror  # noqa: E402
from taxonomy import SCAN_CLASSES, TAXONOMY_13  # noqa: E402

DATA = ROOT / "Datasets"
ARTIFACTS = ROOT / "artifacts"

SOURCE_MANIFEST = DATA / "real-data" / "window-training" / "manifest.json"
FRAGMENT_ROOT = DATA / "real-data" / "window-training" / "flows"
DEFAULT_HOLDOUT = ARTIFACTS / "test_inputs" / "eval_holdout.json"
DEFAULT_EVAL_HOLDOUT = DATA / "eval_holdout_v2.json"  # deployed holdout: the `evaluate` default
DEFAULT_OUT_DIR = DATA / "outputs" / "pcap_flow_eval"
MIRROR_MODEL = ARTIFACTS / "flow_model" / "window_pcap_model_dst_cnn_v2.pth"
DEFAULT_PAYLOAD_CSV = DATA / "ACI-IoT" / "ACI-IoT-2023-Payload.csv"

DEFAULT_SEED_LABEL = "eval-holdout-v1"
DEFAULT_HOLDOUT_FRACTION = 15          # percent
DEFAULT_MIN_HOLDOUT_PER_CLASS = 2
DEFAULT_SAMPLE_SEED = 20261121
DEFAULT_CAP_PER_CLASS = 10_000
DEFAULT_WINDOW_S = 5.0
DEFAULT_MAX_WINDOW_FLOWS = 5_000
DEFAULT_CHUNK_SIZE = 4_096

HOLDOUT_VERSION = 1
SAMPLE_VERSION = 1


def hash_unit(text: str) -> float:
    """Deterministic hash in [0, 1) from a stable SHA-256 prefix."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) / float(1 << 64)


def hash_sort_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def as_rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def dump_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=False)
        fh.write("\n")


def load_json(path: Path):
    with open(path) as fh:
        return json.load(fh)


def fragment_path(entry: dict) -> Path:
    return FRAGMENT_ROOT / str(entry["family"]) / f"{Path(entry['pcap']).stem}.parquet"


def holdout_entries(holdout: dict) -> list[dict]:
    """Only the pcaps assigned to the holdout (never the training side)."""
    return [e for e in holdout["files"].values() if e.get("split") == "holdout"]


def build_holdout(args) -> dict:
    source = load_json(Path(args.source_manifest))
    files = source["files"]

    entries = []
    for rel, meta in files.items():
        if meta.get("status") != "done":
            continue
        label = str(meta["label"])
        if label not in TAXONOMY_13:
            raise ValueError(f"unknown class {label!r} for pcap {rel}")
        score = hash_unit(f"{args.seed_label}|{rel}")
        entry = {
            "pcap": rel,
            "family": str(meta["family"]),
            "tri_class": str(meta.get("_tri_class") or meta.get("tri_class") or label),
            "label": label,
            "flows": int(meta["flows"]),
            "size": int(meta.get("size") or 0),
            "source_split": str(meta.get("split") or ""),
            "hash": score,
        }
        frag = fragment_path(entry)
        if not frag.exists():
            raise FileNotFoundError(f"missing reassembled fragment for {rel}: {frag}")
        entry["fragment"] = as_rel(frag)
        entries.append(entry)

    # Force the lowest-hash pcaps into each class so rare classes stay evaluable.
    by_label = defaultdict(list)
    for e in entries:
        by_label[e["label"]].append(e)
    for label, rows in by_label.items():
        rows.sort(key=lambda e: (e["hash"], e["pcap"]))
        n_target = math.floor(len(rows) * args.fraction / 100.0)
        chosen = {e["pcap"] for e in rows[:n_target]}
        for e in rows[: min(args.min_per_class, len(rows))]:
            chosen.add(e["pcap"])
        for e in rows:
            e["split"] = "holdout" if e["pcap"] in chosen else "train"

    by_label_counts = {}
    for label in TAXONOMY_13:
        rows = by_label.get(label, [])
        hold = [e for e in rows if e["split"] == "holdout"]
        by_label_counts[label] = {
            "pcaps": len(rows),
            "holdout_pcaps": len(hold),
            "train_pcaps": len(rows) - len(hold),
            "flows": sum(e["flows"] for e in rows),
            "holdout_flows": sum(e["flows"] for e in hold),
        }

    doc = {
        "version": HOLDOUT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "created_by": "eval_pcap_flows.py build-holdout",
        "source_manifest": as_rel(Path(args.source_manifest)),
        "fragment_root": as_rel(FRAGMENT_ROOT),
        "taxonomy": TAXONOMY_13,
        "rule": (
            f"sha256('{args.seed_label}|<relative pcap path>') prefix / 2**64 "
            f"< {args.fraction / 100.0:.6f}; then force the lowest-hash "
            f"{args.min_per_class} pcaps per class into holdout"
        ),
        "seed_label": args.seed_label,
        "fraction_percent": args.fraction,
        "min_per_class": args.min_per_class,
        "counts": {
            "pcaps": len(entries),
            "holdout_pcaps": sum(e["split"] == "holdout" for e in entries),
            "train_pcaps": sum(e["split"] == "train" for e in entries),
            "flows": sum(e["flows"] for e in entries),
            "holdout_flows": sum(e["flows"] for e in entries if e["split"] == "holdout"),
            "by_label": by_label_counts,
        },
        "files": {e["pcap"]: e for e in sorted(entries, key=lambda x: x["pcap"])},
    }
    dump_json(Path(args.out), doc)
    print(
        f"[holdout] {doc['counts']['holdout_pcaps']}/{doc['counts']['pcaps']} pcaps "
        f"({doc['counts']['holdout_flows']:,}/{doc['counts']['flows']:,} flows) "
        f"-> {args.out}"
    )
    return doc


def _flow_ids_from_df(df: pd.DataFrame) -> np.ndarray:
    """Raw 5-tuple flow IDs (pre-encoding), the payload-CSV join key."""
    def _s(col):
        return df[col].astype(str).fillna("<NA>")
    return (_s("Src IP") + "-" + _s("Dst IP") + "-"
            + _s("Src Port") + "-" + _s("Dst Port") + "-"
            + _s("Protocol")).to_numpy()


def load_cnn_scapy_artifacts(dir) -> dict:
    """Load the CNN scapy artifact directory (CNNMLP + tabular profile)."""
    dir = Path(dir)
    with open(dir / "cnn_config.json") as fh:
        cnn_config = json.load(fh)
    scaler = joblib.load(dir / "scaler.pkl")
    cat_mappings = joblib.load(dir / "cat_mappings.pkl")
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
    model.load_state_dict(torch.load(dir / "model.pth", map_location="cpu",
                                     weights_only=True))
    model.eval()
    classes = list(layout["classes"])
    label_mapping = {i: c for i, c in enumerate(classes)}
    return dict(model=model, lm=label_mapping, scaler=scaler,
                cat_cols=list(cnn_config["cat_cols"]),
                numeric_cols=list(cnn_config["numeric_cols"]),
                cat_maps={k: {int(kk): int(vv) for kk, vv in v.items()}
                          for k, v in cat_mappings.items()},
                labels=classes,
                cnn_input_len=int(cnn_config["cnn_input_len"]),
                cnn_dir=str(dir))


def load_mirror_cnn(path) -> dict:
    model = CNNWindowRNNMirror.load(path)
    return dict(model=model, labels=list(model.class_names), cnn_path=str(path))


def load_artifacts(args=None):
    scapy_dir = Path(getattr(args, "scapy_model_dir", None) or RLF.SCAPY_BASELINE_MODEL_DIR)
    mirror_path = Path(getattr(args, "mirror_model", None) or MIRROR_MODEL)
    scapy_args = argparse.Namespace(
        model_set="scapy",
        scapy_model_dir=str(scapy_dir),
    )
    sc_model, sc_lm, sc_scaler, _sc_vocab, sc_cat, sc_num = \
        RLF.load_scapy_artifacts(scapy_args)
    sc_cat_maps = joblib.load(scapy_dir / "cat_mappings.pkl")

    tshark_args = argparse.Namespace(
        model_set="tshark",
        model=str(ARTIFACTS / "flow_model" / "intrusion_detection_model.pth"),
        scaler=str(ARTIFACTS / "flow_model" / "scaler.pkl"),
        vocab=str(ARTIFACTS / "flow_model" / "vocab_sizes.pkl"),
        label_mapping=str(ARTIFACTS / "flow_model" / "label_mapping.pkl"),
        category_mapping=str(ARTIFACTS / "flow_model" / "category_mapping.pkl"),
    )
    t_model, t_lm, t_scaler, _t_vocab, t_cat, t_num = \
        RLF.load_model_artifacts(tshark_args)
    t_cat_maps = joblib.load(ARTIFACTS / "flow_model" / "category_mapping.pkl")

    mirror = load_window_mirror(mirror_path)

    arts = {
        "scapy": dict(model=sc_model, lm=sc_lm, scaler=sc_scaler,
                      cat_cols=sc_cat, numeric_cols=sc_num, cat_maps=sc_cat_maps,
                      labels=[sc_lm[i] for i in sorted(sc_lm)]),
        "tshark": dict(model=t_model, lm=t_lm, scaler=t_scaler,
                       cat_cols=t_cat, numeric_cols=t_num, cat_maps=t_cat_maps,
                       labels=[t_lm[i] for i in sorted(t_lm)]),
        "mirror": dict(model=mirror, labels=list(mirror.class_names)),
    }
    # Optional CNN counterparts (opt-in; never loaded unless requested).
    cnn_dir = getattr(args, "scapy_cnn_dir", None)
    if cnn_dir:
        arts["scapy_cnn"] = load_cnn_scapy_artifacts(cnn_dir)
    mirror_cnn = getattr(args, "mirror_cnn", None)
    if mirror_cnn:
        arts["mirror_cnn"] = load_mirror_cnn(mirror_cnn)
    return arts


def required_columns(arts) -> list[str]:
    cols = set()
    for key in ("scapy", "tshark"):
        cols.update(arts[key]["numeric_cols"])
        cols.update(arts[key]["cat_cols"])
    # MEAN_DIMS are the mirror/gate token inputs.
    cols.update(MEAN_DIMS.values())
    cols.update([
        "_t0", "Src IP", "Dst IP", "Src Port", "Dst Port", "Protocol", "Label",
        "payload_len_mean", "Total Fwd Packet", "Total Bwd packets",
        "Total Length of Fwd Packet", "Total Length of Bwd Packet",
    ])
    cols.discard("Label")  # carried separately as ground truth
    return sorted(cols)


def select_pcaps_for_class(entries: list[dict], label: str, cap: int, seed: int) -> list[dict]:
    rows = sorted(
        [e for e in entries if e["label"] == label],
        key=lambda e: (hash_sort_key(f"pcap-sample-v1|{seed}|{e['pcap']}"), e["pcap"]),
    )
    if not rows:
        return []
    picked = []
    raw = 0
    for e in rows:
        picked.append(e)
        raw += e["flows"]
        # Keep at least two captures; stop after ~3x the flow budget.
        if len(picked) >= 2 and raw >= cap * 3:
            break
    return picked


def window_candidates(entry: dict, window_s: float, max_flows: int,
                      seed: int) -> list[dict]:
    """One candidate per 5s bucket, with up to ``max_flows`` time-sorted rows."""
    path = ROOT / entry["fragment"]
    pf = pq.ParquetFile(path)
    if "_t0" not in pf.schema_arrow.names:
        raise ValueError(f"{entry['fragment']} has no _t0 column")

    groups = defaultdict(lambda: [[], []])
    offset = 0
    for batch in pf.iter_batches(batch_size=100_000, columns=["_t0"]):
        ts = batch.column("_t0").to_numpy(zero_copy_only=False).astype(np.float64)
        idx = np.arange(offset, offset + len(ts), dtype=np.int64)
        ok = np.isfinite(ts)
        wid = np.floor(ts[ok] / window_s).astype(np.int64)
        for w in np.unique(wid):
            m = wid == w
            groups[int(w)][0].append(idx[ok][m])
            groups[int(w)][1].append(ts[ok][m])
        offset += batch.num_rows

    out = []
    for w, (idx_parts, ts_parts) in groups.items():
        ii = np.concatenate(idx_parts)
        tt = np.concatenate(ts_parts)
        order = np.lexsort((ii, tt))
        ii = ii[order]
        tt = tt[order]
        if len(ii) > max_flows:
            ii = ii[:max_flows]
            tt = tt[:max_flows]
        h = hash_sort_key(f"window-sample-v1|{seed}|{entry['pcap']}|{w}")
        out.append({
            "pcap": entry["pcap"],
            "window_id": w,
            "indices": ii,
            "t0": tt,
            "n_flows": int(len(ii)),
            "hash": h,
        })
    return out


def read_rows(entry: dict, indices: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """Read only the requested parquet row indices, in batches."""
    path = ROOT / entry["fragment"]
    pf = pq.ParquetFile(path)
    wanted = np.sort(np.asarray(indices, dtype=np.int64))
    parts = []
    offset = 0
    ptr = 0
    for batch in pf.iter_batches(batch_size=100_000, columns=columns):
        lo, hi = offset, offset + batch.num_rows
        while ptr < len(wanted) and wanted[ptr] < lo:
            ptr += 1
        end = ptr
        while end < len(wanted) and wanted[end] < hi:
            end += 1
        if end > ptr:
            local = wanted[ptr:end] - lo
            parts.append(batch.take(pa.array(local, type=pa.int64())).to_pandas())
            ptr = end
        offset = hi
        if ptr >= len(wanted):
            break
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts, ignore_index=True)


SAMPLE_CACHE_DIR = DATA / "outputs" / "sample_cache"


def _payload_bytes_present(args) -> bool:
    """Whether the holdout fragments persist raw payloads per flow."""
    try:
        holdout = load_json(Path(args.holdout))
        entries = holdout_entries(holdout)
        if not entries:
            return False
        have = set(pq.ParquetFile(ROOT / entries[0]["fragment"]).schema_arrow.names)
        return "_payload_bytes" in have
    except Exception:  # noqa: BLE001
        return False


def sample_cache_path(args) -> Path:
    """Stable cache path keyed by the deterministic sample parameters."""
    key = {
        "holdout": as_rel(Path(args.holdout)),
        "seed": int(args.seed),
        "cap_per_class": int(args.cap_per_class),
        "window_s": float(args.window_s),
        "max_window_flows": int(args.max_window_flows),
        "labels": list(args.labels) if getattr(args, "labels", None) else None,
    }
    # The payload column presence changes the sample's content.
    key["payload_bytes"] = _payload_bytes_present(args)
    digest = hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()
    return SAMPLE_CACHE_DIR / f"{digest[:16]}.parquet"


def save_sample_cache(path: Path, df: pd.DataFrame, sample_manifest: dict, args) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index(drop=True).to_parquet(path, index=False)
    meta = dict(sample_manifest)
    meta["holdout_rel"] = as_rel(Path(args.holdout))
    meta["seed"] = int(args.seed)
    meta["cap_per_class"] = int(args.cap_per_class)
    meta["window_s"] = float(args.window_s)
    meta["max_window_flows"] = int(args.max_window_flows)
    meta["labels"] = list(args.labels) if getattr(args, "labels", None) else None
    meta["total_flows"] = int(len(df))
    meta["cached_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path.with_suffix(".manifest.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")


def load_sample_cache(path: Path, args):
    """Return (df, manifest) when the cache matches this run's parameters."""
    meta_path = path.with_suffix(".manifest.json")
    if not path.exists() or not meta_path.exists():
        return None
    try:
        meta = load_json(meta_path)
        if (meta.get("holdout_rel") != as_rel(Path(args.holdout))
                or int(meta.get("seed")) != int(args.seed)
                or int(meta.get("cap_per_class")) != int(args.cap_per_class)
                or float(meta.get("window_s")) != float(args.window_s)
                or int(meta.get("max_window_flows")) != int(args.max_window_flows)
                or list(meta.get("labels") or []) != list(getattr(args, "labels", None) or [])):
            return None
        df = pd.read_parquet(path)
        if len(df) != int(meta.get("total_flows")):
            return None
        meta["total_flows"] = int(len(df))
        meta["label_counts"] = {k: int(v) for k, v in df["Label"].value_counts().items()}
        return df, meta
    except Exception:  # noqa: BLE001 - any load problem falls back to a rebuild
        return None


def build_sample(holdout: dict, arts, args) -> tuple[pd.DataFrame, dict]:
    cols = required_columns(arts)
    # Only holdout pcaps are eligible; the manifest also lists train pcaps for provenance.
    entries = holdout_entries(holdout)
    labels = args.labels or TAXONOMY_13
    unknown = [c for c in labels if c not in TAXONOMY_13]
    if unknown:
        raise ValueError(f"unknown --labels: {unknown}")

    first = entries[0]
    have = set(pq.ParquetFile(ROOT / first["fragment"]).schema_arrow.names)
    missing = sorted(set(cols) - have)
    if missing:
        raise ValueError(f"fragment schema is missing model columns: {missing[:10]}")
    # Payload-bearing fragments persist raw payloads per flow in a binary
    # _payload_bytes column; read it when present so the payload dict can be
    # built from the column instead of the third-party CSV.
    if "_payload_bytes" in have:
        cols = cols + ["_payload_bytes"]

    frames = []
    sample_manifest = {
        "version": SAMPLE_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "holdout": as_rel(Path(args.holdout)),
        "seed": args.seed,
        "cap_per_class": args.cap_per_class,
        "window_s": args.window_s,
        "max_window_flows": args.max_window_flows,
        "labels": labels,
        "selected_pcaps": {},
        "windows": {},
        "counts": {},
    }

    for label in labels:
        picked = select_pcaps_for_class(entries, label, args.cap_per_class, args.seed)
        sample_manifest["selected_pcaps"][label] = [e["pcap"] for e in picked]
        candidates = []
        for e in picked:
            candidates.extend(window_candidates(e, args.window_s,
                                                args.max_window_flows, args.seed))
        candidates.sort(key=lambda c: (c["hash"], c["pcap"], c["window_id"]))
        chosen = []
        n = 0
        for c in candidates:
            if n >= args.cap_per_class:
                break
            remaining = args.cap_per_class - n
            if c["n_flows"] > remaining:
                # Trim only the final window so the cap is exact; keep its
                # earliest-time head.
                original_n = c["n_flows"]
                c = dict(c)
                c["indices"] = c["indices"][:remaining]
                c["t0"] = c["t0"][:remaining]
                c["n_flows"] = remaining
                c["trimmed_from"] = original_n
            chosen.append(c)
            n += c["n_flows"]

        by_pcap = defaultdict(list)
        for c in chosen:
            by_pcap[c["pcap"]].append(c)
        label_frames = []
        for pcap, wins in by_pcap.items():
            entry = next(e for e in picked if e["pcap"] == pcap)
            idx = np.unique(np.concatenate([w["indices"] for w in wins]))
            df = read_rows(entry, idx, cols)
            if df.empty:
                continue
            df["_pcap"] = pcap
            df["_row_id"] = idx
            df["_window_id"] = np.floor(df["_t0"].to_numpy(float) / args.window_s).astype(np.int64)
            win_hashes = {w["window_id"]: w["hash"] for w in wins}
            df["_window_hash"] = df["_window_id"].map(win_hashes)
            df["Label"] = label
            label_frames.append(df)

        if label_frames:
            ldf = pd.concat(label_frames, ignore_index=True)
            ldf = ldf.sort_values(["_pcap", "_window_id", "_t0", "_row_id"]).reset_index(drop=True)
            frames.append(ldf)
        else:
            ldf = pd.DataFrame()

        sample_manifest["windows"][label] = [
            {k: c[k] for k in ("pcap", "window_id", "n_flows", "hash")
             if k in c} | ({"trimmed_from": c["trimmed_from"]} if "trimmed_from" in c else {})
            for c in chosen
        ]
        sample_manifest["counts"][label] = {
            "selected_pcaps": len(picked),
            "candidate_windows": len(candidates),
            "selected_windows": len(chosen),
            "flows": int(len(ldf)),
            "cap": args.cap_per_class,
        }
        print(f"[sample] {label:<22} {len(ldf):>7,} flows from "
              f"{len(chosen)} windows / {len(picked)} pcaps")

    if not frames:
        raise RuntimeError("sample is empty")
    df = pd.concat(frames, ignore_index=True)
    # Evaluate in pcap/time order so the windower and gate see real cohorts.
    df = df.sort_values(["_pcap", "_t0", "_row_id"]).reset_index(drop=True)
    df.index.name = "sample_idx"
    sample_manifest["total_flows"] = int(len(df))
    sample_manifest["label_counts"] = {k: int(v) for k, v in df["Label"].value_counts().items()}
    return df, sample_manifest


def valid_mask(df: pd.DataFrame, arts: dict) -> tuple[np.ndarray, dict]:
    """Rows that predict_chunk will not drop for a given model."""
    work = df.replace([np.inf, -np.inf], np.nan)
    if RLF.SRC_PORT_RANGE_COL not in work.columns:
        work = RLF.derive_src_port_range(work)
    masks = {}
    for key in ("scapy", "tshark"):
        a = arts[key]
        masks[key] = work[a["numeric_cols"]].notna().all(axis=1).to_numpy()
    combined = masks["scapy"] & masks["tshark"]
    counts = {
        "n": int(len(df)),
        "scapy_dropped": int((~masks["scapy"]).sum()),
        "tshark_dropped": int((~masks["tshark"]).sum()),
        "either_dropped": int((~combined).sum()),
        "scored": int(combined.sum()),
    }
    return combined, counts


def predict_chunk_aligned(df: pd.DataFrame, a: dict, calibrator, chunk_size: int,
                          neutral_cols: list[str]):
    """Run predict_chunk in chunks and return class/conf arrays aligned to df."""
    classes = np.empty(len(df), dtype=object)
    confs = np.full(len(df), np.nan, dtype=np.float64)
    calibrated = np.zeros(len(df), dtype=bool)
    for lo in range(0, len(df), chunk_size):
        hi = min(lo + chunk_size, len(df))
        chunk = df.iloc[lo:hi].copy()
        res = RLF.predict_chunk(
            chunk,
            a["model"], a["lm"], a["scaler"], a["cat_cols"], a["numeric_cols"],
            quiet=True,
            cat_mappings=a["cat_maps"],
            coded_inputs=False,
            neutral_cols=neutral_cols,
            clip_z=RLF.SCAPY_CLIP_Z,
            calibrator=calibrator,
        )
        if len(res) != len(chunk):
            raise RuntimeError(
                f"predict_chunk dropped {len(chunk) - len(res)} pre-validated rows "
                f"({lo}:{hi}); refusing to misalign predictions"
            )
        classes[lo:hi] = [r["class"] for r in res]
        confs[lo:hi] = [float(r["conf"]) for r in res]
        calibrated[lo:hi] = [bool(r.get("calibrated")) for r in res]
    return classes, confs, calibrated


def build_sample_payloads(df: pd.DataFrame, payload_csv, seq_len: int,
                          sample_packets: int = 0):
    """Load payload byte tensors for the rows of df.

    Returns (payload_dict, fids): flow_id -> uint8 tensor and the per-row IDs.
    Uses the persisted _payload_bytes column when present (payload-bearing
    fragments); otherwise joins the ACI-IoT payload CSV by 5-tuple flow ID.
    """
    fids = _flow_ids_from_df(df)
    if "_payload_bytes" in df.columns:
        payload_dict = {}
        for fid, raw in zip(fids, df["_payload_bytes"].to_numpy()):
            if not raw:
                continue
            payload_dict[fid] = bytes_to_tensor(bytes(raw), seq_len)
        return payload_dict, fids
    unique = np.unique(fids)
    sample_nrows = sample_packets if sample_packets > 0 else None
    payload_dict = build_payload_dict(
        payload_csv, flow_ids=list(unique), seq_len=seq_len,
        sample_nrows=sample_nrows,
    )
    return payload_dict, fids


def corrupt_payloads(payload_dict: dict, mode: str, seed: int = 20261127) -> dict:
    """Corrupt payload tensors for the evasion battery.

    mode: zero (drop), random (random bytes), truncate (25% length),
    flip (25% of bytes XORed).
    """
    if mode == "zero":
        return {}
    rng = np.random.default_rng(seed)
    out = {}
    for fid, tensor in payload_dict.items():
        arr = tensor.numpy() if hasattr(tensor, "numpy") else np.asarray(tensor)
        if mode == "random":
            out[fid] = torch.tensor(rng.integers(0, 256, size=arr.shape, dtype=np.uint8))
        elif mode == "truncate":
            keep = max(1, arr.shape[0] // 4)
            padded = np.zeros_like(arr)
            padded[:keep] = arr[:keep]
            out[fid] = torch.tensor(padded)
        elif mode == "flip":
            mask = rng.random(arr.shape[0]) < 0.25
            corrupted = arr.copy()
            corrupted[mask] = corrupted[mask] ^ 0xFF
            out[fid] = torch.tensor(corrupted)
        else:
            raise ValueError(f"unknown corrupt mode: {mode}")
    return out


def predict_cnn_scapy_aligned(df: pd.DataFrame, a: dict, payload_dict: dict,
                              calibrator, chunk_size: int, clip_z: float = 10.0):
    """Run the CNN scapy model with the same preprocessing as predict_chunk.

    Returns class/conf/calibrated arrays aligned to df. Raises if a pre-validated
    row is dropped (mirrors the deployed path).
    """
    seq_len = a["cnn_input_len"]
    model = a["model"]
    numeric_cols = a["numeric_cols"]
    cat_cols = a["cat_cols"]
    cat_maps = a["cat_maps"]
    labels = a["labels"]
    device = next(model.parameters()).device
    classes = np.empty(len(df), dtype=object)
    confs = np.full(len(df), np.nan, dtype=np.float64)
    calibrated = np.zeros(len(df), dtype=bool)
    for lo in range(0, len(df), chunk_size):
        hi = min(lo + chunk_size, len(df))
        chunk = df.iloc[lo:hi].copy()
        fids = _flow_ids_from_df(chunk)
        chunk = chunk.drop(columns=[c for c in RLF.DROP_COLS if c in chunk.columns],
                           errors="ignore")
        chunk = chunk.replace([np.inf, -np.inf], np.nan)
        if RLF.SRC_PORT_RANGE_COL not in chunk.columns:
            chunk = RLF.derive_src_port_range(chunk)
        for col in cat_cols:
            mapped = chunk[col].map(cat_maps[col])
            chunk[col] = mapped.fillna(0.0).astype(np.int64)
        keep_mask = chunk[numeric_cols + cat_cols].notna().all(axis=1).to_numpy()
        n_dropped = int((~keep_mask).sum())
        if n_dropped:
            raise RuntimeError(
                f"CNN scapy path dropped {n_dropped} pre-validated rows ({lo}:{hi})")
        keep = chunk
        keep_fids = fids
        payloads = np.zeros((len(keep), seq_len), dtype=np.uint8)
        for i, fid in enumerate(keep_fids):
            p = payload_dict.get(fid)
            if p is not None:
                arr = p.numpy() if hasattr(p, "numpy") else np.asarray(p)
                payloads[i] = arr[:seq_len] if len(arr) >= seq_len else np.pad(
                    arr, (0, seq_len - len(arr)))
        scaled = np.asarray(a["scaler"].transform(keep[numeric_cols]), dtype=np.float64)
        if clip_z:
            scaled = np.clip(scaled, -clip_z, clip_z)
        numeric_x = torch.tensor(scaled, dtype=torch.float32, device=device)
        cat_idx = {c: torch.tensor(keep[c].to_numpy(np.int64), dtype=torch.long,
                                   device=device) for c in cat_cols}
        payload_t = torch.tensor(payloads, dtype=torch.uint8, device=device)
        with torch.no_grad():
            logits = model(numeric_x, cat_idx, payload_t)
            _cal_applied = False
            if calibrator is not None:
                if calibrator.get("type") == "platt":
                    probs = RLF.apply_platt_calibrator(
                        logits, calibrator.get("platt_classes"), labels)
                    _cal_applied = True
                elif calibrator.get("type") == "isotonic":
                    probs = RLF.apply_isotonic_calibrator(
                        logits, calibrator.get("isotonic_classes"), labels)
                    _cal_applied = True
                else:
                    n_classes = len(labels)
                    fitted = calibrator.get("temperatures")
                    if fitted is None or len(fitted) != n_classes or np.ptp(fitted) < 1e-9:
                        fitted = None
                    scalar = float(calibrator.get("temperature", 1.0) or 1.0)
                    if scalar <= 1.0:
                        scalar = 1.0
                    if fitted is not None:
                        tvec = [float(t) * scalar for t in fitted]
                    else:
                        tvec = [scalar] * n_classes
                    tvec = torch.tensor(tvec, dtype=torch.float32,
                                        device=logits.device).unsqueeze(0)
                    tvec = torch.clamp(tvec, min=1e-6)
                    logits = logits / tvec
                    probs = torch.softmax(logits, dim=1)
                    _cal_applied = True
            else:
                probs = torch.softmax(logits, dim=1)
            conf_t, pred_t = torch.max(probs, dim=1)
            names = [labels[int(p)] for p in pred_t.cpu().numpy()]
            classes[lo:hi] = names
            confs[lo:hi] = conf_t.cpu().numpy().astype(np.float64)
            calibrated[lo:hi] = _cal_applied
    return classes, confs, calibrated


VERDICT_CACHE_DIR = DATA / "outputs" / "window_verdict_cache"


def _stamp(path):
    st = Path(path).stat()
    return f"{st.st_size}:{int(st.st_mtime)}"


def _dir_stamp(directory):
    files = sorted(Path(directory).glob("*"))
    parts = []
    for f in files:
        if f.is_file():
            st = f.stat()
            parts.append(f"{f.name}:{st.st_size}:{int(st.st_mtime)}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def _verdict_cache_path(args, mirror_key, seq_len):
    """Stable path keyed on the sample + models + payloads that determine verdicts."""
    if mirror_key == "mirror_cnn":
        mirror_model = args.mirror_cnn
        payload_csv = getattr(args, "payload_csv", None) or DEFAULT_PAYLOAD_CSV
        sample_packets = int(getattr(args, "sample_packets", 0) or 0)
        # Payload-bearing fragments carry the payloads in the corpus itself;
        # key the cache on the column, not the CSV, when that is the source.
        payload_source = "column" if _payload_bytes_present(args) else "csv"
        payload_stamp = "column" if payload_source == "column" else _stamp(payload_csv)
    else:
        mirror_model = args.mirror_model or MIRROR_MODEL
        payload_stamp = "none"
        sample_packets = 0
    # The calibrator scales the conf values stored in the cache; key on it too.
    calibrator_path = Path(mirror_model).with_name(
        Path(mirror_model).stem + "_calibrator.pkl")
    calibrator_stamp = _stamp(calibrator_path) if calibrator_path.exists() else "none"
    scapy_dir = Path(getattr(args, "scapy_model_dir", None) or RLF.SCAPY_BASELINE_MODEL_DIR)
    key = {
        "holdout": str(Path(args.holdout).resolve()),
        "seed": int(args.seed),
        "cap_per_class": int(args.cap_per_class),
        "window_s": float(args.window_s),
        "max_window_flows": int(args.max_window_flows),
        "labels": list(args.labels) if getattr(args, "labels", None) else None,
        "scapy_dir": _dir_stamp(scapy_dir),
        "mirror_model": _stamp(mirror_model),
        "calibrator": calibrator_stamp,
        "payload_csv": payload_stamp,
        "payload_source": "column" if _payload_bytes_present(args) else "csv",
        "sample_packets": sample_packets,
        "seq_len": int(seq_len),
    }
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return VERDICT_CACHE_DIR / f"{digest[:16]}.parquet"


def load_verdict_cache(path):
    try:
        df = pq.read_table(path).to_pandas()
    except Exception:
        return None
    out = {}
    for _, row in df.iterrows():
        out[int(row["pos"])] = {
            "label": str(row["label"]),
            "conf": float(row["conf"]),
            "group": {"key": str(row["group_key"]),
                      "n_flows": int(row["n_flows"]),
                      "n_srcs": int(row["n_srcs"])},
        }
    return out


def save_verdict_cache(path, verdicts):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({
        "pos": [v["pos"] for v in verdicts],
        "pcap": [v["pcap"] for v in verdicts],
        "label": [v["label"] for v in verdicts],
        "conf": [v["conf"] for v in verdicts],
        "group_key": [v["group_key"] for v in verdicts],
        "n_flows": [v["n_flows"] for v in verdicts],
        "n_srcs": [v["n_srcs"] for v in verdicts],
        "pkt_rate": [v["pkt_rate"] for v in verdicts],
    })
    pq.write_table(table, path)


def run_sequence_stack(df: pd.DataFrame, scapy_class: np.ndarray,
                       scapy_conf: np.ndarray, arts, args, routing_cfg: dict | None = None,
                       mirror_key: str = "mirror"):
    """Replay the deployed sequence stack; ``routing_cfg`` overrides routing defaults.

    None keeps the deployed trusted set, mirror threshold and gate untouched.
    ``mirror_key`` selects the mirror artifact ("mirror" or "mirror_cnn"); the
    per-flow scapy class/conf passed in drive the final verdicts, so the CNN
    scapy path can be composed with either mirror.
    """
    mirror = arts[mirror_key]["model"]
    seq_len = int(getattr(mirror, "cnn_input_len", 0) or 0)
    # Cache is opt-in: a bare call (tests, scripts) passes args=None.
    cache_path = None if args is None else _verdict_cache_path(args, mirror_key, seq_len)
    cached = load_verdict_cache(cache_path) if (cache_path is not None and cache_path.exists()) else None
    if cached is not None:
        print(f"[stack] {mirror_key}: loaded {len(cached):,} cached verdicts "
              f"-> {cache_path.name}")

    windower = None if cached is not None else MirrorWindower(mirror)
    gate_cfg = (routing_cfg or {}).get("gate") or {}
    gate = FloodGate(FloodGateConfig(
        window_s=float(gate_cfg.get("window_s", 30.0)),
        min_flows=int(gate_cfg.get("min_flows", 50)),
    ))
    arbiter = RouteArbiter(
        trusted=set((routing_cfg or {}).get("trusted_classes", TRUSTED_OVERRIDE_CLASSES_MIRROR)),
        mirror_threshold=float((routing_cfg or {}).get("mirror_threshold", MIRROR_OVERRIDE_THRESHOLD)),
    )

    n = len(df)
    m_class = np.full(n, None, dtype=object)
    m_conf = np.full(n, np.nan, dtype=np.float64)
    m_group_key = np.full(n, None, dtype=object)
    m_group_n = np.full(n, 0, dtype=np.int64)
    m_group_srcs = np.full(n, 0, dtype=np.int64)
    gate_flag = np.zeros(n, dtype=bool)
    final_class = np.full(n, None, dtype=object)
    final_conf = np.full(n, np.nan, dtype=np.float64)
    final_source = np.full(n, None, dtype=object)
    routed_count = 0

    # df is sorted pcap/time; group boundaries reset both sliding states.
    cache_verdicts = []

    # Batched model calls: build per-flow tokens in order, then run the mirror
    # in one forward pass per chunk (same tokens, same model, same verdicts).
    _batch = 128
    pending = []
    nonlocal_routed_count = [0]

    def _route_and_record(pos, flag, win, pcap_str):
        if win is not None:
            m_class[int(pos)] = win["label"]
            m_conf[int(pos)] = float(win["conf"])
            grp = win.get("group") or {}
            m_group_key[int(pos)] = grp.get("key")
            m_group_n[int(pos)] = int(grp.get("n_flows") or 0)
            m_group_srcs[int(pos)] = int(grp.get("n_srcs") or 0)
        if pd.isna(scapy_conf[int(pos)]):
            return  # per-flow model dropped this row; no final decision
        routed = arbiter.route(
            str(scapy_class[int(pos)]), float(scapy_conf[int(pos)]), win, flag
        )
        final_class[int(pos)] = routed["final_class"]
        final_conf[int(pos)] = float(routed["final_conf"])
        final_source[int(pos)] = routed["final_source"]
        nonlocal_routed_count[0] += 1

    def _flush(pending_items):
        if not pending_items:
            return
        labels, confs = windower.predict_batch([r for _, _, r in pending_items])
        for i, (pos, flag, r) in enumerate(pending_items):
            label, conf = labels[i], confs[i]
            grp = dict(r["group"], label=label, conf=conf)
            win = {"label": label, "conf": conf, "group": grp}
            cache_verdicts.append({
                "pos": int(pos),
                "pcap": str(r["pcap"]),
                "label": str(label),
                "conf": float(conf),
                "group_key": str(grp.get("key") or ""),
                "n_flows": int(grp.get("n_flows") or 0),
                "n_srcs": int(grp.get("n_srcs") or 0),
                "pkt_rate": float(grp.get("pkt_rate") or 0.0),
            })
            _route_and_record(pos, flag, win, r["pcap"])
        pending_items.clear()

    for pcap, group in df.groupby("_pcap", sort=False):
        g = group.sort_values(["_t0", "_row_id"])
        if windower is not None:
            windower.reset()
        gate.reset()
        for pos, row in g.iterrows():
            flow = row.to_dict()
            gate.update(flow, flow_id=int(pos))
            flag = bool(gate.is_flagged(int(pos)))
            gate_flag[int(pos)] = flag

            if cached is not None:
                win = cached.get(int(pos))
                _route_and_record(int(pos), flag, win, pcap)
            else:
                r = windower.add_flow_token(flow)
                if r is not None:
                    r["pcap"] = str(pcap)
                    pending.append((int(pos), flag, r))
                else:
                    # No token (non-unicast dst, missing fields): route with
                    # the per-flow verdict, same as the per-flow path.
                    _route_and_record(int(pos), flag, None, pcap)
                if len(pending) >= _batch:
                    _flush(pending)
        _flush(pending)

    routed_count = nonlocal_routed_count[0]

    if cached is None and cache_path is not None and cache_verdicts:
        save_verdict_cache(cache_path, cache_verdicts)
        print(f"[stack] {mirror_key}: cached {len(cache_verdicts):,} verdicts "
              f"-> {cache_path.name}")

    stats = {
        "mirror_available": int(pd.notna(m_class).sum()),
        "mirror_unavailable": int(pd.isna(m_class).sum()),
        "gate_flagged": int(gate_flag.sum()),
        "routed_rows": routed_count,
        "final_source_counts": {k: int(v) for k, v in Counter(final_source[pd.notna(final_source)]).items()},
        "final_class_counts": {k: int(v) for k, v in Counter(final_class[pd.notna(final_class)]).items()},
    }
    return (m_class, m_conf, m_group_key, m_group_n, m_group_srcs,
            gate_flag, final_class, final_conf, final_source, stats)


def apply_scan_family_final(sc_class, m_class, m_conf, f_class, f_conf, f_source, cfg):
    """Opt-in family verdict; None when disabled.

    Scores the rule in its own row without mutating the baseline routed arrays.
    """
    fam = (cfg or {}).get("scan_family") or {}
    if not fam.get("enabled"):
        return None
    nf_class = np.array(f_class, dtype=object, copy=True)
    nf_conf = np.array(f_conf, dtype=float, copy=True)
    nf_source = np.array(f_source, dtype=object, copy=True)
    fired = 0
    for i in range(len(nf_class)):
        if f_class[i] is None or m_class[i] is None or pd.isna(m_conf[i]):
            continue
        if scan_family_fires(str(sc_class[i]), str(m_class[i]),
                             float(m_conf[i]), cfg):
            nf_class[i] = SCAN_DISPLAY_CLASS
            nf_conf[i] = float(m_conf[i])
            nf_source[i] = "scan_family"
            fired += 1
    return nf_class, nf_conf, nf_source, fired


def mirror_window_level(df: pd.DataFrame, m_class: np.ndarray, m_conf: np.ndarray,
                        m_group_key: np.ndarray) -> pd.DataFrame:
    """Last verdict per sampled 5s bucket x dst cohort (one row per window)."""
    rows = []
    for pos in range(len(df)):
        if m_class[pos] is None:
            continue
        rows.append({
            "pcap": df.at[pos, "_pcap"],
            "window_id": int(df.at[pos, "_window_id"]),
            "dst_cohort": m_group_key[pos],
            "Label": df.at[pos, "Label"],
            "pred": m_class[pos],
            "conf": float(m_conf[pos]),
            "pos": pos,
        })
    if not rows:
        return pd.DataFrame(columns=["Label", "pred", "conf", "pos"])
    w = pd.DataFrame(rows)
    w = w.sort_values(["pcap", "window_id", "dst_cohort", "pos"])
    return w.drop_duplicates(["pcap", "window_id", "dst_cohort"], keep="last").reset_index(drop=True)


def score_row(name: str, true, pred, labels: list[str], out_dir: Path,
              metadata: dict) -> dict:
    true = np.asarray(true, dtype=object)
    pred = np.asarray(pred, dtype=object)
    valid = np.array([t is not None and p is not None for t, p in zip(true, pred)])
    labels_arr = np.asarray(labels, dtype=object)
    keep = valid & np.isin(true, labels_arr) & np.isin(pred, labels_arr)
    idx = {c: i for i, c in enumerate(labels)}
    y_true = np.array([idx[t] for t in true[keep]], dtype=np.int64)
    y_pred = np.array([idx[p] for p in pred[keep]], dtype=np.int64)

    out_true = Counter(str(t) for t in true[valid] if t not in labels)
    out_pred = Counter(str(p) for p in pred[valid] if p not in labels)
    meta = dict(metadata)
    meta["row"] = name
    meta["scored_n"] = int(keep.sum())
    meta["out_of_taxonomy_true"] = dict(out_true)
    meta["out_of_taxonomy_pred"] = dict(out_pred)

    print(f"\n### {name}: scoring {int(keep.sum()):,} flows "
          f"(out-of-taxonomy true: {sum(out_true.values()):,})")
    metrics = eval_metrics.evaluate(
        y_true, y_pred, labels,
        out_dir=str(out_dir / name),
        metadata=meta,
    )
    metrics["row"] = name
    metrics["labels"] = labels
    # Native macro F1 favors smaller taxonomies; macro13 scores every row on
    # the same 13 classes and counts unnameable classes as 0.
    metrics["harmonized_macro13"] = float(np.mean([
        metrics["per_class"].get(c, {}).get("f1", 0.0) for c in TAXONOMY_13
    ]))
    metrics["coverage"] = {
        "available_n": int(valid.sum()),
        "scored_n": int(keep.sum()),
        "out_of_taxonomy_true": dict(out_true),
        "out_of_taxonomy_pred": dict(out_pred),
    }
    return metrics


def fmt_pct(v) -> str:
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{100 * v:.2f}%"


def fmt_f(v) -> str:
    return "n/a" if v is None else f"{v:.4f}"


def _reference_line(path: Path, label: str, formatter) -> str:
    try:
        return "- " + formatter(load_json(path))
    except Exception as exc:  # references are informative, never fatal
        return f"- `{as_rel(path)}`: unavailable ({exc})"


def _cnn_stack_lines(proto: dict | None) -> list[str]:
    stats = (proto or {}).get("cnn_stack") or {}
    if not stats:
        return []
    return [
        f"- CNN mirror verdict available on {stats.get('mirror_available', 0):,} flows "
        f"({stats.get('mirror_unavailable', 0):,} destination-multicast/broadcast "
        "or malformed flows fall back to the per-flow path).",
        f"- Flood gate flagged {stats.get('gate_flagged', 0):,} flows.",
        "- Final source counts: " + ", ".join(
            f"{k}={v:,}" for k, v in sorted(stats.get("final_source_counts", {}).items())
        ),
        "",
    ]


def write_report(out_dir: Path, sample_manifest: dict, metrics: dict,
                 stack_stats: dict, val_counts: dict, holdout: dict,
                 proto: dict | None = None) -> Path:
    refs = [
        _reference_line(
            DATA / "real-data-idle" / "scapy_full_allw" / "results.json",
            "scapy", lambda d: (
                "`Datasets/real-data-idle/scapy_full_allw/results.json`: "
                f"scapy held-out accuracy {d['accuracy']:.4f}, binary attack F1 "
                f"{d['binary_attack_f1']:.4f} (different corpus/split)."
            ),
        ),
        _reference_line(
            DATA / "outputs" / "metrics.json",
            "tshark", lambda d: (
                "`Datasets/outputs/metrics.json`: tshark CSV test accuracy "
                f"{d['accuracy']:.4f}, binary attack F1 "
                f"{d['binary']['attack']['f1']:.4f} (CSV, not pcap-derived)."
            ),
        ),
        _reference_line(
            DATA / "real-data-idle" / "router_eval.json",
            "router", lambda d: (
                "`Datasets/real-data-idle/router_eval.json`: 40k-row shape-router "
                f"ablation, accuracy {d['accuracy']['scapy_alone']:.4f} (scapy) -> "
                f"{d['accuracy']['routed_ensemble']:.4f} (routed), binary attack F1 "
                f"{d['binary_attack_f1']['scapy_alone']:.4f} -> "
                f"{d['binary_attack_f1']['routed_ensemble']:.4f}."
            ),
        ),
        _reference_line(
            ROOT / "outputs" / "window_mirror_results.json",
            "mirror", lambda d: (
                "`outputs/window_mirror_results.json`: original mirror accuracy "
                f"{d['held_out']['overall_acc']:.4f}, before this holdout existed."
            ),
        ),
    ]
    opt_in = bool((proto or {}).get("routing_config")
                  or (proto or {}).get("scapy_model_dir")
                  or (proto or {}).get("mirror_model"))
    title = ("# Pcap-flow evaluation of retrained models (opt-in)"
             if opt_in else "# Pcap-flow evaluation of currently deployed models")
    lines = [
        title,
        "",
        "Generated by `eval_pcap_flows.py`. All rows use the same deterministic "
        "holdout sample; per-model out-of-taxonomy flows are excluded from that "
        "model's scores and counted explicitly.",
        "",
        "## Protocol",
        "",
        f"- Holdout: `{sample_manifest['holdout']}` "
        f"({holdout['counts']['holdout_pcaps']} pcaps / "
        f"{holdout['counts']['holdout_flows']:,} flows).",
        f"- Sample seed: `{sample_manifest['seed']}`; cap: "
        f"`{sample_manifest['cap_per_class']:,}` flows/class; "
        f"{sample_manifest['window_s']:.0f}s sequence windows "
        f"(max {sample_manifest['max_window_flows']:,} flows/window).",
        f"- Sampled flows: `{sample_manifest['total_flows']:,}`; per-flow models "
        f"scored on `{val_counts['scored']:,}` rows "
        f"(dropped by scapy: {val_counts['scapy_dropped']:,}; "
        f"tshark: {val_counts['tshark_dropped']:,}).",
        "- Classes below cap (holdout exhausted): " + ", ".join(
            f"{c} {v['flows']:,}"
            for c, v in sample_manifest["counts"].items()
            if v["flows"] < v["cap"]
        ) + ".",
        f"- Scapy artifacts: `{(proto or {}).get('scapy_model_dir')}`; mirror: "
        f"`{(proto or {}).get('mirror_model')}`; routing config: "
        f"`{(proto or {}).get('routing_config') or 'deployed defaults'}`.",
    ]
    if (proto or {}).get("scan_actor_config"):
        lines.append(
            f"- WS4 scan-actor override (opt-in): "
            f"`{proto['scan_actor_config']}`; verdicts per pcap from full "
            "fragments, overriding only gated, high-confidence Port Scan / "
            "Ping Sweep pcaps. The per-flow namer stays the default."
        )
    cnn_line = []
    if (proto or {}).get("scapy_cnn_dir"):
        cnn_line.append(f"CNN scapy: `{proto['scapy_cnn_dir']}`")
    if (proto or {}).get("mirror_cnn"):
        cnn_line.append(f"CNN mirror: `{proto['mirror_cnn']}`")
    if cnn_line:
        lines.append("- CNN counterparts (opt-in): " + "; ".join(cnn_line) + ".")
        lines.append("  Payloads: `" + str((proto or {}).get("payload_csv")) + "`.")
    lines += [
        "- Confidence uses the fitted per-class temperature vectors when their "
        ".pkl files are present: scapy from the model directory, the window GRU "
        "from its sibling `*_calibrator.pkl`, tshark from "
        "`artifacts/flow_model/calibrator.pkl` (uniform T=8 is scapy's fallback only). The "
        "final row uses the `--routing-v2` flood gate and mirror trust set "
        "(tuned config when supplied, else the deployed 30s/50-flow + "
        "threshold 0.85 defaults).",
        "- `Harmonized macro13` averages F1 over the same 13 classes for every "
        "row, scoring unnameable classes as 0. It is the comparable headline "
        "KPI; `Macro F1` is each model's native taxonomy and is kept for "
        "continuity.",
        "",
        "## Headline results",
        "",
        "| Row | Scored | Accuracy | Harmonized macro13 | Native Macro F1 | Weighted F1 | Attack F1 | Out-of-tax true |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    key_order = [
        "scapy_per_flow",
        "tshark_per_flow",
        "dst_mirror_window_per_flow",
        "final_routed_per_flow",
    ]
    if "final_with_scan_family_per_flow" in metrics:
        key_order.append("final_with_scan_family_per_flow")
    if "final_with_actor_per_flow" in metrics:
        key_order.append("final_with_actor_per_flow")
    # CNN rows, grouped after the baseline rows.
    cnn_keys = [
        "scapy_cnn_per_flow",
        "dst_mirror_cnn_window_per_flow",
        "dst_mirror_cnn_window_level",
        "final_routed_cnn_per_flow",
        "final_routed_cnn_scapy_plain_mirror",
        "final_routed_plain_scapy_cnn_mirror",
    ]
    for k in cnn_keys:
        if k in metrics:
            key_order.append(k)
    for key in key_order:
        m = metrics[key]
        lines.append(
            f"| `{key}` | {m['n_samples']:,} | {fmt_pct(m['accuracy'])} | "
            f"{fmt_f(m['harmonized_macro13'])} | {fmt_f(m['macro']['f1'])} | "
            f"{fmt_f(m['weighted']['f1'])} | "
            f"{fmt_f(m['binary']['attack']['f1'])} | "
            f"{sum(m['coverage']['out_of_taxonomy_true'].values()):,} |"
        )
    if "dst_mirror_window_level" in metrics:
        m = metrics["dst_mirror_window_level"]
        lines.append(
            f"| `dst_mirror_window_level` | {m['n_samples']:,} | {fmt_pct(m['accuracy'])} | "
            f"{fmt_f(m['harmonized_macro13'])} | {fmt_f(m['macro']['f1'])} | "
            f"{fmt_f(m['weighted']['f1'])} | "
            f"{fmt_f(m['binary']['attack']['f1'])} | "
            f"{sum(m['coverage']['out_of_taxonomy_true'].values()):,} |"
        )
    # CNN window-level rows are already in key_order (CNN keys), so the
    # separate plain-window-level row stays appended above.

    lines += [
        "",
        "## Per-class F1 (rows = model, columns = class)",
        "",
    ]
    all_classes = list(TAXONOMY_13) + [GATE_DISPLAY_CLASS]
    if "final_with_scan_family_per_flow" in metrics:
        all_classes = all_classes + [SCAN_DISPLAY_CLASS]
    header = "| Row | " + " | ".join(all_classes) + " |"
    sep = "|---|" + "---:|" * len(all_classes)
    lines += [header, sep]
    table_order = list(key_order)
    if "dst_mirror_window_level" in metrics and "dst_mirror_window_level" not in table_order:
        table_order.append("dst_mirror_window_level")
    for key in table_order:
        m = metrics[key]
        pc = m["per_class"]
        cells = [fmt_f(pc.get(c, {}).get("f1")) if c in pc else "—" for c in all_classes]
        lines.append(f"| `{key}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Deployed stack diagnostics",
        "",
        f"- Mirror verdict available on {stack_stats['mirror_available']:,} flows "
        f"({stack_stats['mirror_unavailable']:,} destination-multicast/broadcast "
        "or malformed flows fall back to the per-flow path).",
        f"- Flood gate flagged {stack_stats['gate_flagged']:,} flows.",
        "- Final source counts: " + ", ".join(
            f"{k}={v:,}" for k, v in sorted(stack_stats["final_source_counts"].items())
        ),
        "",
        *(["## CNN stack diagnostics", ""] + _cnn_stack_lines(proto) if (proto or {}).get("cnn_stack") else []),
        "## Historical reference (not directly comparable)",
        "",
        *refs,
        "",
        "Full per-class P/R/F1/support and confusion matrices are in "
        "`metrics.json` and `confusion_matrix.png` under each row's directory.",
        "",
    ]
    path = out_dir / "report.md"
    path.write_text("\n".join(lines))
    return path


def score_scan_actor(scored: pd.DataFrame, holdout: dict, config_path: str,
                     f_class: np.ndarray) -> tuple[np.ndarray, dict]:
    """Opt-in pcap-level actor override; returns final labels + stats.

    Verdicts come from full fragments; the flow-capped sample only carries
    them onto flows.
    """
    cfg = load_scan_actor_config(config_path)
    arts = load_scan_actor_artifacts(cfg)
    fragments = {p: e["fragment"] for p, e in holdout["files"].items()}
    pcaps = [p for p in scored["_pcap"].unique() if p in fragments]
    print(f"[scan-actor] scoring {len(pcaps)} holdout pcaps from full fragments")
    pcap_arr = scored["_pcap"].to_numpy()
    base_by_pcap = {p: str(f_class[int(np.flatnonzero(pcap_arr == p)[0])])
                    for p in pcaps}
    verdicts = {}
    for i, pcap in enumerate(pcaps, 1):
        verdicts[pcap] = pcap_verdict(ROOT / fragments[pcap], arts, cfg,
                                      base_class=base_by_pcap[pcap])
        if i % 25 == 0 or i == len(pcaps):
            print(f"  {i}/{len(pcaps)} pcaps")

    staged = scored["_pcap"].map(
        lambda p: verdicts.get(p, {"detected": False, "subtype": None,
                                   "confidence": 0.0, "n_gated": 0}))
    scored["actor_detected"] = [v["detected"] for v in staged]
    scored["actor_subtype"] = [v["subtype"] for v in staged]
    scored["actor_conf"] = [v["confidence"] for v in staged]
    scored["actor_n_gated"] = [v["n_gated"] for v in staged]

    override = np.array([v["subtype"] is not None for v in staged])
    final = np.array(f_class, dtype=object, copy=True)
    final[override] = [v["subtype"] for v, ok in zip(staged, override) if ok]
    stats = {
        "config": config_path,
        "pcaps_scored": len(pcaps),
        "pcaps_detected": sum(v["detected"] for v in verdicts.values()),
        "pcaps_overridden": sum(v["subtype"] is not None for v in verdicts.values()),
        "flows_overridden": int(override.sum()),
        "override_by_subtype": {
            k: int(sum(v["subtype"] == k for v in verdicts.values()))
            for k in cfg["allowed_subtypes"]
        },
    }
    return final, stats


def load_plain_calibrator_override(args, scapy_dir):
    """Return the calibrator for the plain scapy path.

    Uses --scapy-calibrator when supplied (an honestly-fitted temperature
    calibrator); otherwise falls back to the calibrator beside the plain
    artifacts.
    """
    override = getattr(args, "scapy_calibrator", None)
    if override:
        cal = joblib.load(override)
        if not (isinstance(cal, dict) and cal.get("type") == "temperature"
                and cal.get("temperatures")):
            raise ValueError(f"{override} is not a temperature calibrator")
        print(f"[eval] plain scapy: using override calibrator {override}")
        return cal
    return RLF.load_scapy_calibrator(str(scapy_dir))


def load_cnn_calibrator_override(args, scapy_cnn_dir):
    """Return the calibrator for the CNN scapy path.

    Uses --scapy-cnn-calibrator when supplied (an honestly-fitted calibrator);
    otherwise falls back to the calibrator beside the CNN artifacts.
    """
    override = getattr(args, "scapy_cnn_calibrator", None)
    if override:
        cal = joblib.load(override)
        if not (isinstance(cal, dict)
                and ((cal.get("type") == "platt" and cal.get("platt_classes"))
                     or (cal.get("type") == "isotonic" and cal.get("isotonic_classes")))):
            raise ValueError(f"{override} is not a per-class Platt or isotonic calibrator")
        print(f"[eval] CNN scapy: using override calibrator {override}")
        return cal
    return RLF.load_scapy_calibrator(scapy_cnn_dir)


def evaluate(args) -> dict:
    holdout_path = Path(args.holdout)
    if not holdout_path.exists():
        print(f"[holdout] {holdout_path} missing; building it first")
        build_holdout(argparse.Namespace(
            source_manifest=SOURCE_MANIFEST,
            out=str(holdout_path),
            seed_label=DEFAULT_SEED_LABEL,
            fraction=DEFAULT_HOLDOUT_FRACTION,
            min_per_class=DEFAULT_MIN_HOLDOUT_PER_CLASS,
        ))
    holdout = load_json(holdout_path)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    routing_cfg = load_json(Path(args.routing_config)) if getattr(args, "routing_config", None) else None
    if routing_cfg:
        bad = set(routing_cfg.get("trusted_classes", [])) - set(TAXONOMY_13) - {GATE_DISPLAY_CLASS}
        if bad:
            raise ValueError(f"routing config has unknown trusted classes: {sorted(bad)}")
        fam = routing_cfg.get("scan_family") or {}
        if fam.get("enabled"):
            if not (0.5 <= float(fam.get("threshold", 1.0)) <= 1.0):
                raise ValueError("scan_family.threshold must be in [0.5, 1.0] "
                                 "(below the attack-confidence bar a family "
                                 "verdict could not raise an alarm)")
            fam_bad = set(fam.get("classes", [])) - set(SCAN_CLASSES)
            if fam_bad:
                raise ValueError(f"scan_family.classes has unknown scan classes: {sorted(fam_bad)}")
    arts = load_artifacts(args)
    cache_path = sample_cache_path(args)
    if getattr(args, "no_sample_cache", False):
        cache_path = None
    cached = load_sample_cache(cache_path, args) if cache_path else None
    if cached is not None:
        df, sample_manifest = cached
        print(f"[sample] loaded cached sample {len(df):,} flows from {cache_path}")
    else:
        df, sample_manifest = build_sample(holdout, arts, args)
        if cache_path is not None:
            save_sample_cache(cache_path, df, sample_manifest, args)
            print(f"[sample] cached sample -> {cache_path}")
    dump_json(out_dir / "sample_manifest.json", sample_manifest)

    valid, val_counts = valid_mask(df, arts)
    scored = df.loc[valid].copy().reset_index(drop=True)
    print(f"[eval] per-flow scoring {len(scored):,}/{len(df):,} sampled flows")

    # Use the same per-class scapy fit as live inference; uniform T=8 is only
    # a fallback when the artifact directory has no calibrator.
    scapy_dir = Path(getattr(args, "scapy_model_dir", None) or RLF.SCAPY_BASELINE_MODEL_DIR)
    scapy_cal = load_plain_calibrator_override(args, scapy_dir)
    tshark_cal = RLF.load_calibrator()

    sc_class, sc_conf, _ = predict_chunk_aligned(
        scored, arts["scapy"], scapy_cal, args.chunk_size, RLF.SCAPY_NEUTRAL_COLS)
    t_class, t_conf, _ = predict_chunk_aligned(
        scored, arts["tshark"], tshark_cal, args.chunk_size, RLF.PCAP_NEUTRAL_COLS)

    scored["scapy_class"] = sc_class
    scored["scapy_conf"] = sc_conf
    scored["tshark_class"] = t_class
    scored["tshark_conf"] = t_conf

    (m_class, m_conf, m_group_key, m_group_n, m_group_srcs,
     gate_flag, f_class, f_conf, f_source, stack_stats) = run_sequence_stack(
        scored, sc_class, sc_conf, arts, args, routing_cfg
    )
    scored["mirror_class"] = m_class
    scored["mirror_conf"] = m_conf
    scored["mirror_group_key"] = m_group_key
    scored["mirror_group_n_flows"] = m_group_n
    scored["mirror_group_n_srcs"] = m_group_srcs
    scored["gate_flagged"] = gate_flag
    scored["final_class"] = f_class
    scored["final_conf"] = f_conf
    scored["final_source"] = f_source

    # --- CNN counterparts (opt-in; never loaded unless requested) -----------
    cnn_payload_csv = getattr(args, "payload_csv", None) or str(DEFAULT_PAYLOAD_CSV)
    sample_packets = getattr(args, "sample_packets", 0) or 0
    scapy_cnn = arts.get("scapy_cnn")
    mirror_cnn = arts.get("mirror_cnn")
    cnn_metrics = {}
    cnn_scored = None
    cnn_replay = {}
    if scapy_cnn is not None or mirror_cnn is not None:
        # Payloads for the CNN scapy path (per-flow).
        sc_cnn_class = None
        sc_cnn_conf = None
        if scapy_cnn is not None:
            scapy_cnn_dir = scapy_cnn["cnn_dir"]
            scapy_cnn_cal = load_cnn_calibrator_override(args, scapy_cnn_dir)
            print(f"[eval] CNN scapy: loading payloads "
                  f"(seq_len={scapy_cnn['cnn_input_len']})")
            if getattr(args, "zero_payloads", False):
                scapy_cnn_payload_dict, _ = {}, None
            else:
                scapy_cnn_payload_dict, _ = build_sample_payloads(
                    scored, cnn_payload_csv, scapy_cnn["cnn_input_len"], sample_packets)
            corrupt = getattr(args, "corrupt", None)
            if corrupt:
                scapy_cnn_payload_dict = corrupt_payloads(scapy_cnn_payload_dict, corrupt)
                print(f"[eval] CNN scapy: corrupting payloads ({corrupt})")
            print(f"[eval] CNN scapy: {len(scapy_cnn_payload_dict):,} payload flows")
            sc_cnn_class, sc_cnn_conf, _ = predict_cnn_scapy_aligned(
                scored, scapy_cnn, scapy_cnn_payload_dict, scapy_cnn_cal,
                args.chunk_size, RLF.SCAPY_CLIP_Z)
            scored["scapy_cnn_class"] = sc_cnn_class
            scored["scapy_cnn_conf"] = sc_cnn_conf

        if mirror_cnn is not None:
            mirror_cnn_model = mirror_cnn["model"]
            print(f"[eval] CNN mirror: loading payloads "
                  f"(seq_len={mirror_cnn_model.cnn_input_len})")
            if getattr(args, "zero_payloads", False):
                mirror_cnn_payload_dict, mirror_cnn_fids = {}, _flow_ids_from_df(scored)
            else:
                mirror_cnn_payload_dict, mirror_cnn_fids = build_sample_payloads(
                    scored, cnn_payload_csv, mirror_cnn_model.cnn_input_len, sample_packets)
            print(f"[eval] CNN mirror: {len(mirror_cnn_payload_dict):,} payload flows")
            # Copy carrying per-row payloads for the windower (never saved).
            cnn_scored = scored.copy()
            cnn_scored["_payload"] = [mirror_cnn_payload_dict.get(f)
                                      for f in mirror_cnn_fids]

        # Replay the sequence stack with the CNN mirror.
        if mirror_cnn is not None:
            cnn_scapy_class = sc_cnn_class if sc_cnn_class is not None else sc_class
            cnn_scapy_conf = sc_cnn_conf if sc_cnn_conf is not None else sc_conf
            (cnn_m_class, cnn_m_conf, cnn_m_group_key, cnn_m_group_n,
             cnn_m_group_srcs, cnn_gate_flag, cnn_f_class, cnn_f_conf,
             cnn_f_source, cnn_stack_stats) = run_sequence_stack(
                cnn_scored, cnn_scapy_class, cnn_scapy_conf, arts, args,
                routing_cfg, mirror_key="mirror_cnn")
            cnn_replay["full"] = (cnn_m_class, cnn_m_conf, cnn_m_group_key,
                                  cnn_f_class, cnn_f_conf, cnn_f_source,
                                  cnn_stack_stats)
            # Ablation A: CNN scapy + plain mirror.
            if scapy_cnn is not None:
                (_, _, _, _, _, _, plain_a_class, plain_a_conf,
                 plain_a_source, plain_a_stats) = run_sequence_stack(
                    scored, sc_cnn_class, sc_cnn_conf, arts, args, routing_cfg,
                    mirror_key="mirror")
                cnn_replay["cnn_scapy_plain_mirror"] = (plain_a_class, plain_a_conf,
                                                        plain_a_source, plain_a_stats)
            # Ablation B: plain scapy + CNN mirror (full = CNN scapy + CNN mirror,
            # so this replay reuses the same mirror pass with plain scapy classes).
            (_, _, _, _, _, _, plain_b_class, plain_b_conf,
             plain_b_source, plain_b_stats) = run_sequence_stack(
                cnn_scored, sc_class, sc_conf, arts, args, routing_cfg,
                mirror_key="mirror_cnn")
            cnn_replay["plain_scapy_cnn_mirror"] = (plain_b_class, plain_b_conf,
                                                    plain_b_source, plain_b_stats)
            # Persist the full CNN stack verdicts onto the scored frame.
            scored["mirror_cnn_class"] = cnn_replay["full"][0]
            scored["mirror_cnn_conf"] = cnn_replay["full"][1]
            scored["final_cnn_class"] = cnn_replay["full"][3]
            scored["final_cnn_conf"] = cnn_replay["full"][4]
            scored["final_cnn_source"] = cnn_replay["full"][5]

    scan_stats = None
    actor_final = None
    cfg_path = getattr(args, "scan_actor_config", None)
    if cfg_path:
        actor_final, scan_stats = score_scan_actor(scored, holdout, cfg_path, f_class)
        scored["final_class_with_actor"] = actor_final

    pred_path = out_dir / "predictions.parquet"
    scored.to_parquet(pred_path, index=False)

    proto = {
        "holdout": as_rel(holdout_path),
        "sample_manifest": as_rel(out_dir / "sample_manifest.json"),
        "predictions": as_rel(pred_path),
        "seed": args.seed,
        "scapy_model_dir": as_rel(Path(getattr(args, "scapy_model_dir", None) or RLF.SCAPY_BASELINE_MODEL_DIR)),
        "mirror_model": as_rel(Path(getattr(args, "mirror_model", None) or MIRROR_MODEL)),
        "routing_config": as_rel(Path(args.routing_config)) if getattr(args, "routing_config", None) else None,
        "scan_actor_config": as_rel(Path(cfg_path)) if cfg_path else None,
        "scapy_cnn_dir": as_rel(Path(args.scapy_cnn_dir)) if getattr(args, "scapy_cnn_dir", None) else None,
        "scapy_cnn_calibrator": as_rel(Path(args.scapy_cnn_calibrator)) if getattr(args, "scapy_cnn_calibrator", None) else None,
        "scapy_calibrator": as_rel(Path(args.scapy_calibrator)) if getattr(args, "scapy_calibrator", None) else None,
        "zero_payloads": bool(getattr(args, "zero_payloads", False)),
        "corrupt": getattr(args, "corrupt", None),
        "mirror_cnn": as_rel(Path(args.mirror_cnn)) if getattr(args, "mirror_cnn", None) else None,
        "payload_csv": as_rel(Path(getattr(args, "payload_csv", None) or DEFAULT_PAYLOAD_CSV)),
        "cnn_stack": cnn_replay.get("full", (None, None, None, None, None, None, None))[6]
        if cnn_replay.get("full") else None,
    }
    metrics = {}
    metrics["scapy_per_flow"] = score_row(
        "scapy_per_flow", scored["Label"].to_numpy(), sc_class,
        arts["scapy"]["labels"], out_dir, proto)
    metrics["tshark_per_flow"] = score_row(
        "tshark_per_flow", scored["Label"].to_numpy(), t_class,
        arts["tshark"]["labels"], out_dir, proto)
    metrics["dst_mirror_window_per_flow"] = score_row(
        "dst_mirror_window_per_flow", scored["Label"].to_numpy(), m_class,
        arts["mirror"]["labels"], out_dir, proto)

    win_df = mirror_window_level(scored, m_class, m_conf, m_group_key)
    metrics["dst_mirror_window_level"] = score_row(
        "dst_mirror_window_level", win_df["Label"].to_numpy(), win_df["pred"].to_numpy(),
        arts["mirror"]["labels"], out_dir, {**proto, "unit": "5s dst-cohort window"})

    final_labels = list(TAXONOMY_13) + [GATE_DISPLAY_CLASS]
    metrics["final_routed_per_flow"] = score_row(
        "final_routed_per_flow", scored["Label"].to_numpy(), f_class,
        final_labels, out_dir, {**proto, "routing_v2": True})

    # --- CNN metrics (opt-in) -------------------------------------------------
    if scapy_cnn is not None and sc_cnn_class is not None:
        metrics["scapy_cnn_per_flow"] = score_row(
            "scapy_cnn_per_flow", scored["Label"].to_numpy(), sc_cnn_class,
            arts["scapy_cnn"]["labels"], out_dir,
            {**proto, "cnn": True, "cnn_dir": as_rel(Path(scapy_cnn["cnn_dir"]))})
    if mirror_cnn is not None and cnn_replay.get("full"):
        cnn_m_class, cnn_m_conf, cnn_m_group_key, cnn_f_class, cnn_f_conf, cnn_f_source, cnn_stack_stats = cnn_replay["full"]
        metrics["dst_mirror_cnn_window_per_flow"] = score_row(
            "dst_mirror_cnn_window_per_flow", scored["Label"].to_numpy(), cnn_m_class,
            arts["mirror_cnn"]["labels"], out_dir,
            {**proto, "cnn": True, "cnn_mirror": as_rel(Path(mirror_cnn["cnn_path"]))})
        cnn_win_df = mirror_window_level(scored, cnn_m_class, cnn_m_conf, cnn_m_group_key)
        metrics["dst_mirror_cnn_window_level"] = score_row(
            "dst_mirror_cnn_window_level", cnn_win_df["Label"].to_numpy(), cnn_win_df["pred"].to_numpy(),
            arts["mirror_cnn"]["labels"], out_dir,
            {**proto, "cnn": True, "unit": "5s dst-cohort window"})
        if scapy_cnn is not None:
            metrics["final_routed_cnn_per_flow"] = score_row(
                "final_routed_cnn_per_flow", scored["Label"].to_numpy(), cnn_f_class,
                final_labels, out_dir, {**proto, "cnn": True, "routing_v2": True})
        if cnn_replay.get("cnn_scapy_plain_mirror"):
            pa_class, pa_conf, pa_source, _ = cnn_replay["cnn_scapy_plain_mirror"]
            metrics["final_routed_cnn_scapy_plain_mirror"] = score_row(
                "final_routed_cnn_scapy_plain_mirror", scored["Label"].to_numpy(), pa_class,
                final_labels, out_dir, {**proto, "cnn": True, "routing_v2": True})
        if cnn_replay.get("plain_scapy_cnn_mirror"):
            pb_class, pb_conf, pb_source, _ = cnn_replay["plain_scapy_cnn_mirror"]
            metrics["final_routed_plain_scapy_cnn_mirror"] = score_row(
                "final_routed_plain_scapy_cnn_mirror", scored["Label"].to_numpy(), pb_class,
                final_labels, out_dir, {**proto, "cnn": True, "routing_v2": True})

    fam = apply_scan_family_final(sc_class, m_class, m_conf, f_class, f_conf,
                                  f_source, routing_cfg)
    if fam is not None:
        fam_class, fam_conf, fam_source, fam_fired = fam
        scored["final_class_with_scan_family"] = fam_class
        scored["final_conf_with_scan_family"] = fam_conf
        scored["final_source_with_scan_family"] = fam_source
        print(f"[eval] scan-family verdict fired on {fam_fired:,} flows")
        metrics["final_with_scan_family_per_flow"] = score_row(
            "final_with_scan_family_per_flow", scored["Label"].to_numpy(), fam_class,
            final_labels + [SCAN_DISPLAY_CLASS], out_dir,
            {**proto, "routing_v2": True, "scan_family": True,
             "fired_flows": fam_fired})

    if actor_final is not None:
        metrics["final_with_actor_per_flow"] = score_row(
            "final_with_actor_per_flow", scored["Label"].to_numpy(), actor_final,
            final_labels, out_dir, {**proto, "routing_v2": True,
                                    "scan_actor": True})

    aggregate = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": proto,
        "holdout_counts": holdout["counts"],
        "sample_counts": sample_manifest["counts"],
        "validity": val_counts,
        "stack": stack_stats,
        "scan_actor": scan_stats,
        "models": {
            name: {
                "accuracy": m["accuracy"],
                "macro_f1": m["macro"]["f1"],
                "harmonized_macro13": m["harmonized_macro13"],
                "weighted_f1": m["weighted"]["f1"],
                "binary_attack_f1": m["binary"]["attack"]["f1"],
                "n_samples": m["n_samples"],
                "coverage": m["coverage"],
            }
            for name, m in metrics.items()
        },
        "rows": metrics,
    }
    dump_json(out_dir / "metrics.json", aggregate)
    report = write_report(out_dir, sample_manifest, metrics, stack_stats,
                          val_counts, holdout, proto)
    print(f"\n[eval] report: {report}")
    print(f"[eval] metrics: {out_dir / 'metrics.json'}")
    print(f"[eval] predictions: {pred_path}")
    return aggregate


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-holdout", help="create the versioned pcap-level holdout")
    b.add_argument("--source-manifest", default=str(SOURCE_MANIFEST))
    b.add_argument("--out", default=str(DEFAULT_HOLDOUT))
    b.add_argument("--seed-label", default=DEFAULT_SEED_LABEL)
    b.add_argument("--fraction", type=float, default=DEFAULT_HOLDOUT_FRACTION,
                   help="holdout percent (default 15)")
    b.add_argument("--min-per-class", type=int, default=DEFAULT_MIN_HOLDOUT_PER_CLASS)

    e = sub.add_parser("evaluate", help="evaluate deployed models on the holdout")
    e.add_argument("--holdout", default=str(DEFAULT_EVAL_HOLDOUT))
    e.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    e.add_argument("--cap-per-class", type=int, default=DEFAULT_CAP_PER_CLASS)
    e.add_argument("--seed", type=int, default=DEFAULT_SAMPLE_SEED)
    e.add_argument("--window-s", type=float, default=DEFAULT_WINDOW_S)
    e.add_argument("--max-window-flows", type=int, default=DEFAULT_MAX_WINDOW_FLOWS)
    e.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    e.add_argument("--scapy-model-dir", default=None,
                   help="optional retrained scapy artifact directory (e.g. scapy_model). "
                        "Omit for the deployed model.")
    e.add_argument("--mirror-model", default=None,
                   help="optional retrained mirror checkpoint (e.g. window_pcap_model_dst_cnn_v2.pth). "
                        "Omit for the deployed CNN mirror.")
    e.add_argument("--routing-config", default=None,
                   help="optional JSON from data_prep/tune_routing.py. "
                        "Omit for deployed routing defaults.")
    e.add_argument("--scan-actor-config", default=None,
                   help="optional WS4 M3 JSON (e.g. produced by data_prep/tune_routing.py). "
                        "Adds an opt-in pcap-level scan-actor row; default OFF.")
    e.add_argument("--labels", nargs="*", default=None,
                   help="optional subset of classes (smoke testing)")
    e.add_argument("--scapy-cnn-dir", default=None,
                   help="optional CNN scapy artifact directory (cnn_config.json + "
                        "model.pth). Adds CNN rows to the report.")
    e.add_argument("--scapy-cnn-calibrator", default=None,
                   help="optional path to a per-class Platt calibrator (.pkl) used "
                        "instead of the calibrator beside the CNN artifacts. Lets "
                        "an honestly-fitted calibrator (fit on captures disjoint "
                        "from the holdout) be applied to the holdout.")
    e.add_argument("--scapy-calibrator", default=None,
                   help="optional path to a temperature calibrator (.pkl) used "
                        "instead of the calibrator beside the plain artifacts. "
                        "Lets an honestly-fitted calibrator (fit on captures "
                        "disjoint from the holdout) be applied to the holdout.")
    e.add_argument("--mirror-cnn", default=None,
                   help="optional CNN window mirror checkpoint (window_mirror_cnn.py). "
                        "Adds CNN window rows to the report.")
    e.add_argument("--payload-csv", default=None,
                   help="payload CSV for CNN inference (default: ACI-IoT payload CSV)")
    e.add_argument("--sample-packets", type=int, default=0,
                   help="if >0, only process the first N payload CSV packets "
                        "(quick smoke tests)")
    e.add_argument("--zero-payloads", action="store_true",
                   help="force the payload source to empty (ablation: zeroes "
                        "the raw-payload branch of both CNN variants)")
    e.add_argument("--corrupt", default=None, choices=["zero", "random", "truncate", "flip"],
                   help="corrupt payloads before the payload branch (evasion "
                        "battery): zero, random, truncate, flip")
    e.add_argument("--no-sample-cache", action="store_true",
                   help="rebuild the deterministic sample every run instead of "
                        "reusing the cached sample parquet")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "build-holdout":
        build_holdout(args)
    elif args.cmd == "evaluate":
        evaluate(args)
    else:
        raise AssertionError(args.cmd)


if __name__ == "__main__":
    main()
