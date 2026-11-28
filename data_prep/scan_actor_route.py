"""Opt-in pcap-level scan-actor routing for evaluation only.

Detectors use 60s actor features from the full fragment and return one verdict
per pcap; the deployed routing stack is untouched.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from data_prep.scan_actor import ACTOR_READ_COLS, build_actors

ROOT = Path(__file__).resolve().parents[1]


def load_scan_actor_config(path: Path | str) -> dict:
    cfg = json.loads(Path(path).read_text())
    required = {"detector", "subtype_head", "allowed_subtypes",
                "min_confidence", "min_gated_actors"}
    missing = required - set(cfg)
    if missing:
        raise ValueError(f"scan-actor config missing keys: {sorted(missing)}")
    allowed = set(cfg["allowed_subtypes"])
    unknown = allowed - {"Port Scan", "Ping Sweep", "OS Scan",
                         "Vulnerability Scan", "Host Discovery"}
    if unknown:
        raise ValueError(f"unknown allowed_subtypes: {sorted(unknown)}")
    return cfg


def load_scan_actor_artifacts(cfg: dict) -> dict:
    detector = joblib.load(ROOT / cfg["detector"])
    head_art = joblib.load(ROOT / cfg["subtype_head"])
    return {
        "detector_model": detector["model"],
        "gate_threshold": float(detector["threshold"]),
        "head": head_art["head"],
        "subtypes": list(head_art["subtypes"]),
        "features": list(head_art["features"]),
    }


def pcap_verdict(fragment: Path | str, artifacts: dict, cfg: dict,
                 base_class: str | None = None) -> dict:
    """Return the detector/subtype verdict for one pcap fragment.

    Keys: detected, subtype, confidence, n_actors, n_gated, gate_threshold.
    """
    import pandas as pd

    features = artifacts["features"]
    subtypes = artifacts["subtypes"]
    df = pd.read_parquet(fragment, columns=ACTOR_READ_COLS)
    actors = build_actors(
        df, horizon_s=float(cfg.get("horizon_s", 60.0)),
        min_actor_flows=int(cfg.get("min_actor_flows", 5)))
    out = {
        "detected": False, "subtype": None, "confidence": 0.0,
        "n_actors": len(actors), "n_gated": 0,
        "gate_threshold": artifacts["gate_threshold"],
    }
    if actors.empty:
        return out

    p = artifacts["detector_model"].predict_proba(actors[features])[:, 1]
    gated = actors[p >= artifacts["gate_threshold"]]
    out["detected"] = len(gated) > 0
    out["n_gated"] = len(gated)
    if gated.empty:
        return out

    probs = artifacts["head"].predict_proba(gated[features])
    aligned = np.zeros((len(probs), len(subtypes)))
    for j, c in enumerate(artifacts["head"].classes_):
        idx = int(c) if isinstance(c, (int, np.integer)) else subtypes.index(c)
        aligned[:, idx] = probs[:, j]
    pooled = aligned.mean(axis=0)
    best = int(pooled.argmax())
    name = subtypes[best]
    conf = float(pooled[best])
    out["confidence"] = conf
    if (len(gated) >= int(cfg["min_gated_actors"]) and
            conf >= float(cfg["min_confidence"]) and
            name in set(cfg["allowed_subtypes"])):
        # The subtype head cannot arbitrate scan-vs-scan; when enabled, recover
        # only scans the per-flow namer missed, not rename an existing subtype.
        if cfg.get("only_when_base_not_scan", False):
            from taxonomy import SCAN_CLASSES
            if base_class in set(SCAN_CLASSES):
                return out
        out["subtype"] = name
    return out
