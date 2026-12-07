#!/usr/bin/env python3
"""Derive the router trust policy from train-pool data only.

Never tunes on the evaluation holdout; writes an opt-in ``artifacts/flow_model/routing.json``.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
import sys
sys.path.insert(0, str(ROOT))

from data_prep.flood_gate import FloodGate, FloodGateConfig  # noqa: E402
from data_prep.heldout_sampling import internal_split  # noqa: E402
from eval_pcap_flows import (  # noqa: E402
    DATA, DEFAULT_CHUNK_SIZE, DEFAULT_MAX_WINDOW_FLOWS, DEFAULT_PAYLOAD_CSV,
    DEFAULT_SAMPLE_SEED, DEFAULT_WINDOW_S, build_sample, build_sample_payloads,
    load_artifacts, load_json, predict_chunk_aligned, run_sequence_stack,
    valid_mask,
)
import run_live_flows as RLF  # noqa: E402
from taxonomy import SCAN_CLASSES, TAXONOMY_13  # noqa: E402

DEFAULT_OUT = ARTIFACTS / "flow_model" / "routing.json"
GATE_GRID = [50, 100, 250, 500, 1000]
FAMILY_GRID = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
# The mirror's fitted temperature vector changes its confidence scale, so
# retune the override bar on the train-side validation slice, never on eval.
MIRROR_GRID = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99]
DEFAULT_MIRROR_THRESHOLD = 0.85
FLOOD_CLASSES = {"SYN Flood", "ICMP Flood", "DNS Flood", "UDP Flood", "Slowloris"}


def f1(y_true: np.ndarray, y_pred: np.ndarray, label: str) -> tuple[float, int, int]:
    t, p = y_true == label, y_pred == label
    tp = int((t & p).sum())
    n_pred, n_true = int(p.sum()), int(t.sum())
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_true if n_true else 0.0
    return (2 * prec * rec / (prec + rec) if prec + rec else 0.0), n_pred, n_true


def tune_gate(df, pf_class: np.ndarray, min_flows_grid: list[int], window_s: float) -> tuple[dict, list[dict]]:
    true = df["Label"].to_numpy(dtype=object)
    pf_benign = np.array([str(c) == "Benign" for c in pf_class])
    rows = []
    for mf in min_flows_grid:
        gate = FloodGate(FloodGateConfig(window_s=window_s, min_flows=mf))
        flags = np.zeros(len(df), dtype=bool)
        for pcap, group in df.groupby("_pcap", sort=False):
            gate.reset()
            for pos, row in group.sort_values(["_t0", "_row_id"]).iterrows():
                f = row.to_dict()
                gate.update(f, flow_id=int(pos))
                flags[int(pos)] = bool(gate.is_flagged(int(pos)))
        relevant = flags & pf_benign
        false_alarm = int((relevant & (true == "Benign")).sum())
        rescued = int((relevant & (true != "Benign")).sum())
        denom = int(pf_benign.sum())
        far = false_alarm / denom if denom else 0.0
        rows.append({"min_flows": mf, "flagged": int(flags.sum()),
                     "benign_false_alarms": false_alarm,
                     "attack_rescues": rescued,
                     "false_alarm_rate": round(far, 5)})

    # Prefer near-zero Benign false alarms; among those keep any rescue signal,
    # else the most conservative value.
    clean = [r for r in rows if r["false_alarm_rate"] <= 0.01]
    if clean:
        best = max(clean, key=lambda r: (r["attack_rescues"] > 0, -r["min_flows"]))
    else:
        best = max(rows, key=lambda r: r["min_flows"])
    return {"window_s": window_s, "min_flows": best["min_flows"]}, rows


def tune_mirror_threshold(true: np.ndarray, m_class, m_conf, avail: np.ndarray,
                          trusted: list[str], min_precision: float,
                          min_support: int) -> tuple[float, list[dict], dict]:
    """Pick the override bar on calibrated mirror confidences.

    Calibration shifts confidence scales, so the bar must be reselected on
    calibrated scores; choose the highest-precision supported value.
    """
    if not trusted:
        return DEFAULT_MIRROR_THRESHOLD, [], {"enabled": False}
    mc = np.asarray(m_class, dtype=object)
    mf = np.asarray(m_conf, dtype=float)
    rows = []
    for t in MIRROR_GRID:
        fired = avail & np.isin(mc, list(trusted)) & (mc != "Benign") & (mf >= t)
        n = int(fired.sum())
        correct = int((true[fired] == mc[fired]).sum())
        rows.append({
            "threshold": t,
            "fired": n,
            "precision": round(correct / n, 4) if n else 0.0,
            "wrong": n - correct,
        })
    supported = [r for r in rows if r["fired"] >= min_support]
    if supported:
        best_prec = max(r["precision"] for r in supported)
        near = [r for r in supported if r["precision"] >= best_prec - 0.001]
        chosen = min(near, key=lambda r: r["threshold"])["threshold"]
    else:
        chosen = DEFAULT_MIRROR_THRESHOLD
    ok = [r for r in supported if r["precision"] >= min_precision]
    return float(chosen), rows, {
        "enabled": bool(ok),
        "min_precision": min_precision,
        "min_support": min_support,
        "grid": rows,
        "fallback": DEFAULT_MIRROR_THRESHOLD,
    }


def tune_scan_family(true: np.ndarray, m_class, m_conf, avail: np.ndarray,
                     pf_class, trusted: list[str], mirror_threshold: float,
                     min_precision: float, min_support: int) -> dict:
    """Pick a confidence bar for a family-level ``Scan`` verdict.

    Only used when the per-flow model says Benign: that is the sole case a scan window
    adds evidence, and it avoids Slowloris false alarms. Take the lowest qualifying bar.
    """
    scan = list(SCAN_CLASSES)
    y_scan = np.isin(true, scan)
    mc = np.asarray(m_class, dtype=object)
    mf = np.asarray(m_conf, dtype=float)
    pf = np.asarray(pf_class, dtype=object)
    no_competitor = (pf == "Benign")
    # Mirror-trusted sub-types are already counted; leave them alone as scan_family_fires() does.
    not_already_trusted = ~np.isin(mc, list(trusted)) | (mf < mirror_threshold)
    guard = no_competitor & not_already_trusted
    n_true = int(y_scan.sum())

    def grid(guard: np.ndarray) -> list[dict]:
        rows = []
        for t in FAMILY_GRID:
            pred = np.isin(mc, scan) & (mf >= t) & avail & guard
            fired = int(pred.sum())
            tp = int((pred & y_scan).sum())
            rows.append({
                "threshold": t,
                "fired": fired,
                "precision": round(tp / fired, 4) if fired else 0.0,
                "recall": round(tp / n_true, 4) if n_true else 0.0,
                "benign_false_alarms": int((pred & (true == "Benign")).sum()),
                "flood_false_alarms": int((pred & np.isin(true, list(FLOOD_CLASSES))).sum()),
                "other_false_alarms": int((pred & ~y_scan & (true != "Benign")
                                           & ~np.isin(true, list(FLOOD_CLASSES))).sum()),
            })
        return rows

    unguarded = grid(np.ones(len(true), dtype=bool))
    guarded = grid(guard)
    ok = [r for r in guarded
          if r["precision"] >= min_precision and r["fired"] >= min_support]
    chosen = min(ok, key=lambda r: r["threshold"])["threshold"] if ok else None
    return {
        "enabled": chosen is not None,
        "classes": scan,
        "display_class": "Scan",
        "threshold": chosen,
        "min_precision": min_precision,
        "min_support": min_support,
        "require_no_competing_call": True,
        "grid": guarded,
        "grid_unguarded": unguarded,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--holdout", default=str(DATA / "eval_holdout_v2.json"))
    # Deployed-stack defaults: RLF.SCAPY_MODEL_DIR / RLF.MIRROR_MODEL are the
    # runtime's deployed CNN artifacts. Plain-stack tuning remains available by
    # passing explicit flags (CNN dirs auto-detect; an empty --mirror-cnn falls
    # back to the plain GRU mirror).
    ap.add_argument("--scapy-model-dir", default=str(RLF.SCAPY_MODEL_DIR))
    ap.add_argument("--mirror-cnn", default=str(RLF.MIRROR_MODEL),
                    help="deployed CNN window mirror tuned against; pass an empty "
                         "string to fall back to the plain GRU mirror")
    ap.add_argument("--mirror-model", default=None,
                    help="plain GRU mirror checkpoint; only consulted when "
                         "--mirror-cnn is empty")
    ap.add_argument("--payload-csv", default=str(DEFAULT_PAYLOAD_CSV),
                    help="payload CSV fallback for flows whose fragment lacks "
                         "the _payload_bytes column")
    ap.add_argument("--cap-per-class", type=int, default=2_000)
    ap.add_argument("--seed", type=int, default=DEFAULT_SAMPLE_SEED + 2)
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    ap.add_argument("--window-s", type=float, default=DEFAULT_WINDOW_S)
    ap.add_argument("--max-window-flows", type=int, default=DEFAULT_MAX_WINDOW_FLOWS)
    ap.add_argument("--gate-window-s", type=float, default=30.0)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--scan-family-min-precision", type=float, default=0.95,
                    help="precision floor for a family-level Scan verdict, "
                         "selected on the train-side validation slice")
    ap.add_argument("--scan-family-min-support", type=int, default=50,
                    help="minimum fired rows for a family threshold to qualify")
    ap.add_argument("--mirror-min-precision", type=float, default=0.95,
                    help="precision floor for a calibrated L2 override bar")
    ap.add_argument("--mirror-min-support", type=int, default=50,
                    help="minimum fired rows for an L2 override bar to qualify")
    ap.add_argument("--enable-scan-family", action="store_true",
                    help="deploy the opt-in counted Scan-family verdict. OFF by "
                         "default: the grid is still recorded for reproducibility, "
                         "but the deployed config keeps it disabled.")
    ap.add_argument("--val-fraction", type=float, default=0.10)
    ap.add_argument("--val-seed-label", default="tune-v13",
                    help="must match the scapy trainer's internal validation "
                         "slice so tuning pcaps were never trained on")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()

    if not Path(a.holdout).exists():
        raise SystemExit(
            f"Holdout manifest not found: {a.holdout}. The deployed holdout is "
            f"Datasets/eval_holdout_v2.json; pass --holdout <path> to override."
        )
    holdout = load_json(Path(a.holdout))
    # Tune on the pcap-disjoint train-side validation slice: models never trained on
    # these pcaps, and the evaluation holdout stays untouched.
    val_pcaps = internal_split(holdout, a.val_fraction, a.val_seed_label)
    tune = {k: v for k, v in holdout.items() if k != "files"}
    # Present validation pcaps as "holdout" so build_sample selects them, tagged with their true source.
    tune["files"] = {
        p: {**e, "split": "holdout", "tuning_source_split": "train-validation"}
        for p, e in holdout["files"].items() if p in val_pcaps
    }
    print(f"[tune] tuning on {len(tune['files'])} pcap-disjoint validation "
          f"pcaps (train side; evaluation holdout excluded)")

    arts = load_artifacts(argparse.Namespace(scapy_model_dir=a.scapy_model_dir,
                                             mirror_model=a.mirror_model,
                                             mirror_cnn=a.mirror_cnn or None))
    mirror_key = "mirror_cnn" if a.mirror_cnn else "mirror"
    sample_args = argparse.Namespace(
        labels=None, seed=a.seed, cap_per_class=a.cap_per_class,
        window_s=a.window_s, max_window_flows=a.max_window_flows,
        holdout=a.holdout, mirror_cnn=a.mirror_cnn or None,
        payload_csv=a.payload_csv,
    )
    sample_df, manifest = build_sample(tune, arts, sample_args)
    valid, validity = valid_mask(sample_df, arts)
    scored = sample_df.loc[valid].copy().reset_index(drop=True)
    print(f"[tune] scored rows: {len(scored):,}")

    # CNN mirror replay consumes per-flow payloads (same pattern as evaluate()):
    # fragment's _payload_bytes column when present, payload CSV otherwise. The
    # tensor _payload column stays off the per-flow scoring frame: the CNN
    # predictor's df.replace() cannot compare tensor cells.
    stack_df = scored
    if mirror_key == "mirror_cnn":
        mirror_seq_len = int(getattr(arts["mirror_cnn"]["model"], "cnn_input_len", 0) or 512)
        payload_dict, p_fids = build_sample_payloads(scored, a.payload_csv, mirror_seq_len, 0)
        print(f"[tune] CNN mirror: {len(payload_dict):,} payload flows (seq_len={mirror_seq_len})")
        stack_df = scored.copy()
        stack_df["_payload"] = [payload_dict.get(f) for f in p_fids]

    # Match the deployed stack: the per-class scapy fit changes argmax, so the
    # uniform-T fallback would describe a different model.
    scapy_cal = RLF.load_scapy_calibrator(a.scapy_model_dir)
    sc_class, sc_conf, _ = predict_chunk_aligned(
        scored, arts["scapy"], scapy_cal, a.chunk_size, RLF.SCAPY_NEUTRAL_COLS)
    (m_class, m_conf, _gk, _gn, _gs, _flag, _fc, _fconf, _fs,
     stack_stats) = run_sequence_stack(stack_df, sc_class, sc_conf, arts,
                                       sample_args, None, mirror_key=mirror_key)

    true = scored["Label"].to_numpy(dtype=object)
    avail = np.array([c is not None for c in m_class])
    evidence = {}
    trusted = []
    for cls in TAXONOMY_13:
        pf_f1, _, n_true = f1(true[avail], np.asarray(sc_class, dtype=object)[avail], cls)
        mir_f1, mir_pred, _ = f1(true[avail], np.asarray(m_class, dtype=object)[avail], cls)
        gain = mir_f1 - pf_f1
        take = gain >= a.margin and mir_pred >= 50 and mir_f1 >= 0.5
        evidence[cls] = {
            "per_flow_f1": round(pf_f1, 4),
            "mirror_f1": round(mir_f1, 4),
            "gain": round(gain, 4),
            "mirror_pred_count": mir_pred,
            "true_support": n_true,
            "trusted": bool(take),
        }
        if take:
            trusted.append(cls)
        print(f"  {cls:<22} pf={pf_f1:.3f} mirror={mir_f1:.3f} "
              f"gain={gain:+.3f} n_pred={mir_pred:>5} -> "
              f"{'TRUST' if take else 'per-flow'}")

    gate_cfg, gate_rows = tune_gate(scored, sc_class, GATE_GRID, a.gate_window_s)
    print(f"[tune] gate: {gate_cfg}")

    mirror_threshold, mirror_rows, mirror_tune = tune_mirror_threshold(
        true, m_class, m_conf, avail, trusted,
        a.mirror_min_precision, a.mirror_min_support)
    print(f"[tune] mirror threshold: {mirror_threshold} "
          f"(qualified={mirror_tune['enabled']})")
    for r in mirror_rows:
        print(f"    th={r['threshold']:<6} fired={r['fired']:>6} "
              f"precision={r['precision']:.4f} wrong={r['wrong']:>5}")

    family = tune_scan_family(true, m_class, m_conf, avail,
                              sc_class, trusted, mirror_threshold,
                              a.scan_family_min_precision,
                              a.scan_family_min_support)
    # Record the grid, but deploy the family verdict only when explicitly requested.
    family["deployed"] = bool(a.enable_scan_family)
    family["enabled"] = bool(a.enable_scan_family and family["enabled"])
    print(f"[tune] scan family: measured={family['threshold']} "
          f"deployed={family['enabled']} (pass --enable-scan-family to opt in)")

    holdout_path = Path(a.holdout).resolve()
    try:
        holdout_rel = str(holdout_path.relative_to(ROOT))
    except ValueError:
        holdout_rel = str(holdout_path)  # manifest outside the repo: record absolute
    cfg = {
        "version": 13,
        "derived_from": {
            "holdout": holdout_rel,
            "split_used": "pcap-disjoint train-side validation slice "
                          "(models never trained on these pcaps; evaluation "
                          "holdout never used for fitting)",
            "n_tuning_pcaps": len(tune["files"]),
            "n_tuning_rows": int(len(scored)),
            "val_fraction": a.val_fraction,
            "val_seed_label": a.val_seed_label,
            "seed": a.seed,
            "cap_per_class": a.cap_per_class,
            "margin": a.margin,
        },
        "trusted_classes": trusted,
        "mirror_threshold": mirror_threshold,
        "mirror_threshold_tuning": mirror_tune,
        "scan_family": family,
        "gate": gate_cfg,
        "evidence": evidence,
        "gate_grid": gate_rows,
        "stack_stats": stack_stats,
        "coverage": validity,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.parent.resolve() == (ARTIFACTS / "flow_model").resolve() and out.exists():
        bak = out.with_name(f"{out.name}.bak-{time.strftime('%Y%m%dT%H%M%S')}")
        shutil.copy2(out, bak)
        print(f"  backed up existing {out.name} -> {bak.name}")
    out.write_text(json.dumps(cfg, indent=2, default=str) + "\n")
    print(f"[tune] trusted={trusted}")
    print(f"[tune] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
