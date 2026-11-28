"""GBDT scan-actor detector fitted on train pcaps with mined hard negatives.

Weak labels use the dominant scan actor per pcap; high-cardinality negatives are oversampled.
A train-side disjoint split selects the threshold; the holdout is scored once.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_prep.heldout_sampling import (  # noqa: E402
    DEFAULT_HOLDOUT,
    internal_split,
    load_holdout,
)
from data_prep.scan_actor import (  # noqa: E402
    ACTOR_READ_COLS,
    build_actors,
)

SCAN_CLASSES = [
    "Port Scan", "OS Scan", "Vulnerability Scan", "Ping Sweep", "Host Discovery",
]
FLOOD_CLASSES = ["SYN Flood", "ICMP Flood", "DNS Flood", "UDP Flood"]

FEATURES = [
    "Protocol", "n_flows", "span_s", "rate", "n_dst", "n_port", "n_pair",
    "entropy_dst", "entropy_port", "top_port_share", "top_dst_share",
    "flows_per_dst", "longest_port_run", "syn_only_frac", "ack_frac",
    "rst_frac", "bwd_frac", "mean_duration", "mean_iat", "iat_cv",
    "mean_bytes_s", "mean_fwd_plen", "payload_len_mean", "entropy_mean",
    "http_frac", "dns_frac", "idle_mean", "n_fwd", "n_bwd",
]

HARD_MIN_PORTS = 10
HARD_MIN_DSTS = 25
HARD_DUPLICATES = 3


def _actor_bag(entries: list[dict], scan_labels: set[str],
               horizon_s: float, min_actor_flows: int) -> pd.DataFrame:
    """Build actor rows from TRAIN pcaps with weak pcap-level labels."""
    parts: list[pd.DataFrame] = []
    for i, e in enumerate(entries, 1):
        df = pd.read_parquet(e["fragment"], columns=ACTOR_READ_COLS)
        a = build_actors(df, horizon_s=horizon_s, min_actor_flows=min_actor_flows)
        if a.empty:
            continue
        if e["label"] in scan_labels:
            # Dominant actor: most flows, tie-broken by port cardinality.
            top = a.sort_values(["n_flows", "n_port"], ascending=False).iloc[0]
            a = a.loc[[top.name]].copy()
            a["y"] = 1
        else:
            a = a.copy()
            a["y"] = 0
        a["true_label"] = e["label"]
        a["pcap"] = e["pcap"]
        parts.append(a)
        if i % 300 == 0 or i == len(entries):
            print(f"    {i}/{len(entries)} train pcaps", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out["hard"] = ((out["n_port"] >= HARD_MIN_PORTS) |
                   (out["n_dst"] >= HARD_MIN_DSTS))
    return out


def _choose_threshold(y: np.ndarray, p: np.ndarray, hard: np.ndarray,
                      max_benign_fpr: float = 0.005) -> float:
    """Pick the threshold maximising F1 under a benign-FPR cap on the val bag."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        pred = p >= t
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        fn = int(np.sum(~pred & (y == 1)))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        fpr = fp / max(int(np.sum(y == 0)), 1)
        if fpr <= max_benign_fpr and f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def run(args: argparse.Namespace) -> dict:
    holdout = load_holdout(Path(args.holdout))
    val_rels = internal_split(holdout, args.val_fraction, "scan-actor-m1")
    files = holdout["files"]

    def entries(split: str) -> list[dict]:
        return [dict(e, _rel=rel) for rel, e in files.items()
                if e.get("split") == split and (split == "holdout" or rel not in val_rels)]

    train_all = entries("train")
    # Cap benign pcaps for runtime; keep every attack pcap.
    by_label: dict[str, list[dict]] = {}
    for e in train_all:
        by_label.setdefault(e["label"], []).append(e)
    train_entries = []
    for label, rows in by_label.items():
        if label == "Benign" and args.max_benign_train:
            rows = rows[:args.max_benign_train]
        train_entries.extend(rows)
    print(f"[m1] train {len(train_entries)} pcaps "
          f"(val {len(val_rels)} train-side pcaps excluded)", flush=True)

    print("[m1] building train actor bag", flush=True)
    train = _actor_bag(train_entries, set(SCAN_CLASSES),
                       args.horizon_s, args.min_actor_flows)
    # Oversample high-cardinality negatives: they are the confusing benign shapes.
    hard_neg = train[(train.y == 0) & train.hard]
    train_fit = pd.concat([train, *[hard_neg] * args.hard_duplicates],
                          ignore_index=True)
    print(f"[m1] fit bag: {int(train_fit.y.sum())} pos / "
          f"{int((train_fit.y == 0).sum())} neg "
          f"({len(hard_neg)} unique hard negatives x{args.hard_duplicates + 1})",
          flush=True)

    val_entries = [dict(files[rel], _rel=rel) for rel in sorted(val_rels)]
    print("[m1] building validation actor bag", flush=True)
    val = _actor_bag(val_entries, set(SCAN_CLASSES),
                     args.horizon_s, args.min_actor_flows)

    model = HistGradientBoostingClassifier(
        max_iter=args.max_iter, learning_rate=args.lr,
        max_leaf_nodes=31, min_samples_leaf=10,
        l2_regularization=1.0, class_weight="balanced",
        random_state=args.seed,
    )
    model.fit(train_fit[FEATURES], train_fit["y"].to_numpy())
    p_val = model.predict_proba(val[FEATURES])[:, 1]
    val["score"] = p_val
    # One dominant actor per validation pcap matches the evaluation unit.
    val_dom = (val.sort_values(["n_flows", "n_port"], ascending=False)
                  .groupby("pcap", as_index=False).head(1))
    threshold = _choose_threshold(
        val_dom["y"].to_numpy(), val_dom["score"].to_numpy(),
        val_dom["hard"].to_numpy())
    val_auc = float(roc_auc_score(val_dom["y"], val_dom["score"]))
    print(f"[m1] val dominant-actor AUC {val_auc:.4f}, threshold {threshold:.2f}",
          flush=True)

    # Reuse cached holdout actors so scores use identical rows.
    cache = Path(args.holdout_actors)
    if cache.exists():
        hold = pd.read_parquet(cache)
        print(f"[m1] loaded {len(hold):,} holdout actors from {cache.name}", flush=True)
    else:
        hold_actors = []
        for e in entries("holdout"):
            df = pd.read_parquet(e["fragment"], columns=ACTOR_READ_COLS)
            a = build_actors(df, horizon_s=args.horizon_s,
                             min_actor_flows=args.min_actor_flows)
            if not a.empty:
                hold_actors.append(a)
        hold = pd.concat(hold_actors, ignore_index=True)

    p_hold = model.predict_proba(hold[FEATURES])[:, 1]
    hold["score"] = p_hold
    hold["detected"] = p_hold >= threshold
    hold["true_label"] = hold["label"]

    # Score one dominant actor per pcap, matching the fitting labels; counting
    # every background host as positive would change the task.
    dominant = (hold.sort_values(["n_flows", "n_port"], ascending=False)
                    .groupby("pcap", as_index=False).head(1).copy())
    y_dom = dominant.label.isin(SCAN_CLASSES).astype(int).to_numpy()
    dominant_auc = float(roc_auc_score(y_dom, dominant.score.to_numpy()))
    dominant_pr_auc = float(average_precision_score(
        y_dom, dominant.score.to_numpy()))
    dominant_recall = float(
        ((dominant.detected.to_numpy()) & (y_dom == 1)).sum() / max(y_dom.sum(), 1))

    per_class = []
    for cls in SCAN_CLASSES + FLOOD_CLASSES + ["Benign"]:
        s = hold[hold.label == cls]
        if s.empty:
            continue
        per_class.append({
            "class": cls,
            "actors": len(s),
            "actors_detected": int(s.detected.sum()),
            "actor_recall": float(s.detected.mean()),
            "mean_score": float(s.score.mean()),
            "max_score": float(s.score.max()),
        })

    flagged = hold[hold.detected]
    tp = int(flagged.label.isin(SCAN_CLASSES).sum())
    benign = hold[hold.label == "Benign"]
    floods = hold[hold.label.isin(FLOOD_CLASSES)]
    summary = {
        "dominant_actor_auc": dominant_auc,
        "dominant_actor_pr_auc": dominant_pr_auc,
        "dominant_actor_recall": dominant_recall,
        "val_auc": val_auc,
        "threshold": threshold,
        "actor_precision_scan_vs_all": tp / len(flagged) if len(flagged) else 0.0,
        "flagged_actors": len(flagged),
        "true_scan_actors_flagged": tp,
        "benign_actor_fpr": float(benign.detected.mean()),
        "flood_actor_fpr": float(floods.detected.mean()),
    }

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hold.to_parquet(out / "holdout_actor_scores.parquet", index=False)
    import joblib
    joblib.dump({"model": model, "features": FEATURES,
                 "threshold": threshold}, out / "model.joblib")
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "holdout": str(Path(args.holdout).relative_to(ROOT)),
        "params": vars(args),
        "fit": {"positives": int(train_fit.y.sum()),
                "negatives": int((train_fit.y == 0).sum()),
                "unique_hard_negatives": len(hard_neg),
                "val_pcaps": len(val_rels)},
        "summary": summary,
        "per_class": per_class,
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    (out / "report.md").write_text(_report(result))
    return result


def _report(result: dict) -> str:
    s = result["summary"]
    f = result["fit"]
    lines = [
        "# WS4 M1 — GBDT scan-actor detector with hard negatives",
        "",
        f"Generated {result['generated_at']}. Fit on TRAIN pcaps only "
        f"({f['positives']} positive actors, {f['negatives']} negatives incl. "
        f"{f['unique_hard_negatives']} unique hard negatives), with "
        f"{f['val_pcaps']} train-side pcaps reserved for threshold selection. "
        "The versioned holdout was scored once.",
        "",
        f"Headline: holdout dominant-actor AUC {s['dominant_actor_auc']:.4f} · "
        f"PR-AUC {s['dominant_actor_pr_auc']:.4f} · dominant recall "
        f"{s['dominant_actor_recall']:.3f} · precision "
        f"{s['actor_precision_scan_vs_all']:.3f} · benign actor FPR "
        f"{s['benign_actor_fpr']:.4f} · flood actor FPR "
        f"{s['flood_actor_fpr']:.4f} · threshold {s['threshold']:.2f} "
        f"(train-side val AUC {s['val_auc']:.4f}).",
        "",
        "| True class | Actors | Detected | Actor recall | Mean score | Max score |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in result["per_class"]:
        lines.append(
            f"| {r['class']} | {r['actors']:,} | {r['actors_detected']:,} | "
            f"{r['actor_recall']:.3f} | {r['mean_score']:.3f} | {r['max_score']:.3f} |"
        )
    lines += [
        "",
        "Weak labels come from the dominant actor of each TRAIN scan pcap; "
        "other actors in those pcaps are excluded rather than mislabelled. "
        "M1 detects *scan actors*, not subtypes — M2 adds the subtype head.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--holdout", default=str(DEFAULT_HOLDOUT))
    ap.add_argument("--out-dir",
                    default=str(ROOT / "Datasets" / "outputs" / "scan_actor_v14" / "m1"))
    ap.add_argument("--holdout-actors",
                    default=str(ROOT / "Datasets" / "outputs" / "scan_actor_v14" /
                                "m0_full" / "actors.parquet"))
    ap.add_argument("--horizon-s", type=float, default=60.0)
    ap.add_argument("--min-actor-flows", type=int, default=5)
    ap.add_argument("--val-fraction", type=float, default=0.10)
    ap.add_argument("--max-benign-train", type=int, default=800)
    ap.add_argument("--hard-duplicates", type=int, default=3)
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    result = run(args)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
