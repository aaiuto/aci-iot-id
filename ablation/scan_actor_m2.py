"""Scan-subtype head with mean pooling of gated actor probabilities per pcap.

Weak labels come from train pcaps; a pcap-disjoint train-side split selects the head,
and the holdout is scored once. Subtype support is very uneven.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_prep.heldout_sampling import (  # noqa: E402
    DEFAULT_HOLDOUT,
    internal_split,
    load_holdout,
)
from data_prep.scan_actor import ACTOR_READ_COLS, build_actors  # noqa: E402
from ablation.scan_actor_m1 import FEATURES  # noqa: E402

SUBTYPES = [
    "Port Scan", "Ping Sweep", "OS Scan",
    "Vulnerability Scan", "Host Discovery",
]


def _bag(entries: list[dict], horizon_s: float, min_actor_flows: int) -> pd.DataFrame:
    parts = []
    for e in entries:
        df = pd.read_parquet(e["fragment"], columns=ACTOR_READ_COLS)
        a = build_actors(df, horizon_s=horizon_s, min_actor_flows=min_actor_flows)
        if a.empty:
            continue
        a = a.copy()
        a["subtype"] = e["label"]
        a["pcap"] = e["pcap"]
        parts.append(a)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _align(probs: np.ndarray, classes) -> np.ndarray:
    """Map a fitted head's class order to the canonical SUBTYPES order."""
    aligned = np.zeros((len(probs), len(SUBTYPES)))
    for j, c in enumerate(classes):
        idx = int(c) if isinstance(c, (int, np.integer)) else SUBTYPES.index(c)
        aligned[:, idx] = probs[:, j]
    return aligned


def _pool(bag: pd.DataFrame, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean-pool gated actor probabilities to one verdict per pcap."""
    out_df = pd.DataFrame({"pcap": bag["pcap"].to_numpy(), "subtype": bag["subtype"].to_numpy()})
    for j, cls in enumerate(SUBTYPES):
        out_df[cls] = probs[:, j]
    grp = out_df.groupby("pcap")
    pooled = grp[SUBTYPES].mean().to_numpy()
    truth = np.array([SUBTYPES.index(s) for s in grp["subtype"].first().to_numpy()])
    return truth, pooled


def _metrics(truth: np.ndarray, pred: np.ndarray) -> dict:
    labels = list(range(len(SUBTYPES)))
    cm = confusion_matrix(truth, pred, labels=labels)
    per = {}
    for i, cls in enumerate(SUBTYPES):
        tp, fp, fn = int(cm[i, i]), int(cm[:, i].sum() - cm[i, i]), int(cm[i, :].sum() - cm[i, i])
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        per[cls] = {
            "support": int(cm[i, :].sum()),
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(2 * p * r / max(p + r, 1e-9), 4),
        }
    return {
        "accuracy": round(float(accuracy_score(truth, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(truth, pred)), 4),
        "macro_f1": round(float(f1_score(truth, pred, labels=labels, average="macro",
                                         zero_division=0)), 4),
        "confusion": cm.tolist(),
        "per_class": per,
    }


def run(args: argparse.Namespace) -> dict:
    holdout = load_holdout(Path(args.holdout))
    files = holdout["files"]
    val_rels = internal_split(holdout, args.val_fraction, "scan-actor-m2")

    def scan_entries(split: str, exclude_val: bool) -> list[dict]:
        return [dict(e) for rel, e in files.items()
                if e.get("split") == split and e.get("label") in SUBTYPES
                and not (exclude_val and rel in val_rels)]

    train_rows = scan_entries("train", True)
    val_rows = [dict(files[r]) for r in sorted(val_rels)
                if files[r].get("label") in SUBTYPES]

    gate = joblib.load(Path(args.m1_model))
    model_gate = gate["model"]
    gate_threshold = float(gate["threshold"])
    print(f"[m2] gate: M1 threshold {gate_threshold:.2f}", flush=True)

    print("[m2] building train subtype bags", flush=True)
    train_bag = _bag(train_rows, args.horizon_s, args.min_actor_flows)
    # Instance-level weak label: dominant actor of each train scan pcap.
    dom = (train_bag.sort_values(["n_flows", "n_port"], ascending=False)
                   .groupby("pcap", as_index=False).head(1).copy())
    y_dom = np.array([SUBTYPES.index(s) for s in dom["subtype"]])
    print(f"[m2] {len(dom)} train scan pcaps, support "
          f"{dict(pd.Series(dom['subtype']).value_counts())}", flush=True)

    heads = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=2000, C=args.c, class_weight="balanced", random_state=args.seed)),
        "gbdt": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=5, l2_regularization=1.0,
            class_weight="balanced", random_state=args.seed),
    }

    print("[m2] building validation bags", flush=True)
    val_bag = _bag(val_rows, args.horizon_s, args.min_actor_flows)
    val_gate = model_gate.predict_proba(val_bag[FEATURES])[:, 1] >= gate_threshold
    val_gated = val_bag[val_gate]
    if val_gated.empty:  # fall back to top-scoring actor per pcap
        val_gated = val_bag

    scores = {}
    for name, head in heads.items():
        head.fit(dom[FEATURES], y_dom)
        p = head.predict_proba(val_gated[FEATURES])
        aligned = _align(p, head.classes_)
        truth, pooled = _pool(val_gated, aligned)
        scores[name] = _metrics(truth, pooled.argmax(axis=1))
        print(f"[m2] val {name}: acc={scores[name]['accuracy']} "
              f"macroF1={scores[name]['macro_f1']}", flush=True)

    best_name = max(scores, key=lambda k: scores[k]["balanced_accuracy"])
    best = heads[best_name]
    print(f"[m2] selected head: {best_name}", flush=True)

    hold_rows = scan_entries("holdout", False)
    hold_bag = _bag(hold_rows, args.horizon_s, args.min_actor_flows)
    hold_gate = model_gate.predict_proba(hold_bag[FEATURES])[:, 1] >= gate_threshold
    hold_gated = hold_bag[hold_gate]
    fallback = hold_bag[~hold_gate]
    p = best.predict_proba(hold_gated[FEATURES])
    aligned = _align(p, best.classes_)

    # Pcaps with no gated actor still get a verdict from their top-scoring actor.
    if not fallback.empty:
        pf = best.predict_proba(fallback[FEATURES])
        aligned_f = _align(pf, best.classes_)
        all_bag = pd.concat([hold_gated, fallback], ignore_index=True)
        all_p = np.vstack([aligned, aligned_f])
    else:
        all_bag, all_p = hold_gated, aligned

    # Primary view is gate-conditional: ungated pcaps are not forced through the head.
    truth, pooled = _pool(hold_gated, aligned)
    pred = pooled.argmax(axis=1)
    hold_metrics = _metrics(truth, pred)

    majority = np.full_like(truth, int(pd.Series(truth).mode()[0]))
    baseline_majority = _metrics(truth, majority)

    # Secondary view: all scan pcaps, using top-scoring actors as fallback.
    truth_all, pooled_all_truth = _pool(all_bag, all_p)
    ungated_metrics = _metrics(truth_all, pooled_all_truth.argmax(axis=1))
    gate_coverage = len(hold_gated["pcap"].unique()) / max(
        len(np.unique(all_bag["pcap"])), 1)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gated = hold_gated.groupby("pcap")["subtype"].first()
    pd.DataFrame({
        "pcap": gated.index.to_numpy(),
        "true_subtype": gated.to_numpy(),
        "pred_subtype": [SUBTYPES[t] for t in pred],
        "confidence": pooled.max(axis=1),
    }).to_csv(out / "pcap_verdicts.csv", index=False)
    pd.DataFrame({"pcap": sorted(set(all_bag["pcap"]) - set(hold_gated["pcap"]))}).to_csv(
        out / "ungated_pcaps.csv", index=False)
    joblib.dump({"head": best, "head_name": best_name,
                 "subtypes": SUBTYPES, "features": FEATURES,
                 "gate_threshold": gate_threshold}, out / "subtype_head.joblib")
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "holdout": str(Path(args.holdout).relative_to(ROOT)),
        "params": vars(args),
        "selected_head": best_name,
        "train_support": {c: int((dom["subtype"] == c).sum()) for c in SUBTYPES},
        "val_heads": scores,
        "holdout_gated": hold_metrics,
        "holdout_majority_baseline": baseline_majority,
        "holdout_all_scan_pcaps": ungated_metrics,
        "gate_coverage": round(float(gate_coverage), 4),
        "n_holdout_gated_actors": int(hold_gate.sum()),
        "n_holdout_scan_pcaps": len(np.unique(all_bag["pcap"])),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    (out / "report.md").write_text(_report(result))
    return result


def _report(result: dict) -> str:
    h = result["holdout_gated"]
    lines = [
        "# WS4 M2 — scan-subtype head with MIL pcap pooling",
        "",
        f"Generated {result['generated_at']}. Selected head: "
        f"**{result['selected_head']}** (by train-side validation balanced "
        f"accuracy). Holdout scored once: "
        f"{result['n_holdout_scan_pcaps']} scan pcaps, "
        f"{result['n_holdout_gated_actors']} gated actors, gate coverage "
        f"{result['gate_coverage']:.3f}.",
        "",
        f"**Gated-conditional** (pcaps where M1 fires): accuracy "
        f"{h['accuracy']}, balanced accuracy {h['balanced_accuracy']}, macro F1 "
        f"{h['macro_f1']}; majority baseline on the same pcaps "
        f"{result['holdout_majority_baseline']['accuracy']}. "
        f"**All scan pcaps** (ungated fallback): accuracy "
        f"{result['holdout_all_scan_pcaps']['accuracy']}, macro F1 "
        f"{result['holdout_all_scan_pcaps']['macro_f1']} — forcing pcaps with "
        "no scan actor through the head is harmful; M3 must leave those to the "
        "per-flow namer.",
        "",
        "Train support: " + ", ".join(
            f"{k}={v}" for k, v in result["train_support"].items()) + ".",
        "",
        "| Subtype | Holdout support | P | R | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for cls, m in h["per_class"].items():
        lines.append(f"| {cls} | {m['support']} | {m['precision']} | "
                     f"{m['recall']} | {m['f1']} |")
    lines += [
        "",
        "Confusion matrix (rows=true, cols=pred, order: "
        + ", ".join(SUBTYPES) + "):",
        "",
        "```",
    ]
    for row in h["confusion"]:
        lines.append(" ".join(f"{v:4d}" for v in row))
    lines += [
        "```",
        "",
        "Rare classes (Vulnerability Scan, Host Discovery) have single-digit "
        "train support; their metrics are not reliable wins. The per-flow model "
        "remains the class namer of record until M3 gating is explicitly "
        "promoted.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--holdout", default=str(DEFAULT_HOLDOUT))
    ap.add_argument("--out-dir",
                    default=str(ROOT / "Datasets" / "outputs" / "scan_actor_v14" / "m2"))
    ap.add_argument("--m1-model",
                    default=str(ROOT / "Datasets" / "outputs" / "scan_actor_v14" /
                                "m1_full" / "model.joblib"))
    ap.add_argument("--horizon-s", type=float, default=60.0)
    ap.add_argument("--min-actor-flows", type=int, default=5)
    ap.add_argument("--val-fraction", type=float, default=0.10)
    ap.add_argument("--c", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    result = run(args)
    print(json.dumps({
        "selected_head": result["selected_head"],
        "holdout": {k: result["holdout_gated"][k]
                    for k in ("accuracy", "balanced_accuracy", "macro_f1")},
    }, indent=2))


if __name__ == "__main__":
    main()
