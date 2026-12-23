#!/usr/bin/env python3
"""Fit and persist the capture-level ARP detector gate for the live stack.

Replicates the training inside eval_arp_override.py exactly: whole-capture
``arp_features`` (from the handoff package) on train-split pcaps only,
``StandardScaler + LogisticRegression(max_iter=1000)``, positive class =
"ARP Spoofing". The fitted pipeline is saved as ``artifacts/arp_gate.pkl``
with a manifest (feature order, train counts, holdout AUC computed the
same way as the evaluator, for verification).

The live stack loads this artifact via ``run_live_flows.load_arp_gate`` and
applies it per flush window in shadow mode; the threshold (@0.5) is fixed
as evaluated — no tuning here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/Users/alex/ASU")
sys.path.insert(0, "/Users/alex/ASU/artifacts/phase0a_validation/external_handoff")
from arp_gate import arp_features  # noqa: E402

DEFAULT_PCAP_ROOT = ("/private/var/folders/p4/_kmpxdk90cg0bg6v8dqmjssh0000gn/T/opencode"
                     "/all_pcaps/Datasets/ACI-IoT/pcap_combined/Combined_Pcaps")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcap-root", default=DEFAULT_PCAP_ROOT)
    ap.add_argument("--holdout", default="/Users/alex/ASU/artifacts/test_inputs/eval_holdout_v2.json")
    ap.add_argument("--out", default="/Users/alex/ASU/artifacts/arp_gate.pkl")
    ap.add_argument("--manifest", default="/Users/alex/ASU/artifacts/arp_gate_manifest.json")
    args = ap.parse_args()

    man = json.load(open(args.holdout))
    root = Path(args.pcap_root)
    feat_names, X, y = None, [], []
    for e in [x for x in man["files"].values() if x.get("split") == "train"]:
        p = root / e["pcap"]
        if not p.exists():
            continue
        f = arp_features(p)
        if feat_names is None:
            feat_names = list(f.keys())
        X.append([f[k] for k in feat_names])
        y.append(1 if e["label"] == "ARP Spoofing" else 0)
    gate = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    gate.fit(X, y)
    print(f"[arp_gate] trained on {len(y)} train pcaps (ARP={sum(y)})")

    # Holdout AUC, same computation as eval_arp_override.py (verification only).
    probs, labels = [], []
    for e in [x for x in man["files"].values() if x.get("split") == "holdout"]:
        p = root / e["pcap"]
        if not p.exists():
            continue
        f = arp_features(p)
        probs.append(float(gate.predict_proba([[f[k] for k in feat_names]])[0, 1]))
        labels.append(1 if e["label"] == "ARP Spoofing" else 0)
    auc = float(roc_auc_score(labels, probs)) if len(set(labels)) > 1 else None
    print(f"[arp_gate] holdout AUC={auc}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(gate, args.out)
    Path(args.manifest).write_text(json.dumps({
        "artifact": str(Path(args.out).name),
        "features": feat_names,
        "n_train_pcaps": len(y),
        "n_train_arp": int(sum(y)),
        "holdout_auc": round(auc, 4) if auc is not None else None,
        "threshold": 0.5,
        "trained_from": "train-split pcaps only (eval_holdout_v2.json)",
        "feature_source": "artifacts/phase0a_validation/external_handoff/arp_gate.py",
    }, indent=2))
    print(f"[arp_gate] saved {args.out} + {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
