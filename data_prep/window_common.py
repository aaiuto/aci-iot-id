"""Shared evaluation helpers for the window-model trainers.

The trainers in this directory (``train_window_pcap.py``,
``train_window_expanded.py``) each carried near-identical copies of these
functions; they live here once. The per-trainer sampling strategies
(``load_balanced`` / ``load_dense`` / ``load_sampled``) are deliberately NOT
unified — they encode different data-selection choices.
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from data_prep.windowing_expanded import TS, LABEL, window_tokens


def evaluate(clf, te_t: pd.DataFrame, class_names: list[str],
             include_conf: bool = False) -> dict:
    """Score a window classifier on a held-out token frame.

    ``include_conf`` adds per-class mean confidence and an overall mean
    (the v2 trainer's format; the expanded trainer keeps the lean one).
    """
    pred = clf.predict(te_t)
    probs = clf.predict_proba(te_t)
    conf = probs.max(axis=1)
    res = pd.DataFrame({"true": te_t["Label"], "pred": pred.to_numpy(), "conf": conf})
    overall = (res["true"] == res["pred"]).mean()
    per_class = {}
    for c in class_names:
        mask = res["true"] == c
        if mask.sum() == 0:
            entry = {"recall": None, "n": 0}
            if include_conf:
                entry["mean_conf"] = None
            per_class[c] = entry
            continue
        entry = {
            "recall": round(float((res.loc[mask, "pred"] == c).mean()), 4),
            "n": int(mask.sum()),
        }
        if include_conf:
            entry["mean_conf"] = round(float(res.loc[mask, "conf"].mean()), 4)
        per_class[c] = entry
    out = {"overall_accuracy": round(float(overall), 4),
           "per_class": per_class, "n_test": len(res)}
    if include_conf:
        out["mean_conf"] = round(float(conf.mean()), 4)
    return out


def eval_pcaps(clf, window_s: float, n_buckets: int, subdirs: list[str],
               pcap_dir: Path, *, max_open_flows=None,
               include_conf: bool = False) -> dict:
    """Reassemble real pcaps and tally predictions by capture directory.

    ``include_conf`` adds confidence stats (mean/p10/fraction >= 0.85) and a
    wider print line, matching the v2 trainer's output format.
    """
    from run_live_flows import FlowReassembler, iter_packets

    results = {}
    for subdir in subdirs:
        d = pcap_dir / subdir
        if not d.exists():
            continue
        pcaps = sorted(d.glob("*.pcap"))[:10]
        if not pcaps:
            continue
        all_flows = []
        for pcap in pcaps:
            try:
                flows = []
                reas = FlowReassembler(on_flush=flows.append, include_payload=True,
                                       max_open_flows=max_open_flows)
                for pkt in iter_packets(pcap):
                    reas.handle(pkt)
                reas.flush_stale(reas.last_t or 0.0)
                reas.flush_all()
                all_flows.extend(flows)
            except Exception as e:  # noqa: BLE001
                print(f"    warning: {pcap.name}: {e}", file=sys.stderr)
        if not all_flows:
            continue
        df = pd.DataFrame(all_flows)
        df[TS] = df["_t0"]  # window by flow start time
        df = df.dropna(subset=[TS])
        # The directory name supplies the ground-truth label.
        df[LABEL] = subdir.replace(" Pcaps", "").replace("_Pcaps", "")
        t0 = time.time()
        tok = window_tokens(df, window_s=window_s, n_buckets=n_buckets)
        pred = clf.predict(tok)
        conf = clf.predict_proba(tok).max(axis=1)
        tallies = Counter(pred.to_numpy())
        entry = {
            "n_pcaps": len(pcaps),
            "n_flows": len(df),
            "n_windows": len(tok),
            "top_predictions": tallies.most_common(5),
            "time_s": round(time.time() - t0, 1),
        }
        if include_conf:
            entry["conf_mean"] = round(float(np.mean(conf)), 4)
            entry["conf_p10"] = round(float(np.percentile(conf, 10)), 4)
            entry["conf_frac_above_085"] = round(float((conf >= 0.85).mean()), 4)
        results[subdir] = entry
        if include_conf:
            print(f"  {subdir}: {len(pcaps)} pcaps, {len(df):,} flows -> "
                  f"top: {tallies.most_common(3)}  conf mean={conf.mean():.2f} "
                  f">=0.85: {(conf >= 0.85).mean():.0%}")
        else:
            print(f"  {subdir}: {len(pcaps)} pcaps, {len(df):,} flows -> "
                  f"top: {tallies.most_common(3)}")
    return results
