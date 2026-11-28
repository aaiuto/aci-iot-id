"""Confidence audit of the saved dst-keyed (mirrored) window model.

Flood captures' windows all fall on the train side of a Dst-IP split, so floods
are audited separately on captures the trainer never consumed.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data_prep.train_window_pcap import (  # noqa: E402
    CLASS_NAMES, FRAG_ROOT, DATA,
)
from data_prep.train_window_pcap_mirror_baseline import (  # noqa: E402
    load_dense, _prep, host_split_dst, _class_frags, FRAG_COLS_MIRROR, _SRC_PORT,
)
from data_prep.window_mirror import (  # noqa: E402
    window_tokens_mirror, WindowRNNMirror,
)
from data_prep.windowing_expanded import (  # noqa: E402
    TS, LABEL, DST, SRC, DEFAULT_WINDOW_S, DEFAULT_N_BUCKETS,
)

MODEL_PATH = DATA / "window_pcap_model_dst.pth"
RESULTS_OUT = ROOT / "outputs" / "window_mirror_confidence_audit.json"
PER_CLASS = 8_000   # matches the saved model's training config
SEED = 42
THRESH = 0.85
FLOOD_PREFIX = 5_000   # row cap for dense flood captures (tokenization tractability)


def audit_table(res: pd.DataFrame, class_names: list, thr: float = THRESH) -> dict:
    """Summarize a true/pred/conf/correct DataFrame per class."""
    audit = {}
    print(f"\n{'class':22s} {'n':>8s} {'recall':>8s}  {'conf(correct)':>16s}  "
          f"{'conf(WRONG)':>18s}  {'%wrong>=thr':>12s}  top-mislabels")
    for c in class_names:
        mask = res["true"] == c
        n = int(mask.sum())
        if n == 0:
            continue
        sub = res[mask]
        correct = sub[sub["correct"]]
        wrong = sub[~sub["correct"]]
        recall = len(correct) / n
        conf_correct = correct["conf"].mean() if len(correct) else float("nan")
        sd_correct = correct["conf"].std() if len(correct) else 0.0
        conf_wrong = wrong["conf"].mean() if len(wrong) else float("nan")
        conf_wrong_max = wrong["conf"].max() if len(wrong) else float("nan")
        n_wrong_above = int((wrong["conf"] >= thr).sum()) if len(wrong) else 0
        frac_wrong_above = n_wrong_above / len(wrong) if len(wrong) else 0.0
        if len(wrong):
            mis = wrong["pred"].value_counts()
            top_mis = ", ".join(f"{p}({v})" for p, v in mis.head(3).items())
        else:
            top_mis = "-"
        flag = "  ⚠️ CONFIDENT-WRONG" if n_wrong_above > 0 else ""
        print(f"{c:22s} {n:>8,} {recall:>8.1%}  "
              f"{conf_correct:>7.3f}±{sd_correct:.3f}  "
              f"{conf_wrong:>8.3f}(max {conf_wrong_max:.3f})  "
              f"{frac_wrong_above:>11.1%} ({n_wrong_above})  {top_mis}{flag}")
        audit[c] = {
            "n": n, "recall": round(float(recall), 4),
            "conf_correct_mean": round(float(conf_correct), 4) if not np.isnan(conf_correct) else None,
            "conf_wrong_mean": round(float(conf_wrong), 4) if not np.isnan(conf_wrong) else None,
            "conf_wrong_max": round(float(conf_wrong_max), 4) if not np.isnan(conf_wrong_max) else None,
            "frac_wrong_above_threshold": round(float(frac_wrong_above), 4),
            "n_wrong_above_threshold": n_wrong_above,
            "top_mislabels": {str(k): int(v) for k, v in mis.head(5).items()} if len(wrong) else {},
        }
    return audit


def _score(model, tok: pd.DataFrame, label_col: str = LABEL):
    probs = model.predict_proba(tok)
    pred = np.array([model.class_names[i] for i in probs.argmax(axis=1)])
    conf = probs.max(axis=1)
    true = tok[label_col].to_numpy() if label_col in tok.columns else np.array(model.class_names[0] for _ in tok)
    return pd.DataFrame({"true": true, "pred": pred, "conf": conf,
                         "correct": true == pred})


def part1(clf: WindowRNNMirror) -> dict:
    print(f"\n[PART 1] Rebuilding trainer split (per-class={PER_CLASS:,}, seed={SEED}) ...", flush=True)
    t0 = time.time()
    df = load_dense(FRAG_ROOT, CLASS_NAMES, PER_CLASS, SEED)
    df = _prep(df)
    print(f"  {len(df):,} rows in {time.time() - t0:.0f}s", flush=True)

    tr, te = host_split_dst(df, 0.8, SEED)
    print(f"  train {len(tr):,} ({tr[DST].nunique():,} dsts) | test {len(te):,} ({te[DST].nunique():,} dsts)", flush=True)

    t0 = time.time()
    te_t = window_tokens_mirror(te, window_s=DEFAULT_WINDOW_S, n_buckets=DEFAULT_N_BUCKETS, key=DST)
    print(f"  tokenized {len(te_t):,} test windows in {time.time() - t0:.1f}s", flush=True)

    res = _score(clf, te_t)
    print(f"\n=== PART 1: HELD-OUT (Dst-IP split) CONFIDENCE AUDIT (thr {THRESH}) ===")
    audit = audit_table(res, CLASS_NAMES)

    all_wrong = res[~res["correct"]]
    confident = res[res["conf"] >= THRESH]
    ct = pd.crosstab(confident["true"], confident["pred"])
    print(f"\n=== PART 1 GLOBAL ===")
    print(f"windows {len(res):,} | acc {res['correct'].mean():.1%} | "
          f"confident-wrong {(all_wrong['conf'] >= THRESH).sum():,} "
          f"({(all_wrong['conf'] >= THRESH).sum() / max(len(res), 1):.1%} of all)")
    print("\nConfident (>= 0.85) predictions by true class:")
    print(ct.to_string())

    return {
        "config": {"per_class": PER_CLASS, "seed": SEED,
                   "window_s": DEFAULT_WINDOW_S, "n_buckets": DEFAULT_N_BUCKETS,
                   "split": "80/20 by Dst IP (the trainer's own split)"},
        "n_windows": int(len(res)),
        "overall_accuracy": round(float(res["correct"].mean()), 4),
        "n_confident_wrong": int((all_wrong["conf"] >= THRESH).sum()),
        "per_class": audit,
        "confident_crosstab": {str(k): {str(kk): int(vv) for kk, vv in v.items()}
                               for k, v in ct.to_dict().items()},
    }


def _simulate_consumption(cls: str, per_class: int):
    """Reproduce the trainer's load_dense consumption for one class.

    Identical file ordering and label filter yield the same consumed set.
    """
    consumed, unused = [], []
    room = per_class
    for size, f in _class_frags(FRAG_ROOT, cls):
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        if "Label" not in names or "_t0" not in names:
            continue  # trainer skips these too
        n_cls = int((pf.read(columns=["Label"]).to_pandas()["Label"] == cls).sum())
        if room > 0:
            taken = min(n_cls, room)
            if taken > 0:
                consumed.append((size, f, taken))
                room -= taken
                if n_cls > taken:
                    unused.append((size, f, 0))  # partially consumed -> exclude whole capture
                continue
        if n_cls > 0:
            unused.append((size, f, n_cls))
    return consumed, unused


def _densest(cls: str):
    """Largest capture dominated by cls, used when no unused capture exists."""
    best, bs = None, -1
    for size, f in _class_frags(FRAG_ROOT, cls):
        if size > bs:
            best, bs = f, size
    return best


def _read_prefix(path: str, n: int) -> pd.DataFrame:
    cols = list(dict.fromkeys(FRAG_COLS_MIRROR + ["_file"]))
    pf = pq.ParquetFile(path)
    have = [c for c in cols if c in pf.schema_arrow.names]
    rows, tot = [], 0
    for b in pf.iter_batches(batch_size=50_000, columns=have):
        d = b.to_pandas()
        rows.append(d)
        tot += len(d)
        if tot >= n:
            break
    return pd.concat(rows).head(n)


def part2_flood(clf: WindowRNNMirror, cls: str) -> dict | None:
    t0 = time.time()
    if cls in CLASS_NAMES:
        consumed, unused = _simulate_consumption(cls, PER_CLASS)
        pool = [u for u in unused if u[2] > 0]
        note = (f"{len(consumed)} captures consumed in training "
                f"({sum(c[2] for c in consumed):,} flows); "
                f"{len(pool)} clean captures available")
    else:
        pool = []
        note = "not in the 10-class taxonomy -> never sampled in training; clean by construction"
    f = max(pool, key=lambda u: u[0])[1] if pool else _densest(cls)
    if f is None:
        print(f"  {cls}: no capture found", flush=True)
        return None
    rel = os.path.relpath(f, FRAG_ROOT)
    d = _read_prefix(f, FLOOD_PREFIX)
    d = _prep(d)
    d = d.sort_values("_t0").reset_index(drop=True)
    dom = d[LABEL].value_counts().idxmax()
    tok = window_tokens_mirror(d, window_s=DEFAULT_WINDOW_S, n_buckets=DEFAULT_N_BUCKETS, key=DST)
    res = _score(clf, tok)

    m = res["true"] == cls
    n = int(m.sum())
    sub = res[m]
    correct = sub[sub["correct"]]
    wrong = sub[~sub["correct"]]
    n_wrong_above = int((wrong["conf"] >= THRESH).sum()) if len(wrong) else 0
    stat = {
        "capture": rel, "capture_bytes": int(os.path.getsize(f)),
        "rows": int(len(d)), "windows": int(len(tok)),
        "dominant_label": str(dom), "n_of_class": n,
        "dsts": int(d[DST].nunique()), "srcs": int(d[SRC].nunique()),
        "recall_of_class": round(float(len(correct) / n), 4) if n else None,
        "conf_correct_mean": round(float(correct["conf"].mean()), 4) if len(correct) else None,
        "conf_wrong_mean": round(float(wrong["conf"].mean()), 4) if len(wrong) else None,
        "conf_wrong_max": round(float(wrong["conf"].max()), 4) if len(wrong) else None,
        "frac_wrong_above_threshold": round(n_wrong_above / len(wrong), 4) if len(wrong) else 0.0,
        "n_wrong_above_threshold": n_wrong_above,
        "top_mislabels": {str(k): int(v) for k, v in wrong["pred"].value_counts().head(5).items()} if len(wrong) else {},
        "pred_distribution": {str(k): round(float(v), 4) for k, v in res["pred"].value_counts(normalize=True).items()},
        "clean_holdout_note": note,
    }
    print(f"  {cls:12s} {rel}  n={len(d):,} ({len(tok):,} windows, {stat['dsts']} dsts) "
          f"in {time.time() - t0:.0f}s -> recall {stat['recall_of_class']} "
          f"conf(corr) {stat['conf_correct_mean']} wrong>=0.85 {stat['n_wrong_above_threshold']}/{len(wrong)}", flush=True)
    return stat


def main() -> int:
    print(f"Loading {MODEL_PATH} ...", flush=True)
    clf = WindowRNNMirror.load(MODEL_PATH)
    print(f"  {clf.n_class} classes, n_in={clf.n_in}, buckets={clf.n_buckets}, fitted={clf._fitted}", flush=True)

    out = {"model": str(MODEL_PATH.relative_to(ROOT)),
           "ckpt": {"class_names": clf.class_names, "n_in": clf.n_in,
                    "n_buckets": clf.n_buckets, "hidden": clf._model.gru.hidden_size},
           "threshold": THRESH}

    out["part1_heldout"] = part1(clf)

    print("\n[PART 2] Clean flood holdouts (largest never-consumed capture each) ...", flush=True)
    floods = [c for c in CLASS_NAMES if "Flood" in c] + ["UDP Flood"]
    out["part2_clean_floods"] = {c: part2_flood(clf, c) for c in floods}

    p1 = {k: v for k, v in out["part1_heldout"]["per_class"].items()}
    merged = {}
    for c in CLASS_NAMES:
        if c in p1 and p1[c]["n"] > 0:
            merged[c] = p1[c]
        elif c in out["part2_clean_floods"] and out["part2_clean_floods"][c]:
            s = out["part2_clean_floods"][c]
            merged[c] = {"n": s["n_of_class"], "recall": s["recall_of_class"],
                         "conf_correct_mean": s["conf_correct_mean"],
                         "conf_wrong_mean": s["conf_wrong_mean"],
                         "conf_wrong_max": s["conf_wrong_max"],
                         "frac_wrong_above_threshold": s["frac_wrong_above_threshold"],
                         "n_wrong_above_threshold": s["n_wrong_above_threshold"],
                         "top_mislabels": s["top_mislabels"],
                         "source": "part2_clean_capture"}
        else:
            merged[c] = {"n": 0}
    trusted = [c for c, s in merged.items()
               if s.get("n", 0) > 0 and s.get("recall") is not None
               and s["recall"] >= 0.90 and s["frac_wrong_above_threshold"] <= 0.05]

    print("\n=== PART 3: TRUSTED OVERRIDE CLASSES (MIRROR) ===")
    print("rule: recall >= 0.90 AND frac(conf>=0.85 among wrong) <= 0.05")
    for c in CLASS_NAMES:
        s = merged[c]
        if s.get("n", 0) == 0:
            print(f"  {c:22s}  n=0 (no holdout coverage)")
            continue
        mark = "IN TRUSTED SET" if c in trusted else ""
        print(f"  {c:22s}  recall {s['recall']:.1%}  conf-wrong {s['frac_wrong_above_threshold']:.1%}  {mark}")
    out["trusted_override_classes_mirror"] = trusted
    out["derivation_rule"] = "recall >= 0.90 AND frac(conf>=0.85 among wrong) <= 0.05; floods use part2 clean-capture stats"
    out["merged_per_class"] = merged

    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_OUT, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nwritten {RESULTS_OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
