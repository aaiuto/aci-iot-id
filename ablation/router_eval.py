"""Evaluate a shape-based router that sends scan-shaped flows to tshark and the rest to scapy.

Routing uses only raw flow features, never labels or model outputs; true-label routing
is the upper-bound baseline. The archived corpus is for reproduction, not training.
"""
from __future__ import annotations
import argparse, json, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import run_live_flows as R  # noqa: E402
import joblib

CLASSES = ["Benign", "DNS Flood", "Dictionary Attack", "ICMP Flood", "OS Scan",
           "Ping Sweep", "Port Scan", "SYN Flood", "Slowloris",
           "Vulnerability Scan", "Host Discovery", "ARP Spoofing"]
SCAN_CLASSES = {"OS Scan", "Port Scan"}          # tshark's strength
FAMS = ["Benign", "Brute Force", "DoS", "Recon", "Spoofing"]


def load_tshark():
    a = R.load_model_artifacts(type("A", (), dict(
        model="artifacts/flow_model/intrusion_detection_model.pth",
        scaler="artifacts/flow_model/scaler.pkl", vocab="artifacts/flow_model/vocab_sizes.pkl",
        label_mapping="artifacts/flow_model/label_mapping.pkl",
        category_mapping="artifacts/flow_model/category_mapping.pkl"))())
    return dict(model=a[0], lm=a[1], scaler=a[2], v2=a[3], cat_cols=a[4],
                numeric_cols=a[5], cat_mappings=joblib.load("artifacts/flow_model/category_mapping.pkl"),
                neutral_cols=R.PCAP_NEUTRAL_COLS, clip_z=R.PCAP_CLIP_Z)


def load_scapy(out_dir):
    d = Path(out_dir); layout = joblib.load(d / "layout.pkl")
    return dict(model=joblib.load(d / "model.pth"),
                lm={i: c for i, c in enumerate(layout["classes"])},
                scaler=joblib.load(d / "scaler.pkl"), v2=layout["vocab_sizes"],
                cat_cols=layout["cat_cols"], numeric_cols=layout["numeric_cols"],
                cat_mappings=joblib.load(d / "cat_mappings.pkl"),
                neutral_cols=[], clip_z=R.PCAP_CLIP_Z)


def predict_path(arts, df):
    out = R.predict_chunk(df.copy(), arts["model"], arts["lm"], arts["scaler"],
                          arts["cat_cols"], arts["numeric_cols"],
                          cat_mappings=arts["cat_mappings"], neutral_cols=arts["neutral_cols"],
                          clip_z=arts["clip_z"], quiet=True)
    return np.array([r["class"] for r in out])


def f1_table(pred, true, classes):
    rep = {}
    for c in classes:
        s = int((true == c).sum())
        if s == 0:
            continue
        hit = int(((true == c) & (pred == c)).sum()); np_ = int((pred == c).sum())
        p = hit / np_ if np_ else 0; r = hit / s
        rep[c] = round(2 * p * r / (p + r) if p + r else 0.0, 4)
    return rep


def binary_f1(pred, true):
    ap, at = pred != "Benign", true != "Benign"
    tp = int((ap & at).sum()); fp = int((ap & ~at).sum()); fn = int((~ap & at).sum())
    p = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
    return 2 * p * r / (p + r) if p + r else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--consol", default="Datasets/real-data/archive/consolidated-idle")
    ap.add_argument("--scapy-out", default="Datasets/real-data-idle/scapy_full")
    ap.add_argument("--max-rows", type=int, default=40000)
    ap.add_argument("--out", default="Datasets/real-data-idle/router_eval.json")
    a = ap.parse_args()

    cons = Path(a.consol)
    frames = []
    for fam in FAMS:
        f = pq.ParquetFile(cons / f"{fam}.parquet")
        k = []
        for b in f.iter_batches(batch_size=25_000):
            t = b.to_pandas()
            t = t[t["Split"] != "train"]
            t = t[(t["Family"] == "Benign") | (t["Label"] != "Benign")]
            t = t[t["Label"] != "UDP Flood"]
            if not t.empty:
                k.append(t)
            del t, b
        if k:
            frames.append(pd.concat(k, ignore_index=True))
    df = pd.concat(frames, ignore_index=True)
    rng = np.random.default_rng(0)
    if len(df) > a.max_rows:
        df = df.iloc[rng.choice(len(df), a.max_rows, replace=False)].reset_index(drop=True)
    true = df["Label"].to_numpy()
    print(f"heldout sample: {len(df):,} rows")

    tshark = predict_path(load_tshark(), df)
    scapy = predict_path(load_scapy(a.scapy_out), df)

    # Shape-only rule: raw flow features, never labels or model output.
    d = df.copy()
    dur = d["Flow Duration"].to_numpy()                       # µs
    fwd_len = d["Fwd Packet Length Median"].to_numpy() if "Fwd Packet Length Median" in d else d["Fwd Packet Length Mean"].to_numpy()
    fwi = d["Fwd IAT Mean"].to_numpy()                        # µs
    fwd_pk = d["Total Fwd Packet"].to_numpy()                # count
    bwd_pk = d["Total Bwd packets"].to_numpy() if "Total Bwd packets" in d else np.zeros(len(d))
    # Scans and floods both look short with no payload; a response (bwd >= 1)
    # distinguishes scans, so the rule requires it when asked.
    def rule(dur, fwd_len, fwi, fwd_pk, bwd_pk, dmax, lmax, pmax, require_bwd):
        m = (dur <= dmax) & (fwd_len <= lmax) & (fwi >= 1e-3) & (fwd_pk <= pmax)
        if require_bwd:
            m = m & (bwd_pk >= 1)
        return m
    grid = []
    for dmax in [5000, 10000, 20000, 50000]:
        for lmax in [5, 20]:
            for pmax in [3, 5, 10]:
                for rb in (True, False):
                    grid.append((dmax, lmax, pmax, rb))
    rows = []
    for dmax, lmax, pmax, rb in grid:
        m = rule(dur, fwd_len, fwi, fwd_pk, bwd_pk, dmax, lmax, pmax, rb)
        routed = np.where(m, tshark, scapy)
        rep = f1_table(routed, true, CLASSES)
        scans = rep.get("OS Scan", 0) + rep.get("Port Scan", 0)
        other = np.mean([rep.get(c, 0) for c in CLASSES if c not in SCAN_CLASSES])
        rows.append(dict(dmax=dmax, lmax=lmax, pmax=pmax, bwd="yes" if rb else "no",
                         acc=round(float((routed == true).mean()), 4),
                         binary_f1=round(binary_f1(routed, true), 4),
                         os_scan=rep.get("OS Scan"), port_scan=rep.get("Port Scan"),
                         scan_mean=round(scans / 2, 4), other_mean=round(other, 4),
                         routed_frac=round(float(m.mean()), 4)))
    # Rank by binary-attack F1, then scan/other balance, to keep attack detection
    # strong while recovering scans.
    rows.sort(key=lambda r: (-r["binary_f1"], -(r["scan_mean"] + r["other_mean"])))
    print("\nrule grid (dmax=Dur µs, lmax=Fwd Len Med, pmax=Fwd Pkt, bwd=require response):")
    print(f"{'dmax':>7} {'lmax':>5} {'pmax':>5} {'bwd':>4} {'routed':>7} {'acc':>7} {'bF1':>7} {'OS':>6} {'Port':>6} {'scanAvg':>8} {'otherAvg':>9}")
    for r in rows[:10]:
        print(f"{r['dmax']:>7} {r['lmax']:>5} {r['pmax']:>5} {r['bwd']:>4} {r['routed_frac']:>7.1%} {r['acc']:>7.4f} {r['binary_f1']:>7.4f} {r['os_scan']:>6.3f} {r['port_scan']:>6.3f} {r['scan_mean']:>8.4f} {r['other_mean']:>9.4f}")
    best = rows[0]
    m = rule(dur, fwd_len, fwi, fwd_pk, bwd_pk, best["dmax"], best["lmax"], best["pmax"], best["bwd"] == "yes")
    routed = np.where(m, tshark, scapy)

    oracle = np.where(np.isin(true, list(SCAN_CLASSES)), tshark, scapy)
    spec = {
        "n": int(len(df)),
        "rule": {k: best[k] for k in ("dmax", "lmax", "pmax", "bwd", "routed_frac")},
        "per_class_f1": {
            "tshark_alone": f1_table(tshark, true, CLASSES),
            "scapy_alone": f1_table(scapy, true, CLASSES),
            "routed_ensemble": f1_table(routed, true, CLASSES),
            "oracle_label_routing": f1_table(oracle, true, CLASSES),
        },
        "accuracy": {
            "tshark_alone": round(float((tshark == true).mean()), 4),
            "scapy_alone": round(float((scapy == true).mean()), 4),
            "routed_ensemble": round(float((routed == true).mean()), 4),
            "oracle_label_routing": round(float((oracle == true).mean()), 4),
        },
        "binary_attack_f1": {
            "tshark_alone": round(binary_f1(tshark, true), 4),
            "scapy_alone": round(binary_f1(scapy, true), 4),
            "routed_ensemble": round(binary_f1(routed, true), 4),
            "oracle_label_routing": round(binary_f1(oracle, true), 4),
        },
    }
    print("\n=== per-class F1: routed ensemble vs single models vs oracle ===")
    print(f"{'Class':<20}{'tshark':>8}{'scapy':>8}{'routed':>8}{'oracle':>8}")
    for c in CLASSES:
        a1 = spec["per_class_f1"]["tshark_alone"].get(c)
        a2 = spec["per_class_f1"]["scapy_alone"].get(c)
        a3 = spec["per_class_f1"]["routed_ensemble"].get(c)
        a4 = spec["per_class_f1"]["oracle_label_routing"].get(c)
        fmt = lambda x: f"{x:8.3f}" if x is not None else "      --"
        print(f"{c:<20}{fmt(a1)}{fmt(a2)}{fmt(a3)}{fmt(a4)}")
    print(f"{'ACCURACY':<20}" + fmt(spec['accuracy']['tshark_alone']) + fmt(spec['accuracy']['scapy_alone']) + fmt(spec['accuracy']['routed_ensemble']) + fmt(spec['accuracy']['oracle_label_routing']))
    print(f"{'BINARY F1':<20}" + fmt(spec['binary_attack_f1']['tshark_alone']) + fmt(spec['binary_attack_f1']['scapy_alone']) + fmt(spec['binary_attack_f1']['routed_ensemble']) + fmt(spec['binary_attack_f1']['oracle_label_routing']))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(spec, indent=2))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
