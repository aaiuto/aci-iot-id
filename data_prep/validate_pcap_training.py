"""Validate the pcap reassembly pipeline on a small, read-only subset of pcaps.

Reports flow shapes, payload features, labels, and reassembly cost.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_live_flows import FlowReassembler, iter_packets  # noqa: E402
from data_prep.payload_features import FLOW_PAYLOAD_COLS  # noqa: E402

RECON = ROOT / "Datasets" / "real-data" / "recon.json"
PCAP_ROOT = ROOT / "Datasets" / "ACI-IoT" / "pcap_combined" / "Combined_Pcaps"


def load_recon() -> list[dict]:
    with open(RECON) as f:
        return json.load(f)["files"]


def select_subset(files: list[dict], per_class: int,
                  classes: list[str] | None = None) -> list[dict]:
    """Pick up to `per_class` pcaps for each class (or the specified classes)."""
    by_class: dict[str, list[dict]] = {}
    for f in files:
        by_class.setdefault(f["class"], []).append(f)

    if classes is None:
        classes = list(by_class.keys())

    selected = []
    for cls in classes:
        pool = by_class.get(cls, [])
        # Smallest first keeps validation fast.
        pool.sort(key=lambda f: f.get("size", 0))
        selected.extend(pool[:per_class])
    return selected


def reassemble_pcap(path: Path, include_payload: bool = True) -> list[dict]:
    """Reassemble one pcap into flows."""
    flows = []
    reas = FlowReassembler(on_flush=flows.append, include_payload=include_payload)
    for pkt in iter_packets(path):
        reas.handle(pkt)
    reas.flush_stale(reas.last_t or 0.0)
    reas.flush_all()
    return flows


def main():
    ap = argparse.ArgumentParser(description="Validate pcap-based training pipeline")
    ap.add_argument("--per-class", type=int, default=2,
                    help="Number of pcaps to reassemble per class (default 2)")
    ap.add_argument("--classes", type=str, default=None,
                    help="Comma-separated list of classes to validate (default: all)")
    ap.add_argument("--max-pkts", type=int, default=5000,
                    help="Max packets per pcap (safety cap; default 5000)")
    args = ap.parse_args()

    classes = args.classes.split(",") if args.classes else None

    print("=== PCAP Training Pipeline Validation ===\n")

    files = load_recon()
    selected = select_subset(files, args.per_class, classes)
    print(f"Selected {len(selected)} pcaps across "
          f"{len(set(f['class'] for f in selected))} classes\n")

    all_flows = []
    per_class_stats = {}
    total_time = 0.0

    for f in selected:
        cls = f["class"]
        path = PCAP_ROOT / f["path"]
        if not path.exists():
            print(f"  SKIP {f['path']} (not found)")
            continue

        t0 = time.time()
        try:
            flows = reassemble_pcap(path, include_payload=True)
        except Exception as e:
            print(f"  ERROR {f['path']}: {e}")
            continue
        dt = time.time() - t0
        total_time += dt

        for fl in flows:
            fl["Label"] = cls  # class comes from the containing file
            fl["_pcap"] = f["path"]

        all_flows.extend(flows)

        if flows:
            df = pd.DataFrame(flows)
            stats = {
                "n_pcaps": per_class_stats.get(cls, {}).get("n_pcaps", 0) + 1,
                "n_flows": per_class_stats.get(cls, {}).get("n_flows", 0) + len(flows),
                "time_s": round(per_class_stats.get(cls, {}).get("time_s", 0) + dt, 2),
            }
            per_class_stats[cls] = stats

        print(f"  {cls:25s} {f['path'].split('/')[-1][:40]:40s} "
              f"{len(flows):5d} flows  {dt:5.1f}s")

    if not all_flows:
        print("\nNo flows reassembled.")
        return

    print(f"\n=== Aggregate Results ===")
    print(f"Total: {len(all_flows):,} flows from {len(selected)} pcaps "
          f"in {total_time:.1f}s\n")

    df = pd.DataFrame(all_flows)

    print(f"{'Class':25s} {'Pcaps':>6s} {'Flows':>8s} {'Time':>8s} "
          f"{'Dur_med':>10s} {'FwdPk_med':>10s} {'BwdPk_med':>10s} "
          f"{'Proto':>6s} {'Plen_med':>10s} {'Ent_med':>8s}")
    print("-" * 120)

    for cls in sorted(per_class_stats.keys()):
        sub = df[df["Label"] == cls]
        if sub.empty:
            continue
        s = per_class_stats[cls]
        dur_med = sub["Flow Duration"].median() / 1e6  # us -> s
        fpk_med = sub["Total Fwd Packet"].median()
        bpk_med = sub["Total Bwd packets"].median()
        proto = sub["Protocol"].mode().iloc[0] if not sub["Protocol"].empty else "?"
        plen_med = sub["payload_len_mean"].median() if "payload_len_mean" in sub.columns else 0
        ent_med = sub["entropy_mean"].median() if "entropy_mean" in sub.columns else 0

        print(f"{cls:25s} {s['n_pcaps']:6d} {s['n_flows']:8d} {s['time_s']:7.1f}s "
              f"{dur_med:9.2f}s {fpk_med:10.0f} {bpk_med:10.0f} "
              f"{str(proto):>6s} {plen_med:10.1f} {ent_med:8.3f}")

    print(f"\n=== Validation Checks ===")

    icmp = df[df["Label"] == "ICMP Flood"]
    if not icmp.empty:
        dur = icmp["Flow Duration"].median() / 1e6
        fpk = icmp["Total Fwd Packet"].median()
        proto = icmp["Protocol"].mode().iloc[0]
        check = "PASS" if (dur < 1.0 and fpk <= 2 and proto == 1) else "FAIL"
        print(f"  [{check}] ICMP Flood: dur_med={dur:.3f}s, fwd_pk_med={fpk:.0f}, "
              f"proto={proto} (expect: <1s, 1-2 pkts, proto=1)")
    else:
        print(f"  [SKIP] ICMP Flood: no flows")

    if "payload_len_mean" in df.columns:
        nz = (df["payload_len_mean"] > 0).mean()
        check = "PASS" if nz > 0 else "WARN"
        print(f"  [{check}] Payload features: {nz:.1%} of flows have non-zero "
              f"payload_len_mean")
    else:
        print(f"  [FAIL] Payload features: column missing")

    benign = df[df["Label"] == "Benign"]
    if not benign.empty:
        dur = benign["Flow Duration"].median() / 1e6
        fpk = benign["Total Fwd Packet"].median()
        bpk = benign["Total Bwd packets"].median()
        print(f"  [INFO] Benign: dur_med={dur:.2f}s, fwd_pk_med={fpk:.0f}, "
              f"bwd_pk_med={bpk:.0f}, n={len(benign):,}")

    if total_time > 0:
        avg_per_pcap = total_time / len(selected)
        full_estimate = avg_per_pcap * 3059
        print(f"\n=== Full Corpus Estimate ===")
        print(f"  Avg reassembly time: {avg_per_pcap:.2f}s/pcap")
        print(f"  Full corpus (3,059 pcaps): ~{full_estimate / 3600:.1f} hours "
              f"(sequential)")
        print(f"  With 4 parallel workers: ~{full_estimate / 4 / 3600:.1f} hours")

    print(f"\n=== Reassembled Flow Class Distribution ===")
    class_counts = df["Label"].value_counts()
    for cls, n in class_counts.items():
        print(f"  {cls:25s} {n:8d} ({n / len(df):.1%})")


if __name__ == "__main__":
    main()
