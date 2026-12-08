"""Build a scapy-reassembled PCAP corpus for the window model.

Reassembly uses the deployed FlowReassembler so training rows match live flow
shapes; recon classes with no window-model label are dropped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_live_flows import FlowReassembler, iter_packets  # noqa: E402

RECON = ROOT / "Datasets" / "real-data" / "recon.json"
PCAP_ROOT = ROOT / "Datasets" / "ACI-IoT" / "pcap_combined" / "Combined_Pcaps"
OUT_DIR = ROOT / "Datasets" / "pcap_corpus"

# The window model's 10 classes (must match build_window_pcap_training.CLASS_NAMES).
WINDOW_CLASSES = [
    "Benign", "SYN Flood", "DNS Flood", "ICMP Flood",
    "Port Scan", "OS Scan", "Vulnerability Scan",
    "Ping Sweep", "Slowloris", "Dictionary Attack",
]

# recon.json class → window-model class. Classes not listed here are dropped.
CLASS_MAP = {
    "Benign": "Benign",
    "SYN Flood": "SYN Flood",
    "DNS Flood": "DNS Flood",
    "ICMP Flood": "ICMP Flood",
    "Port Scan": "Port Scan",
    "OS Scan": "OS Scan",
    "Vulnerability Scan": "Vulnerability Scan",
    "Ping Sweep": "Ping Sweep",
    "Slowloris": "Slowloris",
    "Dictionary Attack": "Dictionary Attack",
}

# Window-feature inputs + label + provenance only, to keep parquet files small.
KEEP_COLS = [
    "_t0", "_tlast",
    "Src IP", "Dst IP", "Src Port", "Dst Port", "Protocol",
    "Flow Duration", "Flow IAT Mean", "Flow Bytes/s",
    "Total Fwd Packet", "Total Bwd packets",
    "Total Length of Fwd Packet", "Total Length of Bwd Packet",
    "Fwd Packet Length Mean", "Bwd Packet Length Mean",
    "payload_len_mean", "payload_len_max", "payload_len_min", "payload_len_std",
    "http_frac", "https_frac", "dns_frac",
    "ssh_frac", "telnet_frac", "smtp_frac", "irc_frac",
    "entropy_mean", "ascii_ratio_mean", "null_ratio_mean",
    "repeated_byte_ratio_mean",
    "Label", "_pcap",
]


def load_recon() -> list[dict]:
    with open(RECON) as f:
        return json.load(f)["files"]


def select(files: list[dict], per_class: int | None,
           classes: list[str] | None = None,
           per_class_benign: int | None = None) -> list[dict]:
    """Select eligible pcaps, smallest-first to bound build time.

    Benign is sampled largest-first: few, large files, bounded by max_pkts.
    """
    by_class: dict[str, list[dict]] = {}
    for f in files:
        rc = f.get("class")
        if rc not in CLASS_MAP:
            continue
        if classes is not None and rc not in classes:
            continue
        by_class.setdefault(rc, []).append(f)

    selected = []
    for rc, pool in by_class.items():
        if rc == "Benign":
            # Largest-first: benign is the starved class (few, large files).
            pool = sorted(pool, key=lambda f: f.get("size", 0), reverse=True)
        else:
            pool = sorted(pool, key=lambda f: f.get("size", 0))
        cap = per_class
        if per_class_benign is not None and rc == "Benign":
            cap = per_class_benign
        if cap is not None:
            selected.extend(pool[:cap])
        else:
            selected.extend(pool)
    return selected


def _reassemble_one(path: Path, label: str, relpath: str,
                    max_flows: int = 50_000, max_pkts: int = 5_000_000) -> list[dict]:
    """Reassemble one pcap into labeled flows, with flow/packet caps for huge files.

    The caps trim benign tails while preserving the flood/scan cardinality signal.
    """
    flows: list[dict] = []

    def _on_flush(row: dict) -> None:
        if len(flows) < max_flows:
            flows.append(row)

    reas = FlowReassembler(on_flush=_on_flush, include_payload=True)
    n_pkts = 0
    for pkt in iter_packets(path):
        reas.handle(pkt)
        n_pkts += 1
        if len(flows) >= max_flows or n_pkts >= max_pkts:
            break
    reas.flush_stale(reas.last_t or 0.0)
    reas.flush_all()
    for fl in flows:
        fl["Label"] = label
        fl["_pcap"] = relpath
    return flows


def reassemble(files: list[dict], workers: int = 1,
               progress_every: int = 25, max_flows: int = 50_000,
               max_pkts: int = 5_000_000) -> pd.DataFrame:
    """Reassemble the selected pcaps into one flow DataFrame."""
    jobs = []
    for f in files:
        path = PCAP_ROOT / f["path"]
        if not path.exists():
            continue
        jobs.append((path, CLASS_MAP[f["class"]], f["path"]))

    t0 = time.time()
    all_flows: list[dict] = []
    done = 0
    n_ok = 0
    n_err = 0

    if workers <= 1:
        for path, label, relpath in jobs:
            try:
                all_flows.extend(_reassemble_one(path, label, relpath,
                                                  max_flows, max_pkts))
                n_ok += 1
            except Exception as e:  # noqa: BLE001
                n_err += 1
                print(f"  ERROR {relpath}: {e}", file=sys.stderr)
            done += 1
            if done % progress_every == 0:
                print(f"  {done}/{len(jobs)} pcaps "
                      f"({len(all_flows):,} flows, {time.time() - t0:.0f}s)",
                      file=sys.stderr)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_reassemble_one, p, l, r, max_flows, max_pkts): r
                    for p, l, r in jobs}
            for fut in as_completed(futs):
                relpath = futs[fut]
                try:
                    all_flows.extend(fut.result())
                    n_ok += 1
                except Exception as e:  # noqa: BLE001
                    n_err += 1
                    print(f"  ERROR {relpath}: {e}", file=sys.stderr)
                done += 1
                if done % progress_every == 0:
                    print(f"  {done}/{len(jobs)} pcaps "
                          f"({len(all_flows):,} flows, {time.time() - t0:.0f}s)",
                          file=sys.stderr)

    elapsed = time.time() - t0
    if not all_flows:
        raise RuntimeError("no flows reassembled")

    df = pd.DataFrame(all_flows)
    keep = [c for c in KEEP_COLS if c in df.columns]
    df = df[keep]
    # A flow needs a start time and both endpoints to be usable.
    df = df.dropna(subset=["_t0", "Src IP", "Dst IP"])

    print(f"\n  reassembled {len(all_flows):,} flows from {n_ok} pcaps "
          f"({n_err} errors) in {elapsed:.1f}s", file=sys.stderr)
    return df


def main():
    ap = argparse.ArgumentParser(description="Build scapy-reassembled PCAP corpus")
    ap.add_argument("--per-class", type=int, default=None,
                    help="Cap pcaps per recon class (default: all eligible)")
    ap.add_argument("--per-class-benign", type=int, default=None,
                    help="Override the cap for Benign pcaps (they're large/slow)")
    ap.add_argument("--classes", type=str, default=None,
                    help="Comma-separated recon classes to include (default: all mapped)")
    ap.add_argument("--workers", type=int, default=1,
                    help="Parallel reassembly workers (default 1)")
    ap.add_argument("--max-flows", type=int, default=50_000,
                    help="Max flows a single pcap can contribute (default 50000)")
    ap.add_argument("--max-pkts", type=int, default=5_000_000,
                    help="Max packets to read from a single pcap (default 5000000)")
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = ap.parse_args()

    classes = args.classes.split(",") if args.classes else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase 9: PCAP Corpus Builder ===")
    files = load_recon()
    selected = select(files, args.per_class, classes, args.per_class_benign)
    n_classes = len(set(f["class"] for f in selected))
    print(f"  selected {len(selected)} pcaps across {n_classes} recon classes")
    print(f"  output: {out_dir}\n")

    df = reassemble(selected, workers=args.workers, max_flows=args.max_flows,
                    max_pkts=args.max_pkts)

    # One parquet per class lets training stream class-by-class.
    manifest = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_pcaps": len(selected),
        "n_flows": int(len(df)),
        "out_dir": str(out_dir),
        "classes": {},
    }
    for cls in WINDOW_CLASSES:
        sub = df[df["Label"] == cls]
        if sub.empty:
            manifest["classes"][cls] = {"n_flows": 0, "file": None}
            continue
        fname = f"flows_{cls.replace(' ', '_').replace('/', '_')}.parquet"
        sub.to_parquet(out_dir / fname, index=False)
        manifest["classes"][cls] = {
            "n_flows": int(len(sub)),
            "file": fname,
            "n_hosts": int(sub["Src IP"].nunique()),
        }

    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n=== Corpus Summary ===")
    print(f"  total flows: {len(df):,}")
    print(f"  {'class':25s} {'flows':>10s} {'hosts':>8s}")
    for cls in WINDOW_CLASSES:
        c = manifest["classes"][cls]
        hosts = c.get("n_hosts", 0)
        print(f"  {cls:25s} {c['n_flows']:10,} {hosts:8,}")
    print(f"\n  manifest: {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
