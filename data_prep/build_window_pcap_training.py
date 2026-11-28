"""Build window-model training rows from scapy-reassembled PCAPs.

Reassembly uses the deployed FlowReassembler so training shapes match inference;
payload features are included and the reassembler's _t0 is mapped to _ts.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_live_flows as R  # noqa: E402  (deployed FlowReassembler / aggregate_flow)
from data_prep.payload_features import FLOW_PAYLOAD_COLS  # noqa: E402
from scapy.utils import PcapReader  # noqa: E402

RECON = ROOT / "Datasets" / "real-data" / "recon.json"
PCAP_ROOT = ROOT / "Datasets" / "ACI-IoT" / "pcap_combined" / "Combined_Pcaps"
DEFAULT_OUT = ROOT / "Datasets" / "real-data" / "window-training"

# Family processing order: DoS first (the long pole), Benign last (sampled).
FAMILY_ORDER = ["DoS", "Recon", "Spoofing", "Brute Force", "Benign"]

# triangulated class -> model-facing Label (same fold as extract_real_data.py).
LABEL_MAP = {
    "Host Discovery": "Host Discovery",
    "Ping Sweep": "Ping Sweep",
    "OS Scan": "OS Scan",
    "Vulnerability Scan": "Vulnerability Scan",
    "Port Scan": "Port Scan",
    "ICMP Flood": "ICMP Flood",
    "Slowloris": "Slowloris",
    "SYN Flood": "SYN Flood",
    "UDP Flood": "UDP Flood",
    "DNS Flood": "DNS Flood",
    "Dictionary Attack": "Dictionary Attack",
    "ARP Spoofing": "ARP Spoofing",
    "Benign": "Benign",
    "gap-benign": "Benign",
}

# Host Discovery / ARP Spoofing are extracted but excluded here: the GRU does not
# route those shapes, and the trainer filters to this list.
CLASS_NAMES = [
    "Benign", "SYN Flood", "DNS Flood", "ICMP Flood",
    "Port Scan", "OS Scan", "Vulnerability Scan",
    "Ping Sweep", "Slowloris", "Dictionary Attack",
]

# flush_stale is O(open flows); above this a per-batch scan is not worth it.
FLUSH_SCAN_MAX = 200_000

META_COLS = ["_file", "_date", "_vantage", "_tri_class", "Label", "Family", "Split"]

# Columns windowing_expanded reads; must be present in every fragment schema.
_BASE_FEATURE_COLS = [
    "Src IP", "Dst IP", "Src Port", "Dst Port", "Protocol",
    "Flow Duration", "Flow IAT Mean", "Flow Bytes/s",
    "Total Fwd Packet", "Total Bwd packets",
    "Total Length of Fwd Packet", "Total Length of Bwd Packet",
    "Fwd Packet Length Mean", "Bwd Packet Length Mean",
    "_t0", "_tlast",
]

# String / nullable-int dtype policy (mirrors extract_real_data.py).
STR_COLS = {"Src IP", "Dst IP"}
PORT_NULLABLE = {"Src Port", "Dst Port", "Protocol"}


def probe_flow() -> dict:
    """One-packet flow used to derive the canonical payload-bearing schema.

    include_payload=True makes the 15 payload columns part of that schema;
    include_payload_bytes=True makes _payload_bytes part of it too.
    """
    d = {"pkts": 1, "bytes": 0, "plen": [0.0], "iat": [], "first": 0.0,
         "last": 0.0, "hdr": 80,
         "flags": {"fin": 0, "syn": 0, "rst": 0, "psh": 0,
                   "ack": 0, "urg": 0, "cwr": 0, "ece": 0},
         "seg_size": [], "init_win": 0,
         "payloads": [b"\x00"], "payload_times": [0.0]}
    return R.aggregate_flow({"src": "0.0.0.0", "dst": "0.0.0.0", "proto": 6,
                             "sport": 0, "dport": 0, "t0": 0.0, "tlast": 1e-6,
                             "dirs": {1: dict(d), 0: dict(d)}},
                            include_payload=True,
                            include_payload_bytes=True)


def canonical_schema() -> tuple[list[str], dict[str, str], pa.Schema]:
    """(all_cols, pandas dtype map, pyarrow schema) for every fragment."""
    row = probe_flow()
    cols = list(row.keys())
    dt: dict[str, str] = {}
    for c in cols:
        v = row[c]
        if c == "_payload_bytes":
            dt[c] = "binary"
        elif c in PORT_NULLABLE:
            dt[c] = "Int64"
        elif c in STR_COLS:
            dt[c] = "string"
        elif v is None:
            dt[c] = "float64"
        elif isinstance(v, (int, np.integer)) and not isinstance(v, bool):
            dt[c] = "int64"
        else:
            dt[c] = "float64"
    all_cols = META_COLS + cols
    all_dt = {c: "string" for c in META_COLS} | dt

    def _patype(c: str) -> pa.DataType:
        d = all_dt[c]
        if d == "binary":
            return pa.binary()
        if d == "string":
            return pa.string()
        if d in ("int64", "Int64"):
            return pa.int64()
        return pa.float64()

    return all_cols, all_dt, pa.schema([(c, _patype(c)) for c in all_cols])


ALL_COLS, ALL_DT, PA_SCHEMA = canonical_schema()


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize columns/dtypes to the canonical schema; fill missing columns with 0.0.

    The fill is defensive so every fragment shares one schema. ``_payload_bytes``
    (binary) is left untouched: pandas has no ``astype("binary")``, and the
    column must keep its bytes values for the parquet writer.
    """
    for c in ALL_COLS:
        if c not in df.columns:
            if c == "_payload_bytes":
                df[c] = b""
            elif c in STR_COLS or c in META_COLS:
                df[c] = None
            else:
                df[c] = 0.0
    payload = df["_payload_bytes"]
    df = df.drop(columns=["_payload_bytes"])
    cast_map = {c: d for c, d in ALL_DT.items() if c != "_payload_bytes"}
    df = df[[c for c in ALL_COLS if c != "_payload_bytes"]].astype(cast_map)
    df["_payload_bytes"] = payload
    # Restore the canonical column order.
    df = df[ALL_COLS]
    return df


def _zero_row_frame() -> pd.DataFrame:
    return _normalize(pd.DataFrame([probe_flow()])).iloc[0:0].copy()


def _max_rss_gb() -> float:
    import resource
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return v / 1024.0 / 1024.0 / 1024.0  # bytes -> GB
    return v / 1024.0 / 1024.0  # kB -> GB (Linux)


def _mem_free_pct() -> float | None:
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True,
                             timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"System-wide memory free percentage:\s*([\d.]+)%", out)
    if m:
        return float(m.group(1))
    def _pages(key: str) -> int | None:
        m = re.search(rf"{key}[\s:]*:\s*([\d,]+)", out)
        return int(m.group(1).replace(",", "")) if m else None
    free, purge, pages_total = _pages("Pages free"), _pages("Pages purgeable"), _pages(r"pages with")
    if None in (free, purge, pages_total):
        return None
    return (free + purge) * 100.0 / pages_total


def _memory_guard(min_free_pct: float, wait_s: int, what: str) -> None:
    """Wait for free memory to recover, else abort with a resume hint."""
    if min_free_pct <= 0:
        return
    t0 = time.time()
    while True:
        pct = _mem_free_pct()
        if pct is None or pct >= min_free_pct:
            return
        left = wait_s - (time.time() - t0)
        if left <= 0:
            print(f"\n[MEM-GUARD] ABORT: free memory {pct:.0f}% < {min_free_pct:g}% "
                  f"after {wait_s}s waiting (at {what}).\n"
                  f"  Re-run the same command to resume — done files are skipped.\n"
                  f"  If this recurs, lower --batch-pkts or raise --min-free-pct.\n",
                  file=sys.stderr)
            raise SystemExit(3)
        time.sleep(1)


def extract_file(path: Path, batch_pkts: int,
                 max_open_flows: int | None = None) -> tuple[pd.DataFrame, int]:
    """Reassemble one capture, draining rows per batch to keep memory flat.

    include_payload=True computes the 15 payload features at flush time;
    max_open_flows bounds pooled floods where every packet is a new 5-tuple.
    """
    buffer: list[dict] = []
    reas = R.FlowReassembler(timeout_s=R.FLOW_TIMEOUT_S, max_pkts=R.MAX_FLOW_PKS,
                             on_flush=buffer.append, include_payload=True,
                             include_payload_bytes=True,
                             max_open_flows=max_open_flows)
    chunks: list[pd.DataFrame] = []
    pkts = 0
    since_drain = 0

    def _drain() -> None:
        if buffer:
            chunks.append(pd.DataFrame(buffer))
            buffer.clear()

    with PcapReader(str(path)) as reader:
        for pkt in reader:
            pkts += 1
            reas.handle(pkt)
            since_drain += 1
            if since_drain >= batch_pkts:
                if len(reas.open_flows) < FLUSH_SCAN_MAX:
                    reas.flush_stale(reas.last_t or 0.0)
                _drain()
                since_drain = 0
    if len(reas.open_flows) < FLUSH_SCAN_MAX:
        reas.flush_stale(reas.last_t or 0.0)
    reas.flush_all()
    _drain()

    df = pd.concat(chunks, ignore_index=True) if chunks else _zero_row_frame()
    return df, pkts


def load_manifest(path: Path) -> dict:
    if path.exists():
        m = json.loads(path.read_text())
        m.setdefault("files", {})
        return m
    return {"files": {}}


def save_manifest(manifest: dict, path: Path) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=1))
    os.replace(tmp, path)


def assign_split(rec: dict) -> str:
    """Deterministic 85/15 train/heldout split by file path (host-honest)."""
    import hashlib
    h = int(hashlib.sha256(f"split|{rec['path']}".encode()).hexdigest()[:8], 16) % 100
    return "train" if h < 85 else "heldout"


def select(files: list[dict], per_class: int | None,
           classes: list[str] | None, families: list[str] | None) -> list[dict]:
    """Select pcaps. ``per_class`` caps each class (smallest-first); else all."""
    by_class: dict[str, list[dict]] = defaultdict(list)
    for f in files:
        if families and f["family"] not in families:
            continue
        by_class[f["class"]].append(f)

    if classes:
        by_class = {k: v for k, v in by_class.items() if k in classes}

    selected = []
    for cls, pool in by_class.items():
        pool = sorted(pool, key=lambda f: f.get("size", 0))  # smallest first
        if per_class is not None:
            pool = pool[:per_class]
        selected.extend(pool)
    return selected


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Phase 9: build the window model's training set from "
                    "scapy-reassembled PCAPs (resumable, memory-bounded).")
    ap.add_argument("--recon", default=str(RECON))
    ap.add_argument("--pcaps-root", default=str(PCAP_ROOT))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--per-class", type=int, default=None,
                    help="Cap pcaps per class (smallest-first). Omit for the full corpus.")
    ap.add_argument("--classes", default=None,
                    help="Comma-separated class filter (default: all).")
    ap.add_argument("--family", action="append", choices=list(FAMILY_ORDER), default=None,
                    help="Restrict to one or more families (repeatable).")
    ap.add_argument("--files", action="append", default=None,
                    help="Explicit relpath(s) to extract (bypasses selection).")
    ap.add_argument("--batch-pkts", type=int, default=50_000,
                    help="Packets per drain batch (default 50000).")
    ap.add_argument("--max-open-flows", type=int, default=200_000,
                    help="High-water mark on concurrently-open flows (pooled-flood "
                         "bound). 0 = no bound. Default 200000.")
    ap.add_argument("--max-file-mb", type=float, default=0.0,
                    help="Never extract a file above this size (MB). 0 = no cap.")
    ap.add_argument("--redo", action="store_true",
                    help="Re-extract files the manifest marks done.")
    ap.add_argument("--min-free-pct", type=float, default=8.0,
                    help="Memory guard: abort if host free memory stays below this %% "
                         "at a file boundary (0 disables).")
    ap.add_argument("--memory-wait-s", type=int, default=60,
                    help="How long the memory guard waits for free memory to recover.")
    ap.add_argument("--consolidate", action="store_true",
                    help="After extracting: merge each family's fragments into "
                         "consolidated/<Family>.parquet (streamed; bounded memory).")
    return ap.parse_args()


def consolidate(out_dir: Path) -> None:
    print(f"[consolidate] {out_dir}")
    (out_dir / "consolidated").mkdir(parents=True, exist_ok=True)
    for fam in FAMILY_ORDER:
        frags = sorted((out_dir / "flows" / fam).glob("*.parquet"))
        if not frags:
            continue
        dst = out_dir / "consolidated" / f"{fam}.parquet"
        tmp = dst.with_name(dst.name + ".tmp")
        writer = pq.ParquetWriter(str(tmp), schema=PA_SCHEMA, compression="zstd")
        n_rows = 0
        for frag in frags:
            t = pa.Table.from_arrays(pq.read_table(str(frag)).columns, schema=PA_SCHEMA)
            writer.write_table(t)
            n_rows += t.num_rows
            del t
        writer.close()
        os.replace(tmp, dst)
        print(f"  {fam:<12} {len(frags):>4} fragment(s) -> {n_rows:>12,} rows  {dst}")
        gc.collect()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    recon_path = Path(args.recon)
    pcaps_root = Path(args.pcaps_root)

    if not recon_path.exists():
        raise SystemExit(f"No recon manifest at {recon_path} — run data_prep/recon_pcap.py first.")
    recon = json.loads(recon_path.read_text())
    by_path = {f["path"]: f for f in recon["files"]}

    flows_dir = out_dir / "flows"
    flows_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = load_manifest(manifest_path)

    classes = [c.strip() for c in args.classes.split(",")] if args.classes else None
    if args.files:
        missing = [p for p in args.files if p not in by_path]
        if missing:
            raise SystemExit(f"Files not in the recon manifest: {missing[:5]}")
        selected = [by_path[p] for p in args.files]
    else:
        selected = select(recon["files"], args.per_class, classes, args.family)
    selected.sort(key=lambda f: (
        FAMILY_ORDER.index(f["family"]) if f["family"] in FAMILY_ORDER else 99,
        f.get("size", 0), f["path"]))

    manifest.setdefault("config", {})["args"] = vars(args)
    manifest["config"]["script"] = "build_window_pcap_training.py"
    manifest["config"]["python"] = sys.version.split()[0]
    save_manifest(manifest, manifest_path)

    per_fam: dict[str, list[dict]] = defaultdict(list)
    for f in selected:
        per_fam[f["family"]].append(f)
    total_gb = sum(f.get("size", 0) for f in selected) / 2**30
    biggest = max(selected, key=lambda f: f.get("size", 0)) if selected else None
    free = _mem_free_pct()
    print(f"[build] {len(selected)} file(s) in scope, {total_gb:.2f} GB across "
          + ", ".join(f"{k} {len(v)}" for k, v in sorted(per_fam.items(),
                                                        key=lambda kv: -sum(x.get('size', 0) for x in kv[1]))))
    if biggest:
        print(f"[build] long pole: {biggest['path']} ({biggest.get('size', 0) / 2**30:.2f} GB)  |  "
              f"batch {args.batch_pkts:,} pkts  |  min-free {args.min_free_pct:g}%")
    if free is not None:
        print(f"[build] host free memory now {free:.0f}% — "
              + ("close apps if below ~30%." if free < 30 else "ample headroom."))
    if not selected:
        print("[build] no files selected — nothing to do.")
        return 0

    t_start = time.time()
    n_done = n_skip = n_fail = 0
    totals = {"flows": 0, "pkts": 0, "bytes": 0, "secs": 0.0}

    for i, rec in enumerate(selected, 1):
        rel = rec["path"]
        entry = manifest["files"].get(rel, {})
        status = entry.get("status")
        if not args.redo and status == "done":
            n_skip += 1
            continue

        label = LABEL_MAP.get(rec.get("class"))
        if label is None:
            manifest["files"][rel] = {"status": "failed",
                                      "error": f"unknown class {rec.get('class')!r}"}
            save_manifest(manifest, manifest_path)
            n_fail += 1
            print(f"[{i}/{len(selected)}] !! {rel}: no Label mapping — skipped")
            continue

        # Smallest-first order means small files fill the mass cap first.
        if args.max_file_mb > 0 and rec.get("size", 0) > args.max_file_mb * 2**20:
            manifest["files"][rel] = {"status": "skipped-mass",
                                      "label": label, "size": rec.get("size", 0)}
            save_manifest(manifest, manifest_path)
            n_skip += 1
            print(f"[{i}/{len(selected)}] .. {rel}: skipped-mass "
                  f"({rec.get('size', 0) / 2**20:.0f} MB > {args.max_file_mb:g} MB)")
            continue

        _memory_guard(args.min_free_pct, args.memory_wait_s,
                      f"{rec['family']}/{Path(rel).name}")

        t0 = time.time()
        try:
            df, pkts = extract_file(pcaps_root / rel, args.batch_pkts,
                                    max_open_flows=(args.max_open_flows or None))
        except Exception as e:
            manifest["files"][rel] = {"status": "failed",
                                      "error": f"{type(e).__name__}: {str(e)[:160]}"}
            save_manifest(manifest, manifest_path)
            n_fail += 1
            print(f"[{i}/{len(selected)}] !! {rel}: FAILED — {type(e).__name__}: {str(e)[:120]}")
            continue

        df["_file"] = rel
        df["_date"] = rec.get("date")
        df["_vantage"] = rec.get("vantage")
        df["_tri_class"] = rec.get("class")
        df["Label"] = label
        df["Family"] = rec["family"]
        df["Split"] = assign_split(rec)
        df = _normalize(df)
        frag = flows_dir / rec["family"] / (Path(rel).stem + ".parquet")
        frag.parent.mkdir(parents=True, exist_ok=True)
        tmp = frag.with_suffix(".parquet.tmp")
        pq.write_table(pa.Table.from_pandas(df, schema=PA_SCHEMA, preserve_index=False),
                       str(tmp), compression="zstd")
        os.replace(tmp, frag)

        secs = time.time() - t0
        manifest["files"][rel] = {"status": "done", "flows": int(len(df)),
                                  "pkts": int(pkts), "seconds": round(secs, 1),
                                  "label": label, "family": rec["family"],
                                  "split": assign_split(rec), "size": rec.get("size", 0)}
        save_manifest(manifest, manifest_path)
        n_done += 1
        totals["flows"] += len(df)
        totals["pkts"] += pkts
        totals["bytes"] += rec.get("size", 0)
        totals["secs"] += secs
        gc.collect()
        free_pct = _mem_free_pct()
        free_s = f"{free_pct:.0f}%" if free_pct is not None else "?%"
        print(f"[{i}/{len(selected)}] {rec['family']:<12} {Path(rel).name:<38} "
              f"{rec.get('size', 0) / 2**20:>9.1f} MB -> {len(df):>9,} flows "
              f"{pkts:>9,} pkts  {secs:>6.1f}s  "
              f"(maxrss {_max_rss_gb():.1f} GB, free {free_s}, "
              f"{totals['bytes'] / 2**30:.2f} GB done)", flush=True)

    save_manifest(manifest, manifest_path)

    done = [e for e in manifest["files"].values() if e.get("status") == "done"]
    print(f"\n[build] {len(selected)} selected: {n_done} extracted this run, "
          f"{n_skip} skipped (resume), {n_fail} failed; {len(done)} done in manifest")
    print(f"  totals this run: {totals['flows']:,} flows, {totals['pkts']:,} packets, "
          f"{totals['secs'] / 60:.1f} min, in {time.time() - t_start:.0f} s wall")
    rows_by_class: dict[str, int] = defaultdict(int)
    for e in done:
        rows_by_class[e.get("label", "?")] += e.get("flows", 0)
    print("  rows by class (manifest):")
    for cls in sorted(rows_by_class, key=lambda c: -rows_by_class[c]):
        print(f"    {cls:20s} {rows_by_class[cls]:>10,}")

    if args.consolidate:
        consolidate(out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
