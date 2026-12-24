#!/usr/bin/env python3
"""E6 Phase 1 gate: do raw-ARP per-pcap features separate ARP Spoofing
captures from Benign/Recon/DoS controls? Logistic-regression AUC, pcap-level,
stratified holdout. Gate: AUC >= 0.7 to proceed to Phase 2.

Fast struct-based pcap reader (no scapy); caps at MAX_PACKETS per pcap —
ARP statistics saturate well before flood-capture packet counts matter.
"""
from __future__ import annotations

import argparse
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MAX_PACKETS = 300_000


def arp_features(path: Path) -> dict:
    data = path.read_bytes()
    magic = data[:4]
    endian = "<" if magic == b"\xd4\xc3\xb2\xa1" else ">"
    off = 24
    req = rep = gratuitous = unsolicited = 0
    ip_to_macs: dict[str, set] = defaultdict(set)
    mac_to_ips: dict[str, set] = defaultdict(set)
    req_targets: set = set()
    sender_mac_counts: Counter = Counter()
    t_first = t_last = None
    n_seen = 0
    while off + 16 <= len(data) and n_seen < MAX_PACKETS:
        ts_sec, ts_usec, incl, _orig = struct.unpack(endian + "IIII", data[off:off + 16])
        off += 16
        pkt = data[off:off + incl]
        off += incl
        n_seen += 1
        ts = ts_sec + ts_usec / 1e6
        t_first = ts if t_first is None else t_first
        t_last = ts
        if len(pkt) < 42:
            continue
        base = 12
        for _ in range(2):
            etype = struct.unpack(">H", pkt[base:base + 2])[0]
            if etype not in (0x8100, 0x88A8):
                break
            base += 4
        if base + 28 > len(pkt) or struct.unpack(">H", pkt[base:base + 2])[0] != 0x0806:
            continue
        hwtype, ptype, hlen, plen, op = struct.unpack(">HHBBH", pkt[base + 2:base + 10])
        if hwtype != 1 or ptype != 0x0800 or hlen != 6 or plen != 4:
            continue
        hwsrc = ":".join(f"{b:02x}" for b in pkt[base + 10:base + 16])
        psrc = ".".join(str(b) for b in pkt[base + 16:base + 20])
        pdst = ".".join(str(b) for b in pkt[base + 26:base + 30])
        sender_mac_counts[hwsrc] += 1
        ip_to_macs[psrc].add(hwsrc)
        mac_to_ips[hwsrc].add(psrc)
        if op == 1:
            req += 1
            req_targets.add(pdst)
        elif op == 2:
            rep += 1
            if psrc == pdst:
                gratuitous += 1
            if psrc not in req_targets:
                unsolicited += 1
    dur = max(t_last - t_first, 1.0) if t_last else 1.0
    total = req + rep
    return {
        "n_arp": total,
        "req_share": req / total if total else 0.0,
        "gratuitous_ratio": gratuitous / rep if rep else 0.0,
        "unsolicited_ratio": unsolicited / rep if rep else 0.0,
        "ip_mac_conflicts": sum(1 for v in ip_to_macs.values() if len(v) >= 2),
        "mac_ip_conflicts": sum(1 for v in mac_to_ips.values() if len(v) >= 2),
        "arp_rate": total / dur,
        "distinct_sender_macs": len(sender_mac_counts),
        "distinct_sender_ips": len(ip_to_macs),
        "top_sender_mac_share": (max(sender_mac_counts.values()) / total
                                 if sender_mac_counts else 0.0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    for folder, label in [("Spoofing Pcaps", 1), ("Benign Pcaps", 0),
                          ("Recon Pcaps", 0), ("DoS_Pcaps", 0)]:
        for p in sorted(Path(args.root).glob(f"{folder}/*.pcap")):
            try:
                rows.append({"file": p.name, "family": folder, "y": label,
                             **arp_features(p)})
                print(f"  {folder} {p.name} n_arp={rows[-1]['n_arp']}", flush=True)
            except Exception as e:
                print(f"  skip {p.name}: {e}", flush=True)
    feats = [k for k in rows[0] if k not in ("file", "family", "y")]
    X = [[r[f] for f in feats] for r in rows]
    y = [r["y"] for r in rows]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    clf.fit(Xtr, ytr)
    auc = roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])
    print(f"\nn={len(rows)} (ARP={sum(y)}, controls={len(y) - sum(y)})  AUC={auc:.4f}")
    print("\nFeature means (ARP vs control):")
    for f in feats:
        a = sum(r[f] for r in rows if r["y"] == 1) / max(sum(y), 1)
        c = sum(r[f] for r in rows if r["y"] == 0) / max(len(y) - sum(y), 1)
        print(f"  {f:<24} ARP={a:.4f}  control={c:.4f}")
    print(f"\nGATE: {'PASS' if auc >= 0.7 else 'FAIL'} (threshold 0.7)")
    Path(args.out).write_text(json.dumps(
        {"auc": round(float(auc), 4), "n": len(rows), "n_arp": sum(y),
         "features": feats, "rows": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
