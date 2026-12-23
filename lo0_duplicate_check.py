#!/usr/bin/env python3
"""Diagnostic: does sniffing lo0 deliver each injected packet once or twice?

Run under sudo:
  sudo python3 lo0_duplicate_check.py

Sends exactly 20 UDP packets with unique payloads on lo0, then sniffs lo0
and reports how many copies of each payload were delivered. If each
payload arrives twice, the live loopback test double-counts every packet
in flow features (no dedup in FlowReassembler.handle).
"""
import threading
import time

from scapy.all import IP, UDP, Raw, sendp, sniff


def sender():
    time.sleep(1.0)
    for i in range(20):
        pkt = IP(src="192.168.1.42", dst="8.8.8.8") / UDP(sport=40000 + i, dport=53) / \
              Raw(load=f"pkt-{i:03d}".encode())
        sendp(pkt, iface="lo0", verbose=False)
        time.sleep(0.05)


threading.Thread(target=sender, daemon=True).start()
pkts = sniff(iface="lo0", timeout=5, store=True)
seen = []
for p in pkts:
    if p.haslayer(Raw):
        seen.append(p[Raw].load.decode(errors="replace"))
print(f"packets sniffed: {len(seen)}")
from collections import Counter
counts = Counter(seen)
print(f"unique payloads: {len(counts)}")
print(f"payloads delivered twice: {sum(1 for v in counts.values() if v == 2)}")
print(f"payloads delivered once:  {sum(1 for v in counts.values() if v == 1)}")
print("VERDICT:", "DUPLICATE DELIVERY" if any(v > 1 for v in counts.values())
      else "single delivery")
