"""Shared 13-class ACI-IoT taxonomy, kept dependency-free for all importers."""
from __future__ import annotations

TAXONOMY_13 = [
    "Benign",
    "DNS Flood",
    "Dictionary Attack",
    "ICMP Flood",
    "OS Scan",
    "Ping Sweep",
    "Port Scan",
    "SYN Flood",
    "Slowloris",
    "Vulnerability Scan",
    "Host Discovery",
    "ARP Spoofing",
    "UDP Flood",
]

# The pcap actor head cannot reliably distinguish these scans, so routing may
# use it to recover missed scans but not to arbitrate scan-vs-scan verdicts.
SCAN_CLASSES = [
    "Port Scan", "OS Scan", "Vulnerability Scan", "Ping Sweep",
    "Host Discovery",
]

# Their signature is a population property, so the window model carries them.
CARDINALITY_CLASSES = [
    "SYN Flood", "ICMP Flood", "DNS Flood", "UDP Flood",
    "Port Scan", "Ping Sweep",
]
