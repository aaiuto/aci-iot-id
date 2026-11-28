"""Payload feature extraction for the expanded IoT model.

TLS is detected before DNS because a TLS ClientHello length field can match the
DNS flags pattern.
"""

import math
import re
from collections import Counter
from typing import Optional

_HTTP_RE = re.compile(
    rb"(GET|POST|PUT|DELETE|HEAD|OPTIONS|PATCH)\s+\S+\s+HTTP/\d"
)
_SMTP_RE = re.compile(rb"^(220|250|354|550)\s")
_TLS_PREFIXES = (b"\x16\x03\x01", b"\x16\x03\x02", b"\x16\x03\x03")
_DNS_FLAGS = (b"\x01\x00", b"\x81\x80", b"\x85\x80")  # standard query / response


def _is_tls(payload: bytes) -> bool:
    """True if the payload starts with a TLS handshake record (0x16 0x03xx)."""
    return len(payload) >= 2 and payload[0] == 0x16 and payload[1] == 0x03


def detect_protocol_flags(payload: bytes) -> dict:
    """Return 0/1 protocol-signature flags; TLS is checked before DNS (0x0100 collision)."""
    flags = {
        "has_http": 0,
        "has_https": 0,
        "has_dns": 0,
        "has_ssh": 0,
        "has_telnet": 0,
        "has_smtp": 0,
        "has_irc": 0,
    }
    if not payload or len(payload) < 4:
        return flags

    # TLS first: its length bytes can look like DNS flags.
    if _is_tls(payload):
        flags["has_https"] = 1
    else:
        if len(payload) >= 12 and payload[2:4] in _DNS_FLAGS:
            flags["has_dns"] = 1

    if _HTTP_RE.search(payload):
        flags["has_http"] = 1

    if b"SSH-" in payload:
        flags["has_ssh"] = 1

    # Telnet IAC (0xFF) in the first 10 bytes.
    if b"\xff" in payload[:10]:
        flags["has_telnet"] = 1

    if _SMTP_RE.search(payload):
        flags["has_smtp"] = 1

    if b" :IRC" in payload or b"NICK " in payload:
        flags["has_irc"] = 1

    return flags


def _shannon_entropy(payload: bytes) -> float:
    """Shannon entropy in bits/byte (0.0 for empty input)."""
    n = len(payload)
    if n == 0:
        return 0.0
    counts = Counter(payload)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_payload_features(payload: Optional[bytes]) -> dict:
    """Extract ~12 per-packet payload features (length, 7 signature flags, stats).

    Entropy is in bits/byte; empty/None payloads yield all-zero features.
    """
    if payload is None or len(payload) == 0:
        return {
            "payload_len": 0,
            "has_http": 0, "has_https": 0, "has_dns": 0,
            "has_ssh": 0, "has_telnet": 0, "has_smtp": 0, "has_irc": 0,
            "entropy": 0.0, "ascii_ratio": 0.0,
            "null_ratio": 0.0, "repeated_byte_ratio": 0.0,
        }

    n = len(payload)
    flags = detect_protocol_flags(payload)
    counts = Counter(payload)

    return {
        "payload_len": n,
        **flags,
        "entropy": _shannon_entropy(payload),
        "ascii_ratio": sum(1 for b in payload if 32 <= b <= 126) / n,
        "null_ratio": counts.get(0, 0) / n,
        "repeated_byte_ratio": max(counts.values()) / n,
    }


# (feature name, aggregation) pairs for the per-flow features.
_FLOW_AGGREGATIONS = [
    ("payload_len", "mean"),
    ("payload_len", "max"),
    ("payload_len", "min"),
    ("payload_len", "std"),
    ("has_http", "frac"),
    ("has_https", "frac"),
    ("has_dns", "frac"),
    ("has_ssh", "frac"),
    ("has_telnet", "frac"),
    ("has_smtp", "frac"),
    ("has_irc", "frac"),
    ("entropy", "mean"),
    ("ascii_ratio", "mean"),
    ("null_ratio", "mean"),
    ("repeated_byte_ratio", "mean"),
]

FLOW_PAYLOAD_COLS = [
    "payload_len_mean", "payload_len_max", "payload_len_min", "payload_len_std",
    "http_frac", "https_frac", "dns_frac",
    "ssh_frac", "telnet_frac", "smtp_frac", "irc_frac",
    "entropy_mean", "ascii_ratio_mean", "null_ratio_mean",
    "repeated_byte_ratio_mean",
]


def aggregate_flow_payload_features(
    packet_features: list[dict],
) -> dict:
    """Aggregate per-packet dicts into one FLOW_PAYLOAD_COLS dict per flow.

    No packet features (or all-empty payloads) yields zeros, neutral after
    standardization.
    """
    if not packet_features:
        return {col: 0.0 for col in FLOW_PAYLOAD_COLS}

    n = len(packet_features)
    result = {}

    for feat_name, agg in _FLOW_AGGREGATIONS:
        col = f"{feat_name}_{agg}" if agg != "frac" else f"{feat_name.replace('has_', '')}_frac"
        if agg == "frac":
            col = feat_name.replace("has_", "") + "_frac"
        else:
            col = f"{feat_name}_{agg}"

        values = [pf.get(feat_name, 0) for pf in packet_features]

        if agg == "mean":
            result[col] = sum(values) / n
        elif agg == "max":
            result[col] = max(values)
        elif agg == "min":
            result[col] = min(values)
        elif agg == "std":
            mean = sum(values) / n
            result[col] = (sum((v - mean) ** 2 for v in values) / n) ** 0.5
        elif agg == "frac":
            result[col] = sum(values) / n  # binary: fraction of packets with the flag

    return result
