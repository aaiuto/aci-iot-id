"""Unit tests for kg/store.py key-resolution helpers."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kg.store import (  # noqa: E402
    norm_key,
    resolve_class_key,
    _is_attack,
)


class TestNormKey:

    def test_simple_label(self):
        assert norm_key("SYN Flood") == "synflood"

    def test_benign(self):
        assert norm_key("Benign") == "benign"

    def test_with_special_chars(self):
        assert norm_key("DNS-Flood!") == "dnsflood"

    def test_case_insensitive(self):
        assert norm_key("PORT SCAN") == "portscan"

    def test_with_spaces(self):
        assert norm_key("Port Scan") == "portscan"

    def test_icmp_flood(self):
        assert norm_key("ICMP Flood") == "icmpflood"

    def test_dictionary_attack(self):
        assert norm_key("Dictionary Attack") == "dictionaryattack"


class TestResolveClassKey:

    def test_identity_for_standard_classes(self):
        assert resolve_class_key("SYN Flood") == "synflood"
        assert resolve_class_key("Benign") == "benign"
        assert resolve_class_key("Port Scan") == "portscan"

    def test_udp_flood_resolves_directly(self):
        assert resolve_class_key("udp flood") == "udpflood"

    def test_udp_flood_case_insensitive(self):
        assert resolve_class_key("UDP FLOOD") == "udpflood"

    def test_empty_string(self):
        assert resolve_class_key("") == ""


class TestIsAttack:

    def test_benign_is_not_attack(self):
        assert _is_attack("Benign") is False
        assert _is_attack("benign") is False

    def test_known_attacks_are_attacks(self):
        assert _is_attack("SYN Flood") is True
        assert _is_attack("DNS Flood") is True
        assert _is_attack("Port Scan") is True
        assert _is_attack("ICMP Flood") is True
        assert _is_attack("Slowloris") is True

    def test_unknown_class_is_not_attack(self):
        assert _is_attack("UnknownAttack") is False
        assert _is_attack("CustomLabel") is False

    def test_case_insensitive(self):
        assert _is_attack("syn flood") is True
        assert _is_attack("SYN FLOOD") is True

    def test_empty_string(self):
        assert _is_attack("") is False
