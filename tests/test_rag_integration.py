"""Unit tests for rag_system/rag_integration.py pure helpers."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rag_system"))

from rag_integration import (  # noqa: E402
    clean_stix_text,
    truncate_text,
    norm_key,
    load_profiles,
    DEFAULT_CLASS_ALIASES,
)


class TestCleanStixText:

    def test_simple_text(self):
        assert clean_stix_text("Hello world") == "Hello world"

    def test_strips_technique_prefix(self):
        text = "Technique: SYN Flood. Description: This is the actual description."
        result = clean_stix_text(text)
        assert result == "This is the actual description."

    def test_strips_vulnerability_prefix(self):
        text = "Vulnerability: CVE-2023-1234. Description: A buffer overflow in the handler."
        result = clean_stix_text(text)
        assert result == "A buffer overflow in the handler."

    def test_strips_tactics_suffix(self):
        text = "This is the description. Tactics: Reconnaissance, Execution."
        result = clean_stix_text(text)
        assert "Tactics" not in result
        assert "This is the description" in result

    def test_strips_mitigates_suffix(self):
        text = "This is the description. Mitigates: Update software, Patch system."
        result = clean_stix_text(text)
        assert "Mitigates" not in result
        assert "This is the description" in result

    def test_strips_markdown_links(self):
        text = "This is a [reference](https://example.com) document."
        result = clean_stix_text(text)
        assert "[reference](https://example.com)" not in result
        assert "reference" in result

    def test_strips_stix_links(self):
        text = "See [https://nvd.nist.gov/vuln/detail/CVE-2023-1234] NVD entry."
        result = clean_stix_text(text)
        # STIX-style links keep the URL text.
        assert "https://nvd.nist.gov" in result
        assert "NVD entry" in result

    def test_strips_citation_markers(self):
        text = "This is the description (Citation: MITRE-2023)."
        result = clean_stix_text(text)
        assert "Citation" not in result
        assert "description" in result

    def test_collapses_whitespace(self):
        text = "Hello    world   foo"
        result = clean_stix_text(text)
        assert result == "Hello world foo"

    def test_empty_string(self):
        assert clean_stix_text("") == ""

    def test_none(self):
        assert clean_stix_text(None) == ""

    def test_complex_stix_text(self):
        text = (
            "Technique: SYN Flood. Description: A SYN flood attack sends many "
            "SYN requests to a target. Tactics: Denial of Service.\n"
            "[https://nvd.nist.gov] NVD entry (Citation: MITRE-2023)."
        )
        result = clean_stix_text(text)
        assert "SYN flood attack" in result
        assert "Tactics" not in result
        assert "Citation" not in result


class TestTruncateText:

    def test_short_text_unchanged(self):
        assert truncate_text("Short text") == "Short text"

    def test_long_text_truncated(self):
        long_text = " ".join(["word"] * 100)
        result = truncate_text(long_text)
        assert "…" in result
        assert len(result) < len(long_text)

    def test_truncates_at_word_boundary(self):
        long_text = " ".join(["word"] * 50)
        assert truncate_text(long_text, limit=20) == "word word word word …"


class TestNormKey:

    def test_simple_label(self):
        assert norm_key("SYN Flood") == "synflood"

    def test_benign(self):
        assert norm_key("Benign") == "benign"

    def test_with_special_chars(self):
        assert norm_key("DNS-Flood!") == "dnsflood"

    def test_case_insensitive(self):
        assert norm_key("syn flood") == norm_key("SYN FLOOD")
        assert norm_key("syn flood") == "synflood"

    def test_with_spaces(self):
        assert norm_key("Port Scan") == "portscan"


class TestLoadProfiles:

    def test_missing_file_returns_empty_dict(self, tmp_path):
        path = tmp_path / "nonexistent.json"
        result = load_profiles(path)
        assert result == {}

    def test_invalid_json_returns_empty_dict(self, tmp_path):
        path = tmp_path / "profiles.json"
        path.write_text("not valid json {{{")
        result = load_profiles(path)
        assert result == {}

    def test_valid_profiles(self, tmp_path):
        path = tmp_path / "profiles.json"
        data = {
            "classes": {
                "synflood": {"techniques": ["SYN Flood"], "mitigations": ["Patch"]},
                "benign": {"techniques": ["Benign"]},
            }
        }
        path.write_text(json.dumps(data))
        result = load_profiles(path)
        assert "synflood" in result
        assert "benign" in result
        assert result["synflood"]["techniques"] == ["SYN Flood"]

    def test_no_classes_key(self, tmp_path):
        path = tmp_path / "profiles.json"
        path.write_text(json.dumps({"other_key": "value"}))
        result = load_profiles(path)
        assert result == {}


class TestDefaultClassAliases:

    def test_no_aliases_for_the_deployed_taxonomy(self):
        # The deployed 13-class taxonomy needs no aliases: every emitted class
        # resolves directly to its profile/node.
        assert DEFAULT_CLASS_ALIASES == {}
