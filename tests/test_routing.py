"""Unit tests for data_prep/routing.py verdict routing."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_prep.routing import (  # noqa: E402
    RouteArbiter,
    SCAN_DISPLAY_CLASS,
    TRUSTED_OVERRIDE_CLASSES_MIRROR,
    MIRROR_OVERRIDE_THRESHOLD,
    MAX_WINDOW_FLOWS,
    N_BUCKETS,
    DEFAULT_WINDOW_S,
    MEAN_DIMS,
    scan_family_fires,
)


class TestRouteArbiter:

    def test_trusted_override_classes_fail_closed(self):
        # No class is trusted by default: a missing routing config must
        # never let the window model override a per-flow verdict.
        assert TRUSTED_OVERRIDE_CLASSES_MIRROR == set()

    def test_module_defaults(self):
        assert MIRROR_OVERRIDE_THRESHOLD == 0.85
        assert MAX_WINDOW_FLOWS == 5000


class TestRoutingConstants:

    def test_core_constants(self):
        assert N_BUCKETS == 64
        assert DEFAULT_WINDOW_S == 5.0
        assert MEAN_DIMS["b_dur"] == "Flow Duration"
        assert MEAN_DIMS["b_iat"] == "Flow IAT Mean"


def _window(label, conf, trusted=None, **extra):
    """Build a window verdict; the arbiter mutates ``group['trusted']``."""
    group = {"key": "dst:10.0.0.5", "label": label, "conf": conf, "n_flows": 10}
    if trusted is not None:
        group["trusted"] = trusted
    group.update(extra)
    return {"label": label, "conf": conf, "group": group}


class TestRouteArbiterRoute:
    """Priority: trusted-mirror > gate-flag > per-flow."""

    def setup_method(self):
        # Explicit trusted set: these tests exercise override behaviour,
        # which the fail-closed default (empty) deliberately disables.
        self.arb = RouteArbiter(
            trusted={"SYN Flood", "ICMP Flood", "DNS Flood",
                     "OS Scan", "Ping Sweep", "Vulnerability Scan"})

    # L1: no window verdict
    def test_window_none_returns_per_flow(self):
        r = self.arb.route("SYN Flood", 0.93, None, gate_flagged=False)
        assert r["final_class"] == "SYN Flood"
        assert r["final_conf"] == 0.93
        assert r["final_source"] == "per_flow"
        assert r["group"] is None

    def test_benign_per_flow_no_gate(self):
        r = self.arb.route("Benign", 0.97, None, gate_flagged=False)
        assert r["final_class"] == "Benign"
        assert r["final_source"] == "per_flow"

    def test_attack_per_flow_no_window(self):
        r = self.arb.route("DNS Flood", 0.99, None, gate_flagged=False)
        assert r["final_class"] == "DNS Flood"
        assert r["final_source"] == "per_flow"

    def test_default_arbiter_trusts_no_class(self):
        """Fail-closed: RouteArbiter() with no explicit trusted set must
        never let a confident window verdict override the per-flow call."""
        win = _window("SYN Flood", 0.99)
        r = RouteArbiter().route("Benign", 0.98, win, gate_flagged=False)
        assert r["final_source"] == "per_flow"
        assert r["final_class"] == "Benign"
        assert r["group"]["trusted"] is False

    # L2: trusted mirror override
    def test_trusted_mirror_overrides_benign(self):
        win = _window("SYN Flood", 0.95)
        r = self.arb.route("Benign", 0.98, win, gate_flagged=False)
        assert r["final_class"] == "SYN Flood"
        assert r["final_conf"] == 0.95
        assert r["final_source"] == "mirror"
        assert r["group"] is win["group"]
        assert r["group"]["trusted"] is True

    def test_trusted_mirror_beats_gate(self):
        win = _window("OS Scan", 0.90)
        r = self.arb.route("Benign", 0.6, win, gate_flagged=True)
        assert r["final_source"] == "mirror"
        assert r["final_class"] == "OS Scan"

    # L2 gate boundaries (no override)
    def test_untrusted_confident_mirror_does_not_override(self):
        win = _window("Slowloris", 0.99)   # 0.99 >= 0.85 but not trusted
        r = self.arb.route("SYN Flood", 0.90, win, gate_flagged=False)
        assert r["final_source"] == "per_flow"
        assert r["final_class"] == "SYN Flood"
        assert r["group"]["trusted"] is False  # suggestion, dimmed on the card

    def test_benign_window_never_overrides(self):
        """A Benign window is never an alarm, even when confident."""
        win = _window("Benign", 0.99)
        r = self.arb.route("SYN Flood", 0.90, win, gate_flagged=False)
        assert r["final_source"] == "per_flow"
        assert r["final_class"] == "SYN Flood"
        assert r["group"]["trusted"] is False

    def test_trusted_but_below_threshold_does_not_override(self):
        win = _window("SYN Flood", 0.80)   # trusted, but 0.80 < 0.85
        r = self.arb.route("Benign", 0.98, win, gate_flagged=False)
        assert r["final_source"] == "per_flow"
        assert r["final_class"] == "Benign"
        assert r["group"]["trusted"] is False

    def test_trusted_exactly_at_threshold_overrides(self):
        win = _window("SYN Flood", 0.85)
        r = self.arb.route("Benign", 0.98, win, gate_flagged=False)
        assert r["final_source"] == "mirror"
        assert r["final_class"] == "SYN Flood"

    # L3: flood gate
    def test_gate_flagged_benign(self):
        r = self.arb.route("Benign", 0.40, None, gate_flagged=True)
        assert r["final_class"] == "Flood/Scan"
        assert r["final_conf"] == 0.90
        assert r["final_source"] == "gate"

    def test_gate_flagged_benign_keeps_higher_conf(self):
        """The 0.90 gate floor does not lower a higher per-flow confidence."""
        r = self.arb.route("Benign", 0.97, None, gate_flagged=True)
        assert r["final_class"] == "Flood/Scan"
        assert r["final_conf"] == 0.97
        assert r["final_source"] == "gate"

    def test_gate_flagged_lowercase_benign(self):
        r = self.arb.route("benign", 0.50, None, gate_flagged=True)
        assert r["final_class"] == "Flood/Scan"
        assert r["final_source"] == "gate"

    def test_gate_flagged_on_attack_does_not_override(self):
        """The gate is a Benign-only safety net; only L2 may override an attack."""
        r = self.arb.route("SYN Flood", 0.90, None, gate_flagged=True)
        assert r["final_class"] == "SYN Flood"
        assert r["final_source"] == "per_flow"

    def test_gate_not_flagged_benign_stays_benign(self):
        r = self.arb.route("Benign", 0.90, None, gate_flagged=False)
        assert r["final_class"] == "Benign"
        assert r["final_source"] == "per_flow"

    # mutation contract
    def test_group_trusted_mutated_on_override(self):
        """trusted=True marks the group card as a real alarm for the dashboard."""
        win = _window("ICMP Flood", 0.91)
        self.arb.route("Benign", 0.95, win, gate_flagged=False)
        assert win["group"]["trusted"] is True

    def test_group_trusted_mutated_false_on_no_override(self):
        """trusted=False renders a dim suggestion rather than a false alarm."""
        win = _window("Slowloris", 0.97)
        self.arb.route("SYN Flood", 0.88, win, gate_flagged=False)
        assert win["group"]["trusted"] is False

    def test_return_group_is_input_group(self):
        """The caller's group dict is returned so its trusted mutation is visible."""
        win = _window("SYN Flood", 0.95)
        r = self.arb.route("Benign", 0.9, win, gate_flagged=False)
        assert r["group"] is win["group"]
        assert self.arb.route("Benign", 0.9, None, False)["group"] is None

    # defensive inputs
    def test_none_pf_class_treated_as_empty(self):
        r = self.arb.route(None, 0.9, None, gate_flagged=False)
        assert r["final_source"] == "per_flow"

    def test_none_pf_conf_treated_as_zero(self):
        r = self.arb.route("SYN Flood", None, None, gate_flagged=False)
        assert r["final_conf"] == 0.0

    def test_final_conf_is_float(self):
        r = self.arb.route("Benign", 0.9, None, gate_flagged=False)
        assert isinstance(r["final_conf"], float)


def _fam_cfg(threshold=0.5, enabled=True, trusted=("Port Scan",)):
    return {
        "trusted_classes": list(trusted),
        "mirror_threshold": 0.85,
        "scan_family": {
            "enabled": enabled,
            "threshold": threshold,
            "classes": ["Port Scan", "OS Scan", "Vulnerability Scan",
                        "Ping Sweep", "Host Discovery"],
            "display_class": SCAN_DISPLAY_CLASS,
            "require_no_competing_call": True,
        },
    }


class TestScanFamilyFires:
    """Family verdicts are opt-in and guarded against renaming real sub-types."""

    def test_off_by_default(self):
        assert scan_family_fires("Benign", "Vulnerability Scan", 0.96, None) is False
        assert scan_family_fires("Benign", "Vulnerability Scan", 0.96, {}) is False
        assert scan_family_fires("Benign", "Vulnerability Scan", 0.96,
                                 {"scan_family": {"enabled": False}}) is False

    def test_untrusted_scan_above_bar_fires(self):
        cfg = _fam_cfg()
        assert scan_family_fires("Benign", "Vulnerability Scan", 0.96, cfg) is True
        assert scan_family_fires("Benign", "OS Scan", 0.51, cfg) is True

    def test_below_bar_does_not_fire(self):
        assert scan_family_fires("Benign", "OS Scan", 0.49, _fam_cfg()) is False

    def test_per_flow_scan_is_not_downgraded_to_family(self):
        """A per-flow scan already has a usable sub-type for counting."""
        cfg = _fam_cfg()
        for cls in ("Port Scan", "OS Scan", "Vulnerability Scan"):
            assert scan_family_fires(cls, "Port Scan", 0.96, cfg) is False

    def test_slowloris_false_alarm_is_excluded(self):
        """The class guard blocks scan-looking windows over Slowloris calls."""
        assert scan_family_fires("Slowloris", "Port Scan", 0.99, _fam_cfg()) is False
        assert scan_family_fires("DNS Flood", "Port Scan", 0.99, _fam_cfg()) is False

    def test_non_scan_window_unchanged(self):
        cfg = _fam_cfg()
        assert scan_family_fires("Benign", "SYN Flood", 0.99, cfg) is False
        assert scan_family_fires("Benign", "Benign", 0.99, cfg) is False
        assert scan_family_fires("Benign", None, 0.99, cfg) is False

    def test_already_trusted_subtype_is_not_renamed(self):
        """A trusted 0.96 window is already counted as Port Scan."""
        cfg = _fam_cfg(trusted=("Port Scan",))
        assert scan_family_fires("Benign", "Port Scan", 0.96, cfg) is False
        # Below the mirror trust bar the same class is eligible.
        assert scan_family_fires("Benign", "Port Scan", 0.60, cfg) is True

    def test_config_without_guard_allows_flood(self):
        """Only an explicit opt-out re-enables the unguarded rule."""
        cfg = _fam_cfg()
        cfg["scan_family"]["require_no_competing_call"] = False
        assert scan_family_fires("Slowloris", "OS Scan", 0.99, cfg) is True
