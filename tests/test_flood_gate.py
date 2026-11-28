"""Unit tests for rule-based flood/scan detection without live traffic."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_prep.flood_gate import FloodGate, FloodGateConfig, _EndpointState  # noqa: E402


class TestFloodGateConfig:

    def test_default_values(self):
        config = FloodGateConfig()
        assert config.window_s == 10.0
        assert config.min_flows == 50
        assert config.proto_uniformity == 0.85
        assert config.payload_uniformity == 0.90
        assert config.min_distinct_dst == 20
        assert config.min_distinct_port == 20
        assert config.enabled is True

    def test_custom_values(self):
        config = FloodGateConfig(
            window_s=5.0,
            min_flows=20,
            proto_uniformity=0.9,
            enabled=False,
        )
        assert config.window_s == 5.0
        assert config.min_flows == 20
        assert config.proto_uniformity == 0.9
        assert config.enabled is False


class TestEndpointState:

    def test_empty_state(self):
        state = _EndpointState()
        stats = state.stats()
        assert stats["count"] == 0

    def test_add_flow(self):
        state = _EndpointState()
        state.add(ts=100.0, proto=6, plen=100, payload_hash=42)
        stats = state.stats()
        assert stats["count"] == 1

    def test_prune_removes_old_flows(self):
        state = _EndpointState()
        state.add(ts=100.0, proto=6, plen=100, payload_hash=42)
        state.add(ts=105.0, proto=6, plen=200, payload_hash=43)
        state.add(ts=110.0, proto=6, plen=300, payload_hash=44)

        # Prune with window=5s at t=112: flows at 100 and 105 are outside
        state.prune(now=112.0, window_s=5.0)
        stats = state.stats()
        assert stats["count"] == 1

    def test_protocol_uniformity(self):
        state = _EndpointState()
        for i in range(10):
            state.add(ts=100.0 + i, proto=6, plen=100, payload_hash=i)
        stats = state.stats()
        assert stats["proto_uniform"] == 1.0  # proto 6 = TCP

    def test_mixed_protocol_uniformity(self):
        state = _EndpointState()
        for i in range(10):
            proto = 6 if i < 7 else 17  # 7 TCP, 3 UDP
            state.add(ts=100.0 + i, proto=proto, plen=100, payload_hash=i)
        stats = state.stats()
        assert 0.0 < stats["proto_uniform"] < 1.0
        assert stats["proto_uniform"] == 0.7


class TestFloodGate:

    def test_no_trigger_on_few_flows(self):
        gate = FloodGate(FloodGateConfig(
            window_s=10.0,
            min_flows=50,
            proto_uniformity=0.85,
            payload_uniformity=0.90,
            min_distinct_dst=20,
            min_distinct_port=20,
        ))
        # Add 10 flows — below min_flows=50
        for i in range(10):
            gate.update({
                "Src IP": "10.0.0.1",
                "Dst IP": "10.0.0.2",
                "Src Port": 12345 + i,
                "Dst Port": 80,
                "Protocol": 6,
                "payload_len_mean": 100.0,
                "_ts": 100.0 + i,
            }, flow_id=i)
        assert gate.flag_count() == 0

    def test_flood_trigger(self):
        gate = FloodGate(FloodGateConfig(
            window_s=10.0,
            min_flows=5,  # lowered for testing
            proto_uniformity=0.85,
            payload_uniformity=0.90,
            min_distinct_dst=2,
            min_distinct_port=2,
        ))
        for i in range(10):
            gate.update({
                "Src IP": "10.0.0.1",
                "Dst IP": "10.0.0.2",
                "Src Port": 50000 + i,
                "Dst Port": 80,
                "Protocol": 6,
                "payload_len_mean": 100.0,  # uniform payload
                "_ts": 100.0 + i * 0.5,
            }, flow_id=i)
        assert gate.flag_count() > 0

    def test_scan_trigger(self):
        gate = FloodGate(FloodGateConfig(
            window_s=10.0,
            min_flows=5,
            proto_uniformity=0.5,  # lowered
            payload_uniformity=0.5,  # lowered
            min_distinct_dst=3,  # lowered for testing
            min_distinct_port=3,
        ))
        for i in range(10):
            gate.update({
                "Src IP": "10.0.0.1",
                "Dst IP": f"10.0.0.{i + 10}",  # many distinct destinations
                "Src Port": 50000 + i,
                "Dst Port": 80,
                "Protocol": 6,
                "payload_len_mean": 100.0,
                "_ts": 100.0 + i * 0.5,
            }, flow_id=i)
        assert gate.flag_count() > 0

    def test_disabled_gate_does_nothing(self):
        gate = FloodGate(FloodGateConfig(enabled=False))
        for i in range(5):
            gate.update({
                "Src IP": "1.2.3.4",
                "Dst IP": "5.6.7.8",
                "Src Port": 1234,
                "Dst Port": 80,
                "Protocol": 6,
                "payload_len_mean": 100.0,
                "_ts": 100.0 + i,
            }, flow_id=i)
        assert gate.flag_count() == 0

    def test_empty_input(self):
        gate = FloodGate(FloodGateConfig())
        assert gate.flag_count() == 0

    def test_reset_clears_state(self):
        gate = FloodGate(FloodGateConfig(
            min_flows=2,
            proto_uniformity=0.5,
            payload_uniformity=0.5,
        ))
        for i in range(5):
            gate.update({
                "Src IP": "10.0.0.1",
                "Dst IP": "10.0.0.2",
                "Src Port": 50000 + i,
                "Dst Port": 80,
                "Protocol": 6,
                "payload_len_mean": 100.0,
                "_ts": 100.0 + i,
            }, flow_id=i)
        assert gate.flag_count() > 0
        gate.reset()
        assert gate.flag_count() == 0
