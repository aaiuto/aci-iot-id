"""Smoke/integration tests that avoid model weights, datasets, and external services."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rag_system"))

# Module-level imports for edge case tests
from model import SimpleNN  # noqa: E402
from data_prep.flood_gate import FloodGate, FloodGateConfig, _EndpointState  # noqa: E402
from rag_integration import clean_stix_text, norm_key  # noqa: E402


class TestProjectStructure:

    def test_core_modules_importable(self):
        sys.path.insert(0, str(ROOT))

        from model import SimpleNN, CSVDataset, _bucket_port, derive_src_port_range
        assert callable(SimpleNN)
        assert callable(CSVDataset)
        assert callable(_bucket_port)
        assert callable(derive_src_port_range)

        from eval_metrics import evaluate
        assert callable(evaluate)

        from kg.store import norm_key, resolve_class_key, _is_attack
        assert callable(norm_key)
        assert callable(resolve_class_key)
        assert callable(_is_attack)

        from data_prep.flood_gate import FloodGate, FloodGateConfig, _EndpointState
        assert callable(FloodGate)
        assert callable(FloodGateConfig)
        assert callable(_EndpointState)

        from data_prep.routing import RouteArbiter
        assert callable(RouteArbiter)

        from data_prep.windowing_expanded import DEFAULT_WINDOW_S, DEFAULT_N_BUCKETS
        assert DEFAULT_WINDOW_S == 5.0
        assert DEFAULT_N_BUCKETS == 64

        sys.path.insert(0, str(ROOT / "rag_system"))
        from rag_integration import clean_stix_text, norm_key, load_profiles
        assert callable(clean_stix_text)
        assert callable(norm_key)
        assert callable(load_profiles)


class TestStringFunctions:

    def test_clean_stix_text_preserves_important_info(self):
        text = "Vulnerability: CVE-2023-4567. Description: Buffer overflow in the TCP handler allows remote code execution. Severity: CRITICAL. (Citation: NVD-2023)."
        result = clean_stix_text(text)
        assert "Buffer overflow" in result
        assert "remote code execution" in result
        assert "Citation" not in result

    def test_norm_key_handles_unicode(self):
        result = norm_key("Hëllö Wörld")
        assert result == "hllwrld"

    def test_norm_key_handles_numbers(self):
        assert norm_key("CVE-2023-1234") == "cve20231234"


class TestFloodGateEdgeCases:

    def test_single_flow_no_trigger(self):
        gate = FloodGate(FloodGateConfig(min_flows=2))
        gate.update({
            "Src IP": "1.2.3.4", "Dst IP": "5.6.7.8",
            "Src Port": 1234, "Dst Port": 80,
            "Protocol": 6, "payload_len_mean": 100.0,
            "_ts": 100.0,
        }, flow_id=0)
        assert gate.flag_count() == 0

    def test_mixed_protocol_no_flood(self):
        gate = FloodGate(FloodGateConfig(
            min_flows=3,
            proto_uniformity=0.9,  # high threshold
        ))
        for i in range(10):
            gate.update({
                "Src IP": "1.2.3.4", "Dst IP": "5.6.7.8",
                "Src Port": 50000 + i, "Dst Port": 80,
                "Protocol": 6 if i % 2 == 0 else 17,  # mixed TCP/UDP
                "payload_len_mean": 100.0,
                "_ts": 100.0 + i,
            }, flow_id=i)
        assert gate.flag_count() == 0

    def test_prune_clears_all_old_flows(self):
        """Pruning with a far-future ``now`` clears all flows."""
        state = _EndpointState()
        for i in range(5):
            state.add(ts=100.0 + i, proto=6, plen=100, payload_hash=i)
        # Prune with a very small window
        state.prune(now=200.0, window_s=1.0)
        stats = state.stats()
        assert stats["count"] == 0


class TestSimpleNNEdgeCases:

    def test_single_class(self):
        model = SimpleNN(
            num_numeric_features=5,
            num_classes=1,
            vocab_sizes={},
            embedding_dims={},
        )
        x = torch.randn(3, 5)
        logits = model(x, {})
        assert logits.shape == (3, 1)

    def test_many_numeric_features(self):
        model = SimpleNN(
            num_numeric_features=100,
            num_classes=10,
            vocab_sizes={},
            embedding_dims={},
        )
        x = torch.randn(2, 100)
        logits = model(x, {})
        assert logits.shape == (2, 10)

    def test_many_categorical_columns(self):
        vocab = {f"Col{i}": 20 for i in range(10)}
        embed = {f"Col{i}": 5 for i in range(10)}
        model = SimpleNN(
            num_numeric_features=5,
            num_classes=3,
            vocab_sizes=vocab,
            embedding_dims=embed,
        )
        x = torch.randn(2, 5)
        idx = {f"Col{i}": torch.zeros(2, dtype=torch.long) for i in range(10)}
        logits = model(x, idx)
        assert logits.shape == (2, 3)
