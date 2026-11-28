"""Unit tests for the pcap-flow evaluation harness (holdout + sampling)."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import eval_pcap_flows as E  # noqa: E402


def _write_source_manifest(tmp_path, monkeypatch):
    frag_root = tmp_path / "frags"
    monkeypatch.setattr(E, "FRAGMENT_ROOT", frag_root)
    files = {}
    for label, family, n in [
        ("Benign", "Benign", 10),
        ("Host Discovery", "Recon", 3),
        ("UDP Flood", "DoS", 4),
    ]:
        for i in range(n):
            rel = f"{family}_Pcaps/capture_{label.replace(' ', '_')}_{i}.pcap"
            frag = frag_root / family / f"{Path(rel).stem}.parquet"
            frag.parent.mkdir(parents=True, exist_ok=True)
            frag.write_bytes(b"")
            files[rel] = {
                "status": "done",
                "family": family,
                "label": label,
                "flows": 100 + i,
                "size": 1000,
                "split": "train",
            }
    src = tmp_path / "source_manifest.json"
    src.write_text(json.dumps({"files": files}))
    return src


def test_hash_unit_is_deterministic():
    """The seeded holdout hash must not drift across runs or platforms."""
    assert E.hash_unit("eval-v1|a.pcap") == pytest.approx(0.9975938508939795)
    assert 0.0 <= E.hash_unit("eval-v1|a.pcap") < 1.0


def test_build_holdout_is_deterministic_and_respects_min_per_class(tmp_path, monkeypatch):
    src = _write_source_manifest(tmp_path, monkeypatch)
    out1 = tmp_path / "holdout1.json"
    out2 = tmp_path / "holdout2.json"
    args = argparse.Namespace(
        source_manifest=str(src),
        out=str(out1),
        seed_label="test-v1",
        fraction=10.0,
        min_per_class=2,
    )
    E.build_holdout(args)
    args.out = str(out2)
    E.build_holdout(args)

    d1, d2 = json.loads(out1.read_text()), json.loads(out2.read_text())
    assert {k: v["split"] for k, v in d1["files"].items()} == \
           {k: v["split"] for k, v in d2["files"].items()}
    for label in ("Benign", "Host Discovery", "UDP Flood"):
        counts = d1["counts"]["by_label"][label]
        assert counts["holdout_pcaps"] >= 2
        assert counts["holdout_pcaps"] + counts["train_pcaps"] == counts["pcaps"]


def test_holdout_entries_excludes_training_pcaps():
    holdout = {
        "files": {
            "a.pcap": {"pcap": "a.pcap", "split": "holdout", "label": "Benign"},
            "b.pcap": {"pcap": "b.pcap", "split": "train", "label": "Benign"},
        }
    }
    assert [e["pcap"] for e in E.holdout_entries(holdout)] == ["a.pcap"]


def test_select_pcaps_for_class_is_ordered_and_bounded():
    entries = [
        {"pcap": f"Recon_Pcaps/f{i}.pcap", "label": "Port Scan", "flows": 100}
        for i in range(20)
    ]
    a = E.select_pcaps_for_class(entries, "Port Scan", cap=150, seed=7)
    b = E.select_pcaps_for_class(entries, "Port Scan", cap=150, seed=7)
    assert a == b
    assert len(a) >= 2
    assert sum(e["flows"] for e in a) >= 300
    assert sum(e["flows"] for e in a) < 700


def test_window_candidates_respect_cap_and_time_order(tmp_path):
    df = pd.DataFrame({
        "_t0": [0.0, 1.0, 4.9, 5.0, 12.0, 12.5],
        "Label": ["Benign"] * 6,
    })
    path = tmp_path / "fragment.parquet"
    df.to_parquet(path, index=False)
    entry = {"pcap": "Benign_Pcaps/f.pcap", "fragment": str(path)}
    cands = E.window_candidates(entry, window_s=5.0, max_flows=2, seed=1)
    by_id = {c["window_id"]: c for c in cands}
    assert sorted(by_id) == [0, 1, 2]
    assert by_id[0]["indices"].tolist() == [0, 1]
    assert by_id[1]["indices"].tolist() == [3]
    assert by_id[2]["indices"].tolist() == [4, 5]
