"""Reversible flow storage: :Flow nodes vs (:Host)-[:FLOWS_TO]->(:Host) edges."""

import pytest

from kg import queries
from kg.engine import NodeSpec, RelSpec
from kg.flow_model import NODE, RELATIONSHIP, get_flow_model, get_write_models
from kg.store import (
    FLOW_NODE_SPECS,
    FLOW_NODE_SPECS_REL,
    FLOW_REL_SPECS,
    FLOW_REL_SPECS_REL,
    SESSION_NODE_SPECS,
    STEP_REL_SPEC,
    GraphIntegrator,
)


class FakeEngine:
    """Records writes without needing a graph backend."""

    def __init__(self):
        self.upserts = []
        self.links = []

    def upsert(self, spec, rows, batch=None):
        self.upserts.append((spec.label, list(rows)))
        return len(list(rows))

    def link(self, spec, src_keys, dst_keys, rel_props=None,
             src_pk=None, dst_pk=None, batch=None, merge_on=None):
        self.links.append({
            "type": spec.rel_type,
            "src": list(src_keys), "dst": list(dst_keys),
            "props": list(rel_props or [{} for _ in src_keys]),
            "src_pk": src_pk, "dst_pk": dst_pk, "merge_on": merge_on,
        })
        return len(src_keys)

    def run(self, query, params=None):
        return []


def _flow(src="10.0.0.7", dst="10.0.2.15", ts=100):
    return {
        "flow_id": f"{src}->{dst}:{ts}", "src_ip": src, "dst_ip": dst,
        "src_port": 12345, "dst_port": 22,
        "label": "Dictionary Attack", "confidence": 0.93,
        "predicted": "dictionaryattack", "class": "dictionaryattack",
        "ts": ts, "ts2": ts * 1_000_000,
    }


class TestReversibleSwitch:
    def test_flow_model_accepts_aliases_and_rejects_typos(self, monkeypatch):
        monkeypatch.delenv("KG_FLOW_MODEL", raising=False)
        assert get_flow_model() == RELATIONSHIP
        assert get_flow_model("legacy") == NODE
        assert get_flow_model("rel") == RELATIONSHIP
        with pytest.raises(ValueError):
            get_flow_model("table")

    def test_dual_write_is_the_reversible_default(self, monkeypatch):
        monkeypatch.setenv("KG_FLOW_DUAL_WRITE", "1")
        assert get_write_models(RELATIONSHIP) == (NODE, RELATIONSHIP)
        monkeypatch.setenv("KG_FLOW_DUAL_WRITE", "0")
        assert get_write_models(RELATIONSHIP) == (RELATIONSHIP,)
        assert get_write_models(NODE) == (NODE,)

    def test_query_bundle_tracks_selected_model(self):
        node = queries.flow_queries(NODE)
        rel = queries.flow_queries(RELATIONSHIP)
        assert "-[:PREDICTED_IN]->(c:AttackClass)" in node.ATTACK_TACTICS_IN_WINDOW
        assert "[f:FLOWS_TO]->(:Host)" in rel.ATTACK_TACTICS_IN_WINDOW
        assert "{name: f.class}" in rel.TOP_TARGETED_IN_WINDOW

    def test_kuzu_declares_flow_tables_without_rebuild(self, monkeypatch, tmp_path):
        pytest.importorskip("kuzu")
        from kg import store

        # An existing deployment opens its DB with KG_REBUILD=0. The new tables
        # must still appear so relationship-model writes do not fail at runtime.
        monkeypatch.setenv("KG_REBUILD", "0")
        engine = store._build_kuzu(str(tmp_path / "existing.kuzu"))
        try:
            rows = engine.run("MATCH ()-[r:FLOWS_TO]->() RETURN count(r) AS n")
            assert rows == [{"n": 0}]
        finally:
            engine.close()


class TestWriteModels:
    def test_relationship_model_writes_flow_edge_and_aggregate_edges(self):
        engine = FakeEngine()
        g = GraphIntegrator(engine, flow_model=RELATIONSHIP, dual_write=False)
        g.ingest_flows([_flow(ts=100), _flow(ts=101)])

        by_type = {link["type"]: link for link in engine.links}
        assert "Flow" not in {label for label, _ in engine.upserts}
        flow = by_type["FLOWS_TO"]
        assert flow["src"] == ["10.0.0.7", "10.0.0.7"]
        assert flow["dst"] == ["10.0.2.15", "10.0.2.15"]
        assert flow["props"][0]["class"] == "dictionaryattack"
        assert flow["src_pk"] == flow["dst_pk"] == "ip"

        for rel_type, host in (("USED_CLASS", "10.0.0.7"),
                               ("TARGETED_BY", "10.0.2.15")):
            edge = by_type[rel_type]
            assert edge["src"] == [host]
            assert edge["dst"] == ["dictionaryattack"]
            assert edge["props"] == [{"class": "dictionaryattack",
                                      "flows": 2, "last_ts": 101}]
            assert edge["merge_on"] == ("class",)
        assert "PREDICTED_IN" not in by_type

    def test_dual_write_keeps_legacy_nodes(self):
        engine = FakeEngine()
        g = GraphIntegrator(engine, flow_model=RELATIONSHIP, dual_write=True)
        g.ingest_flows([_flow()])

        labels = {label for label, _ in engine.upserts}
        types = {link["type"] for link in engine.links}
        assert "Flow" in labels
        assert {"FROM", "TO", "PREDICTED_IN"} <= types
        assert {"FLOWS_TO", "USED_CLASS", "TARGETED_BY"} <= types


class TestKuzuEndToEnd:
    """Both models coexist and return the same reports from one rebuilt DB."""

    @pytest.fixture
    def engine(self, tmp_path):
        pytest.importorskip("kuzu")

        from kg.kuzu_engine import KuzuEngine

        e = KuzuEngine(str(tmp_path / "kg.kuzu"))
        try:
            e.declare(
                [NodeSpec("AttackClass", (("name", "STRING"), ("label", "STRING"))),
                 NodeSpec("Technique", (("name", "STRING"),)),
                 NodeSpec("Tactic", (("name", "STRING"),))],
                [RelSpec("INSTANCE_OF", "AttackClass", "Technique"),
                 RelSpec("USES", "Technique", "Tactic")],
            )
            e.declare(FLOW_NODE_SPECS, FLOW_REL_SPECS)
            e.declare(FLOW_NODE_SPECS_REL, FLOW_REL_SPECS_REL)
            e.declare(SESSION_NODE_SPECS, [STEP_REL_SPEC])
            e.upsert(NodeSpec("AttackClass", (("name", "STRING"), ("label", "STRING"))),
                     [{"name": "dictionaryattack", "label": "Dictionary Attack"}])
            e.upsert(NodeSpec("Technique", (("name", "STRING"),)),
                     [{"name": "Valid Accounts"}])
            e.upsert(NodeSpec("Tactic", (("name", "STRING"),)), [{"name": "impact"}])
            e.link(RelSpec("INSTANCE_OF", "AttackClass", "Technique"),
                   ["dictionaryattack"], ["Valid Accounts"],
                   src_pk="name", dst_pk="name")
            e.link(RelSpec("USES", "Technique", "Tactic"),
                   ["Valid Accounts"], ["impact"],
                   src_pk="name", dst_pk="name")
            yield e
        finally:
            e.close()

    def test_both_models_ingest_and_report(self, engine):
        g = GraphIntegrator(engine, flow_model=RELATIONSHIP, dual_write=True)
        g.ingest_flows([_flow(ts=100), _flow(ts=101)])

        def count_rel(rel_type):
            return engine.run(
                f"MATCH ()-[r:{rel_type}]->() RETURN count(r) AS n")[0]["n"]

        assert count_rel("FLOWS_TO") == 2
        assert count_rel("FROM") == 2
        assert count_rel("PREDICTED_IN") == 2
        agg = engine.run("MATCH ()-[r:USED_CLASS]->() "
                         "RETURN r.class AS class, r.flows AS flows, "
                         "r.last_ts AS last_ts")
        assert agg == [{"class": "dictionaryattack", "flows": 2, "last_ts": 101}]

        expected_tactic = {"tactic": "impact", "hosts": 1, "flows": 2}
        for model in (RELATIONSHIP, NODE):
            report = GraphIntegrator(engine, flow_model=model,
                                     dual_write=False).tactic_report(
                                         since_ts=0, attack_only=True)
            assert report == [expected_tactic], model
            targeted = GraphIntegrator(engine, flow_model=model,
                                       dual_write=False).targeted_report(
                                           since_ts=0, limit=5)
            assert targeted == [{"host": "10.0.2.15",
                                 "subnet": "10.0.2.0/24",
                                 "flows": 2}], model

    def test_repeated_ingest_updates_aggregate_instead_of_duplicating(self, engine):
        g = GraphIntegrator(engine, flow_model=RELATIONSHIP, dual_write=False)
        g.ingest_flows([_flow(ts=100)])
        g.ingest_flows([_flow(ts=200)])

        rows = engine.run("MATCH ()-[r:TARGETED_BY]->() "
                          "RETURN r.class AS class, r.flows AS flows, "
                          "r.last_ts AS last_ts")
        assert rows == [{"class": "dictionaryattack", "flows": 2,
                         "last_ts": 200}]

    def test_clear_removes_both_models(self, engine):
        g = GraphIntegrator(engine, flow_model=RELATIONSHIP, dual_write=True)
        g.ingest_flows([_flow()])
        g.clear_flow_artifacts()

        assert engine.run("MATCH ()-[r:FLOWS_TO]->() RETURN count(r) AS n")[0]["n"] == 0
        assert engine.run("MATCH (n:Flow) RETURN count(n) AS n")[0]["n"] == 0
        assert engine.run("MATCH (n:AttackClass) RETURN count(n) AS n")[0]["n"] == 1
