"""Guard against parallel, property-less ATT&CK edges in the KG.

STIX chunks and class profiles can carry several records with the same name but
different STIX ids. Nodes are keyed by name, so every layer must collapse those
records to a single (src, dst) edge; otherwise USES/INSTANCE_OF/MITIGATES pile up
indistinguishable duplicates and multiply the paths in generated browser Cypher.
Property-bearing edges (FLOWS_TO, STEP) must keep CREATE: distinct rows are real.
"""

import pytest

from kg import builder
from kg.builder import Build, populate
from kg.engine import NodeSpec, RelSpec
from kg.kuzu_engine import KuzuEngine
from kg.neo4j_engine import Neo4jEngine


class _CaptureEngine:
    def __init__(self):
        self.links = []

    def upsert(self, spec, rows, batch=None):
        return len(list(rows))

    def link(self, spec, src_keys, dst_keys, rel_props=None,
             src_pk=None, dst_pk=None, batch=None, merge_on=None):
        self.links.append({
            "type": spec.rel_type,
            "src": list(src_keys), "dst": list(dst_keys),
        })
        return len(src_keys)

    def run(self, query, params=None):
        return []


def _links_of(engine, rel_type):
    return [link for link in engine.links if link["type"] == rel_type]


@pytest.fixture
def duplicated_build(monkeypatch):
    """Reproduce exactly the live pattern: 3 STIX ids, 2 verified ids, one name."""
    monkeypatch.setattr(builder, "_stix_repo_tactics",
                        lambda: {"Network Service Scanning": ["discovery"]})
    stix = [
        {"name": "Network Service Scanning", "id": f"attack-pattern--{i}",
         "description": "scan"}
        for i in range(3)
    ]
    mit = [
        {"name": "Filter Network Traffic", "mitigates": [
            {"name": "Network Service Scanning"}]}
        for _ in range(2)
    ]
    profiles = {"classes": {
        "portscan": {
            "labels": ["Port Scan"],
            "verified": [
                {"name": "Network Service Scanning", "id": "attack-pattern--0"},
                {"name": "Network Service Scanning", "id": "attack-pattern--1"},
            ],
        },
    }}
    return Build(stix=stix, mit=mit, nvd=[], profiles=profiles)


class TestBuilderPairDedup:
    def test_source_records_carry_duplicate_pairs(self, duplicated_build):
        # The build itself still has them; dedup happens at the write boundary.
        assert len(duplicated_build.uses) == 3
        assert len(duplicated_build.instance_of) == 2
        assert len(duplicated_build.mitigates) == 2

    def test_populate_writes_one_edge_per_pair(self, duplicated_build):
        engine = _CaptureEngine()
        populate(engine, duplicated_build)
        for rel_type, src, dst in (
            ("USES", "Network Service Scanning", "discovery"),
            ("INSTANCE_OF", "portscan", "Network Service Scanning"),
            ("MITIGATES", "Filter Network Traffic", "Network Service Scanning"),
        ):
            links = _links_of(engine, rel_type)
            assert len(links) == 1, rel_type
            assert links[0]["src"] == [src], rel_type
            assert links[0]["dst"] == [dst], rel_type


class _QueryCapture:
    def __init__(self):
        self.queries = []
        self._batch = 500

    def _run_batched(self, query, rows):
        self.queries.append(query)


class TestNeo4jWriteExpression:
    def test_property_less_rels_merge_on_endpoints(self):
        engine = _QueryCapture()
        Neo4jEngine.link(
            engine, RelSpec("USES", "Technique", "Tactic"),
            ["Network Service Scanning"], ["discovery"], src_pk="name", dst_pk="name")
        assert "MERGE (a)-[:USES]->(b)" in engine.queries[0]
        assert "CREATE (a)-[:USES]" not in engine.queries[0]

    def test_property_bearing_rels_still_create_each_row(self):
        engine = _QueryCapture()
        spec = RelSpec("FLOWS_TO", "Host", "Host", (("flow_id", "STRING"),))
        Neo4jEngine.link(engine, spec, ["a"], ["b"],
                         rel_props=[{"flow_id": "1"}], src_pk="ip", dst_pk="ip")
        assert "CREATE (a)-[:FLOWS_TO" in engine.queries[0]

    def test_merge_on_aggregate_path_is_unchanged(self):
        engine = _QueryCapture()
        spec = RelSpec("USED_CLASS", "Host", "AttackClass",
                       (("class", "STRING"), ("flows", "INT64")))
        Neo4jEngine.link(engine, spec, ["a"], ["portscan"],
                         rel_props=[{"class": "portscan", "flows": 1}],
                         src_pk="ip", dst_pk="name", merge_on=("class",))
        assert "MERGE (a)-[rel:USED_CLASS" in engine.queries[0]
        assert "SET " in engine.queries[0]


@pytest.fixture
def kuzu_engine(tmp_path):
    engine = KuzuEngine(str(tmp_path / "dedup.kuzu"))
    try:
        engine.declare(
            [NodeSpec("Host", (("ip", "STRING"),)),
             NodeSpec("AttackClass", (("name", "STRING"),)),
             NodeSpec("Technique", (("name", "STRING"),)),
             NodeSpec("Tactic", (("name", "STRING"),))],
            [RelSpec("INSTANCE_OF", "AttackClass", "Technique"),
             RelSpec("USES", "Technique", "Tactic"),
             RelSpec("FLOWS_TO", "Host", "Host", (("flow_id", "STRING"),))],
        )
        engine.upsert(NodeSpec("AttackClass", (("name", "STRING"),)),
                      [{"name": "portscan"}])
        engine.upsert(NodeSpec("Technique", (("name", "STRING"),)),
                      [{"name": "Network Service Scanning"}])
        engine.upsert(NodeSpec("Tactic", (("name", "STRING"),)),
                      [{"name": "discovery"}])
        engine.upsert(NodeSpec("Host", (("ip", "STRING"),)),
                      [{"ip": "10.0.0.1"}, {"ip": "10.0.0.2"}])
        yield engine
    finally:
        engine.close()


def _count(engine, rel_type):
    return engine.run(f"MATCH ()-[r:{rel_type}]->() RETURN count(r) AS n")[0]["n"]


class TestKuzuIdempotency:
    def test_repeated_property_less_links_stay_one_edge(self, kuzu_engine):
        inst = RelSpec("INSTANCE_OF", "AttackClass", "Technique")
        uses = RelSpec("USES", "Technique", "Tactic")
        for _ in range(3):
            kuzu_engine.link(inst, ["portscan"], ["Network Service Scanning"],
                             src_pk="name", dst_pk="name")
            kuzu_engine.link(uses, ["Network Service Scanning"], ["discovery"],
                             src_pk="name", dst_pk="name")
        assert _count(kuzu_engine, "INSTANCE_OF") == 1
        assert _count(kuzu_engine, "USES") == 1

    def test_distinct_property_bearing_edges_survive(self, kuzu_engine):
        spec = RelSpec("FLOWS_TO", "Host", "Host", (("flow_id", "STRING"),))
        kuzu_engine.link(spec, ["10.0.0.1", "10.0.0.1"], ["10.0.0.2", "10.0.0.2"],
                         rel_props=[{"flow_id": "1"}, {"flow_id": "2"}],
                         src_pk="ip", dst_pk="ip")
        assert _count(kuzu_engine, "FLOWS_TO") == 2


if __name__ == "__main__":
    pytest.main([__file__])
