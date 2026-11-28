"""Guard the KG context that uses Mitigation, CVE, CWE and Subnet nodes."""

import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from kg import queries
from kg.builder import apply_schema
from kg.engine import NodeSpec, RelSpec
from kg.kuzu_engine import KuzuEngine
from kg.store import GraphIntegrator
import gui.server as GUI
from rag_system.rag_integration import RAGIntegrator


class CaptureEngine:
    def __init__(self, rows=None):
        self.queries = []
        self.rows = rows or {}

    def run(self, query, params=None):
        self.queries.append((query, dict(params or {})))
        key = next((k for k in self.rows
                    if k in query.upper().replace("\n", " ")), None)
        return self.rows.get(key, [])


class TestQuerySurface:
    def test_new_queries_reference_the_unused_nodes(self):
        assert "(m:Mitigation)" in queries.CLASS_MITIGATIONS
        assert "<-[:MITIGATES]-" in queries.CLASS_MITIGATIONS
        assert "(cwe:CWE)" in queries.CLASS_WEAKNESSES
        assert "(sn:Subnet)" in queries.TOP_SUBNETS_IN_WINDOW
        assert "(sn:Subnet)" in queries.TOP_SUBNETS_IN_WINDOW_REL

    @pytest.mark.parametrize("model", ["node", "relationship"])
    def test_window_filters_precede_optional_subnet_match(self, model):
        q = queries.flow_queries(model).TOP_TARGETED_IN_WINDOW
        assert q.index("WHERE f.ts") < q.index("OPTIONAL MATCH")


@pytest.fixture
def kuzu_graph(tmp_path):
    engine = KuzuEngine(str(tmp_path / "rich.kuzu"))
    try:
        apply_schema(engine)
        engine.upsert(NodeSpec("AttackClass", (("name", "STRING"),)), [{"name": "portscan"}])
        engine.upsert(NodeSpec("Technique", (
            ("name", "STRING"), ("code", "STRING"),
            ("summary", "STRING"), ("collection", "STRING"))), [
            {"name": "Network Service Scanning", "code": "T1595",
             "summary": "scan services", "collection": "enterprise-attack"}])
        engine.upsert(NodeSpec("Tactic", (("name", "STRING"),)), [{"name": "discovery"}])
        engine.upsert(NodeSpec("Mitigation", (
            ("name", "STRING"), ("summary", "STRING"), ("collection", "STRING"))), [
            {"name": "Filter Network Traffic", "summary": "limit exposed ports",
             "collection": "enterprise-attack"}])
        engine.upsert(NodeSpec("CWE", (("name", "STRING"), ("title", "STRING"))), [
            {"name": "CWE-200", "title": "Information Exposure"}])
        engine.upsert(NodeSpec("CVE", (
            ("id", "STRING"), ("name", "STRING"), ("summary", "STRING"),
            ("severity", "STRING"), ("kev", "BOOL"), ("kev_name", "STRING"))), [
            {"id": "CVE-2024-0001", "name": "scan bug", "summary": "s",
             "severity": "9.8 CRITICAL", "kev": True, "kev_name": "known"}])
        engine.link(RelSpec("INSTANCE_OF", "AttackClass", "Technique"),
                    ["portscan"], ["Network Service Scanning"], src_pk="name", dst_pk="name")
        engine.link(RelSpec("USES", "Technique", "Tactic"),
                    ["Network Service Scanning"], ["discovery"], src_pk="name", dst_pk="name")
        engine.link(RelSpec("MITIGATES", "Mitigation", "Technique"),
                    ["Filter Network Traffic"], ["Network Service Scanning"],
                    src_pk="name", dst_pk="name")
        engine.link(RelSpec("HAS_COMPONENT", "CVE", "Technique"),
                    ["CVE-2024-0001"], ["Network Service Scanning"], src_pk="id", dst_pk="name")
        engine.link(RelSpec("EXPLOITS", "CVE", "CWE"),
                    ["CVE-2024-0001"], ["CWE-200"], src_pk="id", dst_pk="name")

        gi = GraphIntegrator(engine, flow_model="relationship", dual_write=True)
        gi.ingest_flows([{
            "flow_id": "f1", "src_ip": "10.0.0.1", "dst_ip": "10.0.0.2",
            "src_port": 1234, "dst_port": 80, "label": "Port Scan",
            "confidence": 0.9, "ts": 100,
        }])
        yield gi
    finally:
        engine.close()


class TestKuzuNewQueries:
    def test_class_context_queries_run_on_kuzu(self, kuzu_graph):
        eng = kuzu_graph.engine
        assert eng.run(queries.CLASS_MITIGATIONS, {"cls": "portscan"})[0]["mitigation"] == \
            "Filter Network Traffic"
        cve = eng.run(queries.CLASS_CVES, {"cls": "portscan"})[0]
        assert cve["cve"] == "CVE-2024-0001" and cve["cwes"] == ["CWE-200"]
        weak = eng.run(queries.CLASS_WEAKNESSES, {"cls": "portscan"})[0]
        assert weak["cwe"] == "CWE-200" and weak["cves"] == 1
        kev = eng.run(queries.KEV_RELATED, {"cls": "portscan"})[0]
        assert kev["cwes"] == ["CWE-200"]

    @pytest.mark.parametrize("model", ["node", "relationship"])
    def test_subnet_rollup_runs_in_both_flow_models(self, kuzu_graph, model):
        kuzu_graph.flow_model = model
        rows = kuzu_graph.subnet_report(since_ts=0, min_conf=0.5)
        assert rows and rows[0]["subnet"] == "10.0.0.0/24"
        assert rows[0]["hosts"] == 1 and rows[0]["flows"] == 1
        assert "portscan" in rows[0]["classes"]


class TestBriefPropagation:
    def test_class_brief_includes_new_sections(self):
        rows = {
            "MITIGATES": [{"mitigation": "Filter Network Traffic", "collection": "enterprise-attack"}],
            "HAS_COMPONENT": [{"cve": "CVE-2024-0001", "cwes": ["CWE-200"]}],
        }
        eng = CaptureEngine(rows)
        gi = GraphIntegrator.__new__(GraphIntegrator)
        gi.engine = eng
        gi.flow_model = "node"
        brief = gi.class_brief("portscan")
        assert "attack_mitigations" in brief and brief["attack_mitigations"]
        assert "cves" in brief and brief["cves"]
        assert "weaknesses" in brief
        assert brief["has_value"] is True
        assert all(p["cls"] == "portscan" for _, p in eng.queries)

    def test_gui_enrichment_exposes_new_fields(self):
        rec = {"class": "portscan"}
        state = SimpleNamespace(
            kg_graph=SimpleNamespace(class_brief=lambda c: {
                "found": True, "has_value": True, "label": "Port Scan",
                "tactics": [], "techniques": [], "mitigations": [],
                "attack_mitigations": [{"mitigation": "Filter Network Traffic"}],
                "cves": [{"cve": "CVE-2024-0001"}],
                "weaknesses": [{"cwe": "CWE-200", "cves": 3}],
                "shared_classes": [], "kev": [],
            }),
        )
        out = GUI.App._enrich_kg(state, rec)
        assert out["attack_mitigations"] == ["Filter Network Traffic"]
        assert out["cves"] == ["CVE-2024-0001"]
        assert out["weaknesses"] == ["CWE-200 ×3"]

    def test_situation_route_exposes_subnet_rollup(self):
        kg = SimpleNamespace(
            tactic_report=lambda *a, **k: [{"tactic": "discovery", "flows": 2}],
            targeted_report=lambda *a, **k: [{"host": "10.0.0.2", "flows": 2}],
            subnet_report=lambda *a, **k: [{
                "subnet": "10.0.0.0/24", "hosts": 1, "flows": 2,
                "classes": ["portscan"],
            }],
        )
        with TestClient(GUI.build_app(SimpleNamespace(kg_graph=kg))) as client:
            data = client.get("/api/situation?window=60&min_conf=0.5").json()
        assert data["enabled"] is True
        assert data["subnets"][0]["subnet"] == "10.0.0.0/24"
        assert data["subnets"][0]["hosts"] == 1

    def test_rag_brief_adds_mitigation_and_cwe_sections(self):
        rag = RAGIntegrator.__new__(RAGIntegrator)
        rag.blacklist_classes = set()
        graph = SimpleNamespace(class_brief=lambda c: {
            "found": True, "dataset": "aci-iot", "label": "Port Scan",
            "tactics": [], "shared_classes": [], "kev": [
                {"cve": "CVE-2024-0001", "kev_name": "known", "cwes": ["CWE-200"]}],
            "cves": [{"cve": "CVE-2024-0001", "severity": "9.8 CRITICAL",
                      "kev": True, "cwes": ["CWE-200"]}],
            "weaknesses": [{"cwe": "CWE-200", "title": "Information Exposure", "cves": 3}],
            "attack_mitigations": [{"mitigation": "Filter Network Traffic",
                                    "collection": "enterprise-attack"}],
            "mitigations": [{"mitigation": "Segment the network"}],
            "techniques": [],
        })
        out = rag.enrich_with_graph("portscan", graph)
        text = out["enriched_context"]
        assert "Weakness hotspots" in text and "CWE-200" in text
        assert "ATT&CK mitigations" in text and "Filter Network Traffic" in text
        assert "Profile mitigations" in text and "Segment the network" in text
