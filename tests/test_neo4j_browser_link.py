"""Neo4j Browser deep links use /browser?cmd=edit&arg=<query>&db=<db> in the console."""

from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parent.parent
CORE_JS = ROOT / "gui/static/js/core.js"
DASH_JS = ROOT / "gui/static-htmx/js/dashboard.js"
# The vanilla frontend was retired. The single-entry parametrization keeps the
# fixture/test bodies intact while exercising the sole shipped console.
FRONTENDS = {
    "htmx": (ROOT / "gui/static-htmx/index.html", True),
}

CYPHER = "MATCH (s:Session)-[st:STEP]->(c:AttackClass) RETURN s, st, c LIMIT 10"
DB = "aci-iot-kg"
# `db=` pre-populates the Browser connection frame; USE selects the database.
# Backticks quote the hyphenated name.
SCOPED = f"USE `{DB}`\n{CYPHER}"

WS_SHIM = """
class FakeWS {
  constructor(){ this.readyState = 1; }
  send(){} close(){ this.readyState = 3; }
  addEventListener(){} removeEventListener(){}
}
window.WebSocket = FakeWS;
"""


@pytest.fixture(scope="module")
def browser():
    sync_api = pytest.importorskip("playwright.sync_api")
    playwright = sync_api.sync_playwright().start()
    try:
        chromium = playwright.chromium.launch(headless=True)
    except Exception as exc:  # pragma: no cover - environment-dependent
        playwright.stop()
        pytest.skip(f"headless Chromium unavailable: {exc}")
    try:
        yield chromium
    finally:
        chromium.close()
        playwright.stop()


@pytest.fixture(params=sorted(FRONTENDS))
def dash(request, browser):
    html_path, is_htmx = FRONTENDS[request.param]
    page = browser.new_page()

    def handler(route):
        url = route.request.url
        if "/api/health" in url:
            route.fulfill(json={
                "ok": True, "source": "csv", "num_flows": 20,
                "model": "tshark: 10 classes, 0 vocab entries",
                "model_set": "tshark", "calibration": None,
                "playback_speed": None, "rag": False, "kg": True,
                "neo4j_browser": "http://127.0.0.1:7474",
                "neo4j_database": DB,
                "flow_model": "relationship",
            })
        elif "/api/state" in url:
            route.fulfill(json={"running": False, "error": None})
        elif "/static-core/core.js" in url:
            route.fulfill(body=CORE_JS.read_text(),
                          content_type="application/javascript")
        elif "/static/js/dashboard.js" in url:
            route.fulfill(body=DASH_JS.read_text(),
                          content_type="application/javascript")
        elif "/static/vendor/alpine.min.js" in url and is_htmx:
            route.fulfill(body=(
                "window.Alpine={data:(n,f)=>f(),start:()=>{"
                "const r=document.querySelector('[x-data]');"
                "if(r){window._dash=socDashboard();window._dash.init();}}};"
                "document.addEventListener('DOMContentLoaded',()=>window.Alpine.start());"
            ), content_type="application/javascript")
        elif url.rstrip("/").endswith("aci.test") or url.endswith("/index.html"):
            route.fulfill(body=html_path.read_text(), content_type="text/html")
        else:
            route.abort()

    page.route("**/*", handler)
    page.add_init_script(WS_SHIM)
    page.goto("http://aci.test/")
    page.wait_for_timeout(100)
    yield page, is_htmx
    page.close()


def opened_url(page, is_htmx):
    page.evaluate("""() => {
        window.__opened = [];
        window.open = url => window.__opened.push(url);
    }""")
    if is_htmx:
        page.evaluate("q => window._dash.openNeo4jBrowser(q)", CYPHER)
    else:
        page.evaluate("q => openNeo4jBrowser(q)", CYPHER)
    return page.evaluate("window.__opened[0]")


class TestNeo4jBrowserDeepLink:
    def test_health_selects_the_generated_query_model(self, dash):
        page, is_htmx = dash
        assert page.evaluate("() => window._dash._flowModel") == "relationship"

    def test_url_uses_current_browser_params(self, dash):
        page, is_htmx = dash
        url = opened_url(page, is_htmx)
        parsed = urlparse(url)
        assert parsed.scheme == "http"
        assert parsed.netloc == "127.0.0.1:7474"
        assert parsed.path == "/browser"
        query = parse_qs(parsed.query)
        assert query["cmd"] == ["edit"]
        assert query["arg"] == [SCOPED]
        assert query["db"] == [DB]
        assert "browser/import" not in url
        assert "command=" not in url and "database=" not in url
        assert "query=" not in url

    @pytest.mark.parametrize("base", [
        "http://127.0.0.1:7474/",
        "http://127.0.0.1:7474/browser",
    ])
    def test_base_normalization_avoids_double_browser_path(self, dash, base):
        page, is_htmx = dash
        if is_htmx:
            page.evaluate("b => { window._dash._neo4jBrowser = b; }", base)
        else:
            page.evaluate("b => { NEO4J_BROWSER = b; }", base)
        assert urlparse(opened_url(page, is_htmx)).path == "/browser"

    def test_clipboard_query_scopes_db_without_separate_statement(self, dash):
        """USE is a clause in the same statement, not a semicolon-split query."""
        page, is_htmx = dash
        fn = "q => window._dash.withDbUse(q)" if is_htmx else "q => withDbUse(q)"
        result = page.evaluate(fn, CYPHER)
        assert result == SCOPED
        assert ";" not in result

    def test_db_scoping_is_idempotent(self, dash):
        page, is_htmx = dash
        fn = "q => window._dash.withDbUse(q)" if is_htmx else "q => withDbUse(q)"
        assert page.evaluate(fn, SCOPED) == SCOPED
        assert page.evaluate(fn, "  USE other MATCH (n) RETURN n") == "  USE other MATCH (n) RETURN n"

    def test_db_scoping_reads_current_db_at_copy_time(self, dash):
        """Health polls can change the DB after load; copies must use the current one."""
        page, is_htmx = dash
        if is_htmx:
            page.evaluate("() => { window._dash._neo4jDb = 'custom-kg'; }")
        else:
            page.evaluate("() => { NEO4J_DB = 'custom-kg'; }")
        fn = "q => window._dash.withDbUse(q)" if is_htmx else "q => withDbUse(q)"
        assert page.evaluate(fn, CYPHER) == "USE `custom-kg`\n" + CYPHER
        url = opened_url(page, is_htmx)
        query = parse_qs(urlparse(url).query)
        assert query["arg"] == ["USE `custom-kg`\n" + CYPHER]
        assert query["db"] == ["custom-kg"]

    def test_tactic_click_scopes_with_db_current_at_click_time(self, dash):
        """Raw query is scoped on click so tactics attached before health polls
        still use the current database."""
        page, is_htmx = dash
        page.evaluate("""() => {
            const div = document.createElement('div');
            div.innerHTML = '<div class="tactic"><span class="name">Port Scan</span>'
                          + '<span class="n">3 flows</span></div>';
            document.body.appendChild(div);
            window.__opened = [];
            window.open = url => window.__opened.push(url);
        }""")
        if is_htmx:
            page.evaluate("() => window._dash.attachTacticHandlers(document.body)")
        else:
            page.evaluate("() => attachTacticHandlers(document.body)")
        # Change the DB after the handler is attached.
        if is_htmx:
            page.evaluate("() => { window._dash._neo4jDb = 'custom-kg'; }")
        else:
            page.evaluate("() => { NEO4J_DB = 'custom-kg'; }")
        page.evaluate("""() => {
            document.querySelector('.tactic').dispatchEvent(
                new MouseEvent('click', {bubbles: true, metaKey: true}));
        }""")
        url = page.evaluate("window.__opened[0]")
        assert url, "cmd-click did not open a Neo4j Browser URL"
        query = parse_qs(urlparse(url).query)
        assert query["db"] == ["custom-kg"]
        assert query["arg"][0].startswith("USE `custom-kg`\n")


class TestPlaybookCypher:
    """The generated query must be valid Cypher for the actual KG schema."""

    @pytest.mark.parametrize("path", [
        ["pingsweep"],
        ["vulnerabilityscan", "pingsweep", "vulnerabilityscan",
         "vulnerabilityscan", "vulnerabilityscan", "vulnerabilityscan",
         "dictionaryattack", "dictionaryattack", "pingsweep",
         "vulnerabilityscan"],
    ])
    def test_builder_uses_step_edges_and_full_window(self, dash, path):
        page, is_htmx = dash
        if is_htmx:
            query = page.evaluate("p => window._dash.buildPlaybookCypher(p)", path)
        else:
            query = page.evaluate("p => buildPlaybookCypher(p)", path)

        n = len(path)
        assert "MATCH (s:Session)-[st:STEP]->(c:AttackClass)" in query
        assert "s.steps" not in query
        # Cypher's all() uses WHERE; a list-comprehension pipe is invalid here.
        assert "all(i IN range(" not in query
        assert f"WHERE total >= {n}" in query
        assert f"range(0, {n - 1})" in query
        assert f"range(winStart, winStart + {n - 1})" in query
        assert "WHERE matchFlags[i] | i" in query
        assert "RETURN s, w.st AS step" in query
        for cls in path:
            assert f"'{cls}'" in query


class TestTargetedHostCypher:
    """Victim rows get their own victim/source-path query, not the tactic query."""

    def test_builder_uses_victim_and_source_paths(self, dash):
        page, is_htmx = dash
        query = page.evaluate(
            "h => window._dash.buildTargetedHostCypher(h, 1795380000)",
            "10.0.2.15",
        )
        assert ("MATCH p = (attacker:Host)-[f:FLOWS_TO]->"
                "(v:Host {ip: '10.0.2.15'})") in query
        assert ("q = (v)-[u:TARGETED_BY {class: f.class}]->(c:AttackClass)"
                "-[:INSTANCE_OF]->(t:Technique)-[:USES]->(tac:Tactic)") in query
        assert "WHERE f.ts >= 1795380000" in query
        assert "RETURN p, q" in query
        assert "[p = (t)<-[:MITIGATES]-(:Mitigation) | p][..5] AS mitigation_paths" in query
        assert "[p = (t)<-[:HAS_COMPONENT]-(:CVE) | p][..8] AS cve_paths" in query
        assert "[p = (t)<-[:HAS_COMPONENT]-(:CVE)-[:EXPLOITS]->(:CWE) | p][..8] AS weakness_paths" in query
        assert "ORDER BY f.ts DESC" in query
        assert "LIMIT 50" in query

    def test_legacy_model_is_still_available(self, dash):
        page, is_htmx = dash
        query = page.evaluate("""() => {
            window._dash._flowModel = 'node';
            return window._dash.buildTargetedHostCypher('10.0.2.15', 1795380000);
        }""")
        assert ("MATCH p = (v:Host {ip: '10.0.2.15'})<-[:TO]-(f:Flow)"
                "-[:FROM]->(attacker:Host)") in query
        assert ("q = (f)-[:PREDICTED_IN]->(c:AttackClass)-[:INSTANCE_OF]"
                "->(t:Technique)-[:USES]->(tac:Tactic)") in query

    def test_builder_escapes_host_literal(self, dash):
        page, is_htmx = dash
        query = page.evaluate(
            "h => window._dash.buildTargetedHostCypher(h, 1)",
            "10.0.2.15' OR 1=1 --",
        )
        assert "10.0.2.15\\'" in query

    def test_targeted_host_click_scopes_with_current_db(self, dash):
        page, is_htmx = dash
        page.evaluate("""() => {
            const div = document.createElement('div');
            div.innerHTML = '<table><tr><td class="tgt-host">10.0.2.15</td></tr></table>';
            document.body.appendChild(div);
            window.__opened = [];
            window.open = url => window.__opened.push(url);
        }""")
        page.evaluate("() => window._dash.attachTargetedHandlers(document.body)")
        # Change the DB after handlers are attached, as a late health poll would.
        page.evaluate("() => { window._dash._neo4jDb = 'custom-kg'; }")
        page.evaluate("""() => document.querySelector('.tgt-host').dispatchEvent(
            new MouseEvent('click', {bubbles: true, metaKey: true}))""")

        url = page.evaluate("window.__opened[0]")
        assert url, "cmd-click on a targeted host did not open a Neo4j Browser URL"
        query = parse_qs(urlparse(url).query)
        assert query["db"] == ["custom-kg"]
        arg = query["arg"][0]
        assert arg.startswith("USE `custom-kg`\n")
        assert "ip: '10.0.2.15'" in arg
        assert "-[f:FLOWS_TO]->" in arg
        assert "TARGETED_BY" in arg


class TestSubnetCypher:
    """The subnet rollup deep link keeps Subnet plus technical context visible."""

    def test_subnet_query_includes_context_nodes(self, dash):
        page, is_htmx = dash
        query = page.evaluate(
            "s => window._dash.buildSubnetCypher(s, 1795380000)",
            "10.0.0.0/24",
        )
        assert "(sn:Subnet {name: '10.0.0.0/24'})" in query
        assert ":Mitigation" in query and ":CVE" in query and ":CWE" in query
        assert "WHERE f.ts >= 1795380000" in query


class TestTacticCypherByModel:
    """Both storage models produce connected, valid browser queries."""

    def test_relationship_model_links_source_to_kg_chain(self, dash):
        page, is_htmx = dash
        query = page.evaluate("""() => {
            window._dash._flowModel = 'relationship';
            return window._dash.buildTacticCypher('impact');
        }""")
        assert "(h:Host)-[f:FLOWS_TO]->(victim:Host)" in query
        assert "(h)-[u:USED_CLASS {class: f.class}]->(c:AttackClass)" in query
        assert "RETURN p, q, mitigation_paths, cve_paths, weakness_paths" in query
        assert ":Mitigation" in query and ":CVE" in query and ":CWE" in query
        assert "collect(DISTINCT pm)[..5] AS mitigation_paths" in query
        assert "collect(DISTINCT pc)[..8] AS cve_paths" in query
        assert "collect(DISTINCT pw)[..8] AS weakness_paths" in query
        assert "OPTIONAL MATCH pw = (v:CVE)-[:EXPLOITS]->(:CWE)" in query
        # Context is aggregated before the flow MATCH, so all 50 rows share it.
        assert query.index("MATCH (tac:Tactic") < query.index("MATCH p =")

    def test_node_model_remains_the_reversible_fallback(self, dash):
        page, is_htmx = dash
        query = page.evaluate("""() => {
            window._dash._flowModel = 'node';
            return window._dash.buildTacticCypher('impact');
        }""")
        assert "(h:Host)<-[:FROM]-(f:Flow)-[:PREDICTED_IN]->(c:AttackClass)" in query
        assert "RETURN p, mitigation_paths, cve_paths, weakness_paths" in query
        assert ":Mitigation" in query and ":CVE" in query and ":CWE" in query
        assert query.index("MATCH (tac:Tactic") < query.index("MATCH p =")
