"""A group head must show the per-flow verdict, not relabel it to an untrusted scan family.

Display only: alarms, counters, filters and the original verdict must stay unchanged.
"""

from pathlib import Path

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

HEALTH = {
    "ok": True, "source": "csv", "staged_file": None, "num_flows": 20,
    "model": "tshark: 10 classes, 0 vocab entries", "model_set": "tshark",
    "calibration": None, "playback_speed": None, "rag": False, "kg": False,
}

WS_SHIM = """
class FakeWS {
  constructor(){ this.readyState = 1; }
  send(){} close(){ this.readyState = 3; }
  addEventListener(){} removeEventListener(){}
}
window.WebSocket = FakeWS;
"""

# Per-flow SYN Flood (~0.99) vs an untrusted window scan label; `corr` stays 0
# because it requires the per-flow class to equal the window label.
FLOOD_FLOWS = []
for _i in range(1, 4):
    FLOOD_FLOWS.append({
        "_id": f"syn{_i}", "class": "SYN Flood", "is_attack": True,
        "conf": 0.99, "ts": 1700000000 + _i,
        "src_ip": f"10.0.0.{_i}", "dst_ip": "192.0.2.1",
        "src_port": 1000 + _i, "dst_port": 443, "proto": "TCP",
        "group": {
            "key": "dst:192.0.2.1", "dst": "192.0.2.1",
            "label": "Vulnerability Scan", "conf": 0.95, "trusted": False,
            "n_srcs": 3, "pkt_rate": 120, "span": 5.0,
        },
    })

# An untrusted window sub-type must not override confident per-flow Port Scan calls.
PORT_SCAN_FLOWS = []
for _i, _conf in enumerate((0.97, 0.988, 0.97), start=1):
    _f = dict(FLOOD_FLOWS[_i - 1])
    _f["_id"] = f"ps{_i}"
    _f["class"] = "Port Scan"
    _f["conf"] = _conf
    _f["group"] = dict(FLOOD_FLOWS[_i - 1]["group"], conf=0.84)
    PORT_SCAN_FLOWS.append(_f)

BENIGN_FLOWS = []
for _i in range(1, 3):
    f = dict(FLOOD_FLOWS[_i - 1])
    f["_id"] = f"ben{_i}"
    f["class"] = "Benign"
    f["is_attack"] = False
    BENIGN_FLOWS.append(f)

# Benign is never a trusted window override, so counted per-flow attacks must win the head.
BENIGN_WINDOW_FLOWS = []
for _i in range(1, 3):
    _f = dict(FLOOD_FLOWS[_i - 1])
    _f["_id"] = f"bw{_i}"
    _f["class"] = "Ping Sweep"
    _f["conf"] = 0.68
    _f["is_attack"] = True
    _f["group"] = dict(FLOOD_FLOWS[_i - 1]["group"],
                       label="Benign", conf=0.9, trusted=False,
                       pkt_rate=0.8, n_srcs=1)
    BENIGN_WINDOW_FLOWS.append(_f)

# A TRUSTED window attack at 0.9: the effective verdict is a red attack even
# though each individual card is a confident Benign. Under the "attack" chip
# the cards are filtered out, so the GROUP must stay visible on the strength
# of its effective verdict alone (this is the group-level fallback in
# reapplyFilters in the console).
TRUSTED_WINDOW_FLOWS = []
for _i in range(1, 3):
    _f = dict(FLOOD_FLOWS[_i - 1])
    _f["_id"] = f"tw{_i}"
    _f["class"] = "Benign"
    _f["is_attack"] = False
    _f["conf"] = 0.9
    _f["group"] = dict(FLOOD_FLOWS[_i - 1]["group"],
                       label="Ping Sweep", conf=0.9, trusted=True)
    TRUSTED_WINDOW_FLOWS.append(_f)

HEAD = r"""() => {
  const g = document.querySelector('#feed .src-group');
  if (!g) return null;
  const cls = g.querySelector('.grp-cls');
  const conf = g.querySelector('.grp-conf');
  return {
    text: (cls?.textContent || '').trim().replace(/^⚠\s*/, ''),
    title: cls?.getAttribute('title') || '',
    color: cls?.style.color || '',
    conf: (conf?.textContent || '').trim(),
    confTitle: conf?.getAttribute('title') || '',
    alarm: g.classList.contains('grp-alarm'),
    cards: Array.from(g.querySelectorAll('.card .cls'))
                .map(e => (e.textContent || '').trim()),
  };
}"""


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
            route.fulfill(json=HEALTH)
        elif "/api/state" in url:
            route.fulfill(json={"running": True, "error": None})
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


ADD = {
    False: "flows => flows.forEach(f => addCard({...f}))",
    True: "flows => flows.forEach(f => window._dash.addCard({...f}))",
}


def seed(page, is_htmx, flows):
    page.evaluate(ADD[is_htmx], flows)
    return page.evaluate(HEAD)


class TestFloodCohortDisplay:
    def test_head_shows_per_flow_call_not_scan_family(self, dash):
        page, is_htmx = dash
        head = seed(page, is_htmx, FLOOD_FLOWS)
        assert head is not None
        assert head["text"] == "SYN Flood"
        assert "Scan (subtype unconfirmed)" not in head["text"]
        assert "Vulnerability Scan" in head["title"]
        assert "SYN Flood" in head["title"]

    def test_effective_verdict_drives_alarm_and_confidence(self, dash):
        page, is_htmx = dash
        head = seed(page, is_htmx, FLOOD_FLOWS)
        # Per-flow SYN Flood calls are the final verdict counted in ATTACKS, so
        # the head uses their confidence instead of the dim window suggestion.
        assert head["alarm"] is True
        assert head["color"] == "var(--alert)"
        assert head["conf"] == "99% · 3/3 agree"
        assert all(c == "SYN Flood" for c in head["cards"])

    def test_family_relabel_stays_when_per_flow_is_benign(self, dash):
        page, is_htmx = dash
        head = seed(page, is_htmx, BENIGN_FLOWS)
        assert head["text"] == "Scan (subtype unconfirmed)"

    def test_family_relabel_is_dim_not_benign_green(self, dash):
        """Display-only does not mean safe: the family head must not look benign."""
        page, is_htmx = dash
        head = seed(page, is_htmx, BENIGN_FLOWS)
        assert head["text"] == "Scan (subtype unconfirmed)"
        assert head["color"] == "var(--dim)"
        assert head["alarm"] is False
        # The suggestion gets the "*" marker and its explanatory tooltip,
        # instead of silently losing its confidence.
        assert head["conf"] == "95% *"
        assert "cannot reliably distinguish scan sub-types" in head["confTitle"]

    def test_family_group_modal_does_not_call_it_benign(self, dash):
        page, is_htmx = dash
        seed(page, is_htmx, BENIGN_FLOWS)
        page.locator("#feed .src-group .grp-cls").click()
        sub = page.locator("#modalBox .modal-sub").inner_text()
        # The headline is the head's verdict (the family label on the card).
        assert "Scan (subtype unconfirmed)" in page.locator("#modalBox h3").inner_text()
        assert "Unconfirmed scan family" in sub
        assert "Benign" not in sub
        # The window verdict is demoted below the headline, with the reason.
        head = page.locator("#modalBox .modal-head").inner_text()
        assert "Window verdict" in head
        assert "Vulnerability Scan" in head
        assert "cannot reliably distinguish scan sub-types" in head

    def test_family_group_is_not_claimed_by_the_benign_filter(self, dash):
        page, is_htmx = dash
        flows = [dict(f, **{"class": "Dictionary Attack", "conf": 0.4})
                 for f in FLOOD_FLOWS]
        seed(page, is_htmx, flows)
        page.evaluate("() => document.querySelector(\"[data-f='benign']\").click()")
        assert page.locator("#feed .src-group").is_hidden()
        # The low-confidence non-Benign cards must not pass as benign either.
        assert all(not c.is_visible() for c in page.locator("#feed .card").all())

    def test_benign_group_keeps_its_green_style(self, dash):
        """Only the unconfirmed family label changes colour; real Benign stays green."""
        page, is_htmx = dash
        flows = [dict(f, group=dict(f["group"], label="Benign", conf=0.9,
                                    trusted=True))
                 for f in BENIGN_FLOWS]
        head = seed(page, is_htmx, flows)
        assert head["text"] == "Benign"
        assert head["color"] == "var(--benign)"

    def test_weak_per_flow_call_keeps_family_relabel(self, dash):
        page, is_htmx = dash
        flows = [dict(f, conf=0.14) for f in FLOOD_FLOWS]
        head = seed(page, is_htmx, flows)
        assert head["text"] == "Scan (subtype unconfirmed)"

    def test_confident_per_flow_scan_class_beats_wrong_window_subtype(self, dash):
        page, is_htmx = dash
        head = seed(page, is_htmx, PORT_SCAN_FLOWS)
        assert head["text"] == "Port Scan"
        assert "Scan (subtype unconfirmed)" not in head["text"]
        assert "Vulnerability Scan" in head["title"]
        assert "Port Scan" in head["title"]
        # The head mirrors the ATTACKS counter: red, per-flow mean confidence, agreeing children.
        assert head["conf"] == "98% · 3/3 agree"
        assert head["alarm"] is True
        assert all(c == "Port Scan" for c in head["cards"])

    def test_mixed_confidence_keeps_family_relabel(self, dash):
        page, is_htmx = dash
        flows = [dict(PORT_SCAN_FLOWS[0], conf=0.97)] \
            + [dict(f, conf=0.1) for f in PORT_SCAN_FLOWS[1:]]
        head = seed(page, is_htmx, flows)
        # Mean confidence of the dominant class is ~0.39 < ATTACK_CONF.
        assert head["text"] == "Scan (subtype unconfirmed)"

    def test_benign_window_does_not_hide_counted_per_flow_attacks(self, dash):
        """A Benign window is not a trusted override; the head follows per-flow, with the window label only in the tooltip."""
        page, is_htmx = dash
        head = seed(page, is_htmx, BENIGN_WINDOW_FLOWS)
        assert head["text"] == "Ping Sweep"
        assert head["alarm"] is True
        assert head["conf"] == "68% · 2/2 agree"
        assert "Benign" in head["title"]
        assert "Ping Sweep" in head["title"]
        assert all(c == "Ping Sweep" for c in head["cards"])


class TestGroupModalBrief:
    """The group modal mirrors a single-flow verdict: the headline is the
    head's verdict (the name on the card), and the layer is the headline
    class's own layer (the dominant per-flow class's context/brief). The
    window verdict is shown demoted below the headline when it is overruled.
    """

    def _flows(self, label, cls, conf, group_kg, group_rag, pf_kg=None, pf_ctx=None):
        flows = []
        for i in range(1, 4):
            f = {
                "_id": f"kg{i}", "class": cls, "is_attack": True,
                "conf": conf, "ts": 1700000000 + i,
                "src_ip": f"10.0.0.{i}", "dst_ip": "192.0.2.1",
                "src_port": 1000 + i, "dst_port": 443, "proto": "TCP",
                "group": {
                    "key": "dst:192.0.2.1", "dst": "192.0.2.1",
                    "label": label, "conf": 0.95, "trusted": False,
                    "n_srcs": 3, "pkt_rate": 120, "span": 5.0,
                    "kg": group_kg,
                    "rag": group_rag,
                },
            }
            if pf_kg is not None:
                f["kg"] = pf_kg
            if pf_ctx is not None:
                f["context"] = pf_ctx
            flows.append(f)
        return flows

    def test_layer_is_headline_class_layer_when_head_is_per_flow_consensus(self, dash):
        """Head = per-flow consensus: headline + layer are the per-flow class's.
        The window label's layer is not shown."""
        page, is_htmx = dash
        flows = self._flows(
            "Vulnerability Scan", "SYN Flood", 0.99,
            group_kg={"tactics": ["Discovery"], "techniques": ["T9999"]},
            group_rag="GROUP-LEVEL profile: vulnerability scan brief.",
            pf_kg={"tactics": ["Initial Access"], "techniques": ["T1046"]},
            pf_ctx="SYN Flood profile: syn flood brief.")
        seed(page, is_htmx, flows)
        page.locator("#feed .src-group .grp-cls").click()
        assert "SYN Flood" in page.locator("#modalBox h3").inner_text()
        head = page.locator("#modalBox .modal-head").inner_text()
        assert "Window verdict" in head
        assert "Vulnerability Scan" in head
        body = page.locator("#modalBox").inner_text()
        assert "T1046" in body
        assert "Initial Access" in body
        assert "SYN Flood profile" in body
        assert "T9999" not in body
        assert "Discovery" not in body
        assert "GROUP-LEVEL profile" not in body

    def test_rag_profile_is_headline_class_layer(self, dash):
        """The RAG profile shown is the headline class's, not the window's."""
        page, is_htmx = dash
        flows = self._flows(
            "Vulnerability Scan", "SYN Flood", 0.99,
            group_kg=None,
            group_rag="GROUP-LEVEL profile: vulnerability scan brief.",
            pf_ctx="SYN Flood profile: syn flood brief.")
        seed(page, is_htmx, flows)
        page.locator("#feed .src-group .grp-cls").click()
        assert "SYN Flood" in page.locator("#modalBox h3").inner_text()
        body = page.locator("#modalBox").inner_text()
        assert "SYN Flood profile" in body
        assert "RAG Profile" in body
        assert "GROUP-LEVEL profile" not in body

    def test_family_label_head_shows_window_layer(self, dash):
        """The display-only family head has no class layer of its own, so the
        window label's layer is the honest one."""
        page, is_htmx = dash
        flows = self._flows(
            "OS Scan", "Benign", 0.9,
            group_kg={"tactics": ["Discovery"], "techniques": ["T1046"]},
            group_rag="OS Scan profile: window-label brief.")
        for f in flows:
            f["is_attack"] = False
        seed(page, is_htmx, flows)
        page.locator("#feed .src-group .grp-cls").click()
        assert "Scan (subtype unconfirmed)" in page.locator("#modalBox h3").inner_text()
        head = page.locator("#modalBox .modal-head").inner_text()
        assert "Window verdict" in head
        assert "OS Scan" in head
        body = page.locator("#modalBox").inner_text()
        assert "T1046" in body
        assert "Discovery" in body
        assert "OS Scan profile" in body

    def test_corroborated_head_shows_per_flow_layer(self, dash):
        """Corroborated window verdict: head == window label, no demoted line,
        and the layer is the per-flow class's layer."""
        page, is_htmx = dash
        flows = self._flows(
            "Port Scan", "Port Scan", 0.9,
            group_kg={"tactics": ["Initial Access"], "techniques": ["T9999"]},
            group_rag="GROUP-LEVEL profile.",
            pf_kg={"tactics": ["Discovery"], "techniques": ["T1046"]})
        seed(page, is_htmx, flows)
        page.locator("#feed .src-group .grp-cls").click()
        assert "Port Scan" in page.locator("#modalBox h3").inner_text()
        assert page.locator("#modalBox .modal-head").count() == 0
        body = page.locator("#modalBox").inner_text()
        assert "T1046" in body
        assert "Discovery" in body
        assert "T9999" not in body
        assert "Initial Access" not in body
