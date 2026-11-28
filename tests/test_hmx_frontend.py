"""Static wiring checks plus Playwright execution of the real shared core.js (not a Python mirror)."""

import re
from pathlib import Path

import pytest

import gui.server as GUI

ROOT = Path(__file__).resolve().parent.parent
HTMX_DIR = ROOT / "gui" / "static-htmx"
CORE_JS = ROOT / "gui" / "static" / "js" / "core.js"


class TestHmxFilesExist:

    def test_index_html_exists(self):
        assert (HTMX_DIR / "index.html").is_file(), "gui/static-htmx/index.html missing"

    def test_dashboard_assets_exist(self):
        assert (HTMX_DIR / "js" / "dashboard.js").is_file()
        assert (HTMX_DIR / "css" / "dashboard.css").is_file()

    def test_vendored_libraries_exist(self):
        """HTMX + Alpine are local, so the console has no CDN dependency."""
        assert (HTMX_DIR / "vendor" / "htmx.min.js").is_file()
        assert (HTMX_DIR / "vendor" / "alpine.min.js").is_file()

    def test_original_frontend_is_retired(self):
        assert not (ROOT / "gui" / "static" / "index.html").exists()

    def test_shared_core_exists(self):
        assert CORE_JS.is_file(), f"shared core missing: {CORE_JS}"


class TestHmxHtml:

    @staticmethod
    @pytest.fixture(scope="class")
    def html():
        return (HTMX_DIR / "index.html").read_text()

    @staticmethod
    def _ids(html):
        return set(re.findall(r"""\bid\s*=\s*["']([^"']+)["']""", html))

    def test_required_element_ids_present(self, html):
        ids = self._ids(html)
        groups = {
            "feed": ["feed", "feedCount", "empty", "numFlows", "clsFilter"],
            "stats": ["stats", "sTotal", "sAtk", "sBen", "sRate", "sOpen", "sPkts"],
            "control buttons": ["btnStart", "btnStop", "btnPauseResume", "btnClear"],
            "pcap controls": ["btnPcap", "pcapFile", "btnPcapRun"],
            "side panel": ["side", "sitBody", "pbBody"],
            "modal": ["modalOverlay", "modalBox"],
            "tooltips/toasts": ["kgTooltip", "toastContainer"],
            "selectors/settings": ["srcSelect", "speedPreset"],
            "view modes": ["grpSrc", "grpDst", "sortTime", "sortCount"],
        }
        for name, required in groups.items():
            missing = sorted(set(required) - ids)
            assert not missing, f"HTML missing {name} element ids: {missing}"

    def test_alpine_htmx_and_static_assets_wired(self, html):
        assert 'x-data="socDashboard()"' in html
        assert 'x-init="init()"' in html
        for asset in ("/static/vendor/htmx.min.js", "/static/vendor/alpine.min.js",
                      "/static/css/dashboard.css", "/static/js/dashboard.js",
                      "/static-core/core.js"):
            assert asset in html, f"{asset} not loaded by index.html"
        # No CDN reference may remain: air-gapped deployments must work.
        assert "unpkg.com" not in html and "jsdelivr" not in html

    def test_filter_and_mode_controls_present(self, html):
        chips = set(re.findall(r"""\bdata-f\s*=\s*["']([^"']+)["']""", html))
        assert {"all", "attack", "benign"} <= chips, "filter chips missing"

    def test_single_state_driven_pause_resume_button(self):
        html = (HTMX_DIR / "index.html").read_text()
        assert html.count('id="btnPauseResume"') == 1
        assert 'id="btnPause"' not in html and 'id="btnResume"' not in html


class TestHmxJavaScript:

    @staticmethod
    @pytest.fixture(scope="class")
    def js():
        return (HTMX_DIR / "js" / "dashboard.js").read_text()

    def test_essential_api_and_handlers_defined(self, js):
        patterns = {
            "dashboard factory": r"function\s+socDashboard\s*\(",
            "websocket + reconnect": r"scheduleReconnect",
            "flow/card handling": r"\b(makeCard|addCard|handleMessage)\b",
            "classified counter": r"num_classified",
            "controls wiring": r"wireUpControls|wireUpKeyboard",
            "pcap run": r"\brunPcap\b",
            "feed filtering": r"reapplyFilters|passesFilter",
            "group/sort modes": r"setGroupMode|reorderFeed|setSortMode",
            "stats rendering": r"renderStats",
            "toast system": r"showToast",
            "class modal": r"openClassModal|closeClassModal",
            "KG side panel": r"pollSituation|attachTacticHandlers|attachPlaybookHandlers",
            "helpers": r"\b(relTime|fmt|esc)\b",
            "resize handle": r"wireUpResizeHandle",
            "shared core delegation": r"\bAciCore\b",
            "effective group verdict": r"groupEffectiveVerdict",
        }
        for name, pattern in patterns.items():
            assert re.search(pattern, js), f"dashboard.js missing {name}"

    def test_api_endpoints_called(self, js):
        endpoints = set(re.findall(r"/api/[a-z_]+", js))
        required = {
            "/api/health", "/api/start", "/api/stop", "/api/pause", "/api/resume",
            "/api/situation", "/api/playbooks",
            "/api/set_playback_speed", "/api/run_pcap", "/api/run_staged_pcap",
            "/api/switch_source",
        }
        assert required <= endpoints, f"dashboard.js missing endpoints: {sorted(required - endpoints)}"


class TestHmxCss:

    def test_stylesheet_defines_visual_contract(self):
        css = (HTMX_DIR / "css" / "dashboard.css").read_text()
        variables = set(re.findall(r"--[\w-]+(?=\s*:)", css))
        assert {"--bg", "--alert", "--benign"} <= variables
        for group, required in {
            "cards": {".card", ".card.attack", ".card.benign", ".card.uncertain"},
            "stats": {".stats", ".stat"},
            "buttons": {".btn", ".btn.start", ".btn.stop"},
            "groups/tactics": {".src-group", ".grp-alarm", ".tactic", ".tactic-bar"},
            "overlays": {".modal", ".modal-overlay", ".toast", ".toast-item",
                         ".kg-tooltip"},
        }.items():
            # Selectors may be compound (e.g. `.src-group.grp-alarm`), so a
            # substring test is the tolerant, still meaningful contract here.
            missing = sorted(sel for sel in required if sel not in css)
            assert not missing, f"CSS missing {group} styles: {missing}"


class TestServerIntegration:

    def test_built_app_has_expected_routes_and_static_mounts(self):
        # build_app only uses `state` inside route bodies, so a plain object is
        # enough to construct the app without loading models/Neo4j.
        app = GUI.build_app(object())
        paths = {getattr(route, "path", "") for route in app.routes}
        required = {
            "/", "/ws", "/api/health", "/api/state", "/api/start", "/api/stop",
            "/api/pause", "/api/resume", "/api/run_pcap", "/api/switch_source",
            "/api/situation", "/api/playbooks",
            "/api/set_playback_speed", "/static", "/static-core",
        }
        assert required <= paths, f"missing routes/mounts: {sorted(required - paths)}"

        mounts = {route.name: route for route in app.routes
                  if getattr(route, "name", None) in ("static", "static-core")}
        assert Path(mounts["static"].app.directory).resolve() == HTMX_DIR
        assert (Path(mounts["static-core"].app.directory) / "core.js").resolve() == CORE_JS

    def test_no_frontend_switch_flag_remains(self):
        """The console is the sole frontend; --frontend was retired."""
        # Importing main's parser isn't practical (it runs uvicorn), so assert
        # against the shipped source text instead.
        # Frontend config lives in gui/helpers.py after the server.py split.
        src = (ROOT / "gui" / "server.py").read_text()
        assert "--frontend" not in src
        pkg_src = "".join(
            f.read_text() for f in (ROOT / "gui").glob("*.py")
        )
        assert "--frontend" not in pkg_src
        assert "static-htmx" in (ROOT / "gui" / "helpers.py").read_text()


class TestSharedCoreExists:

    def test_exposes_aci_core(self):
        text = CORE_JS.read_text()
        assert "AciCore" in text
        assert "window.AciCore" in text or "globalThis" in text

    def test_core_uses_strict_mode(self):
        assert "'use strict'" in CORE_JS.read_text()

    def test_core_is_dom_free(self):
        """The core must stay DOM-free (pure) so it is safe in the console."""
        text = CORE_JS.read_text()
        assert "document." not in text, "core.js touches the DOM -- must stay pure"

    def test_core_functions_present(self):
        text = CORE_JS.read_text()
        for fn in ("passesFilter", "groupKeyForIp", "bucketKey",
                   "groupVerdictDisplay", "statsFromState", "fmt"):
            assert f"function {fn}" in text or f"{fn}(" in text, f"core.js missing {fn}"
        assert "ATTACK_CONF" in text
        assert "SCAN_CLASSES" in text

    def test_console_loads_the_core(self):
        html = (HTMX_DIR / "index.html").read_text()
        assert "static-core/core.js" in html

    def test_console_delegates_to_the_core(self):
        assert "AciCore" in (HTMX_DIR / "js" / "dashboard.js").read_text()


@pytest.fixture(scope="module")
def aci_core_page():
    """Load real core.js in headless Chromium; skip cleanly if Playwright or Chromium is unavailable."""
    sync_api = pytest.importorskip("playwright.sync_api")
    playwright = sync_api.sync_playwright().start()
    try:
        browser = playwright.chromium.launch(headless=True)
    except Exception as exc:  # pragma: no cover - depends on the environment
        playwright.stop()
        pytest.skip(f"headless Chromium unavailable: {exc}")
    try:
        page = browser.new_page()
        page.add_script_tag(content=CORE_JS.read_text())
        yield page
    finally:
        browser.close()
        playwright.stop()


@pytest.mark.slow
class TestAciCoreJsExecution:
    """Assert real outputs of the shared core (no Python mirrors)."""

    @staticmethod
    def _call(page, expression, arg=None):
        return page.evaluate(expression, arg)

    def _display(self, page, label, untrusted, conf, per_flow=None,
                 per_flow_conf=None):
        return self._call(
            page,
            "([label, untrusted, conf, pf, pfConf]) => "
            "AciCore.groupVerdictDisplay(label, untrusted, conf, pf, pfConf)",
            [label, untrusted, conf, per_flow, per_flow_conf],
        )

    def test_core_exposes_expected_api(self, aci_core_page):
        keys = self._call(aci_core_page, "Object.keys(AciCore).sort()")
        assert keys == sorted(["ATTACK_CONF", "SCAN_CLASSES", "passesFilter",
                               "attackTag", "parseFlowCap",
                               "groupKeyForIp", "bucketKey", "dominantClass",
                               "groupVerdictDisplay", "groupEffectiveVerdict",
                               "statsFromState", "fmt"])

    def test_constants_attack_conf_and_scan_classes(self, aci_core_page):
        assert self._call(aci_core_page, "AciCore.ATTACK_CONF") == 0.5
        assert self._call(aci_core_page, "AciCore.SCAN_CLASSES") == [
            "Port Scan", "OS Scan", "Vulnerability Scan", "Ping Sweep", "Host Discovery",
        ]

    def test_untrusted_port_scan_relabels_to_family(self, aci_core_page):
        d = self._display(aci_core_page, "Port Scan", True, 0.51)
        assert d["label"] == "Scan (subtype unconfirmed)"
        assert d["isFamily"] is True
        assert "at 51%" in d["hint"]
        assert "Port Scan" in d["hint"]

    def test_untrusted_scan_guard_is_confidence_independent(self, aci_core_page):
        """Dim 29% and high 98% calls are equally unreliable sub-types."""
        for conf, pct in ((0.29, "29%"), (0.98, "98%")):
            d = self._display(aci_core_page, "Port Scan", True, conf)
            assert d["isFamily"] is True
            assert d["label"] == "Scan (subtype unconfirmed)"
            assert f"at {pct}" in d["hint"]

    def test_trusted_or_corroborated_scan_is_unchanged(self, aci_core_page):
        for label in self._call(aci_core_page, "AciCore.SCAN_CLASSES"):
            d = self._display(aci_core_page, label, False, 0.51)
            assert d == {"label": label, "isFamily": False, "hint": None}

    def test_non_scan_label_is_unchanged(self, aci_core_page):
        for label in ("SYN Flood", "Benign"):
            d = self._display(aci_core_page, label, True, 0.51)
            assert d == {"label": label, "isFamily": False, "hint": None}

    @pytest.mark.parametrize("window,per_flow,conf", [
        ("Vulnerability Scan", "SYN Flood", 0.99),
        ("Vulnerability Scan", "Port Scan", 0.97),
        ("OS Scan", "Port Scan", 0.97),
    ])
    def test_untrusted_scan_yields_to_confident_per_flow_call(
            self, aci_core_page, window, per_flow, conf):
        """A confident per-flow cohort name must not be hidden by a wrong window label."""
        d = self._display(aci_core_page, window, True, 0.84, per_flow, conf)
        assert d["label"] == per_flow
        assert d["isFamily"] is False
        assert window in d["hint"]
        assert "84%" in d["hint"]
        assert per_flow in d["hint"]

    def test_weak_per_flow_call_keeps_family_relabel(self, aci_core_page):
        d = self._display(aci_core_page, "Vulnerability Scan", True, 0.95,
                          "SYN Flood", 0.14)
        assert d["label"] == "Scan (subtype unconfirmed)"
        assert d["isFamily"] is True

    @pytest.mark.parametrize("per_flow", [None, "", "Benign", "benign"])
    def test_family_relabel_kept_without_concrete_alternative(
            self, aci_core_page, per_flow):
        for window in ("Port Scan", "Vulnerability Scan"):
            d = self._display(aci_core_page, window, True, 0.95, per_flow)
            assert d["label"] == "Scan (subtype unconfirmed)"
            assert d["isFamily"] is True

    def test_per_flow_call_does_not_override_a_trusted_window(self, aci_core_page):
        d = self._display(aci_core_page, "OS Scan", False, 0.98, "SYN Flood")
        assert d == {"label": "OS Scan", "isFamily": False, "hint": None}

    def test_effective_verdict_benign_window_follows_counted_per_flow(self,
                                                                     aci_core_page):
        """A Benign window is not authoritative when per-flow attacks count."""
        grp = {
            "verdict": {"label": "Benign", "conf": 0.9, "trusted": False},
            "pfClasses": {"Ping Sweep": 2},
            "pfConfSum": {"Ping Sweep": 1.36},
            "corr": 0, "count": 2,
        }
        eff = self._call(aci_core_page,
                         "g => AciCore.groupEffectiveVerdict(g)", grp)
        assert eff["label"] == "Ping Sweep"
        assert eff["conf"] == pytest.approx(0.68)
        assert eff["atk"] is True
        assert eff["alarm"] is True
        assert eff["overridden"] is True
        assert eff["agree"] == 2
        assert "Benign" in eff["hint"]

    def test_effective_verdict_trusted_window_stays_authoritative(self,
                                                                  aci_core_page):
        grp = {
            "verdict": {"label": "OS Scan", "conf": 0.97, "trusted": True},
            "pfClasses": {"Ping Sweep": 3},
            "pfConfSum": {"Ping Sweep": 2.94},
            "corr": 0, "count": 3,
        }
        eff = self._call(aci_core_page,
                         "g => AciCore.groupEffectiveVerdict(g)", grp)
        assert eff["label"] == "OS Scan"
        assert eff["conf"] == pytest.approx(0.97)
        assert eff["overridden"] is False
        assert eff["alarm"] is True
        assert eff["hint"] is None

    def test_effective_verdict_family_relabel_never_alarms(self, aci_core_page):
        grp = {
            "verdict": {"label": "Port Scan", "conf": 0.98, "trusted": False},
            "pfClasses": {"Benign": 2},
            "pfConfSum": {"Benign": 1.96},
            "corr": 0, "count": 2,
        }
        eff = self._call(aci_core_page,
                         "g => AciCore.groupEffectiveVerdict(g)", grp)
        assert eff["label"] == "Scan (subtype unconfirmed)"
        assert eff["isFamily"] is True
        assert eff["alarm"] is False

    def test_dominant_class(self, aci_core_page):
        expr = "counts => AciCore.dominantClass(counts)"
        assert self._call(aci_core_page, expr, {}) is None
        assert self._call(aci_core_page, expr, None) is None
        assert self._call(aci_core_page, expr,
                          {"SYN Flood": 4, "Benign": 1}) == "SYN Flood"
        # Ties keep first-seen order.
        assert self._call(aci_core_page, expr,
                          {"SYN Flood": 2, "Benign": 2}) == "SYN Flood"

    def test_passes_filter_attack_gate(self, aci_core_page):
        expr = "([r, f, c]) => AciCore.passesFilter(r, f, c)"
        attack = {"is_attack": True, "class": "SYN Flood"}
        benign = {"is_attack": False, "class": "Benign"}
        assert self._call(aci_core_page, expr, [attack, "attack", "__all"]) is True
        assert self._call(aci_core_page, expr, [benign, "attack", "__all"]) is False

    def test_passes_filter_benign_gate(self, aci_core_page):
        expr = "([r, f, c]) => AciCore.passesFilter(r, f, c)"
        attack = {"is_attack": True, "class": "SYN Flood"}
        benign = {"is_attack": False, "class": "Benign"}
        assert self._call(aci_core_page, expr, [benign, "benign", "__all"]) is True
        assert self._call(aci_core_page, expr, [attack, "benign", "__all"]) is False

    def test_passes_filter_class_gate(self, aci_core_page):
        expr = "([r, f, c]) => AciCore.passesFilter(r, f, c)"
        syn = {"is_attack": True, "class": "SYN Flood"}
        assert self._call(aci_core_page, expr, [syn, "all", "SYN Flood"]) is True
        assert self._call(aci_core_page, expr, [syn, "all", "DNS Flood"]) is False
        assert self._call(aci_core_page, expr, [syn, "all", "__all"]) is True

    def test_attack_tag_gates_low_confidence_calls(self, aci_core_page):
        """A raw is_attack below 0.5 is 'uncertain', not red, and is hidden from the 'attacks' chip."""
        expr = "(r) => AciCore.attackTag(r)"
        assert self._call(aci_core_page, expr,
                          {"is_attack": True, "conf": 0.9, "class": "SYN Flood"}) is True
        assert self._call(aci_core_page, expr,
                          {"is_attack": True, "conf": 0.2, "class": "SYN Flood"}) is False
        # An explicit server-side confident flag wins.
        assert self._call(aci_core_page, expr,
                          {"is_attack": False, "is_confident_attack": True,
                           "conf": 0.9, "class": "SYN Flood"}) is True

    def test_attack_tag_keeps_window_overridden_card_in_per_flow_scope(self, aci_core_page):
        """A window/gate override counts red in ATTACKS, but the card's tag follows the per-flow call."""
        expr = "(r) => AciCore.attackTag(r)"
        overridden = {"final_source": "mirror", "class": "Benign", "conf": 0.9,
                      "is_attack": True, "is_confident_attack": True}
        assert self._call(aci_core_page, expr, overridden) is False

    def test_parse_flow_cap_zero_means_all(self, aci_core_page):
        expr = "([v, f]) => AciCore.parseFlowCap(v, f)"
        assert self._call(aci_core_page, expr, ["0", 1000]) == 0
        assert self._call(aci_core_page, expr, [0, 1000]) == 0
        assert self._call(aci_core_page, expr, ["37", 1000]) == 37
        assert self._call(aci_core_page, expr, ["", 1000]) == 1000
        assert self._call(aci_core_page, expr, ["-5", 1000]) == 1000
        assert self._call(aci_core_page, expr, ["0", 0]) == 0

    def test_group_key_ipv4_and_trailing_port(self, aci_core_page):
        expr = "(ip) => AciCore.groupKeyForIp(ip)"
        assert self._call(aci_core_page, expr, "192.168.3.1") == "192.168.3"
        assert self._call(aci_core_page, expr, "192.168.3.1:53") == "192.168.3"

    def test_group_key_ipv6_quirk(self, aci_core_page):
        expr = "(ip) => AciCore.groupKeyForIp(ip)"
        # lastIndexOf(':') strips a trailing all-digit hextet ("::1").
        assert self._call(aci_core_page, expr, "2001:db8::1") == "2001:db8:"
        assert self._call(aci_core_page, expr, "2001:db8:1:a") == "2001:db8:1:a"
        assert "." not in self._call(aci_core_page, expr, "2001:db8:1:a")

    def test_group_key_null_and_empty(self, aci_core_page):
        expr = "(ip) => AciCore.groupKeyForIp(ip)"
        assert self._call(aci_core_page, expr, None) is None
        assert self._call(aci_core_page, expr, "") is None

    def test_bucket_key_selects_src_or_dst(self, aci_core_page):
        card = {"ds": "192.168.3.1", "ds2": "10.0.0.5"}
        expr = "([card, mode]) => AciCore.bucketKey(card, mode)"
        assert self._call(aci_core_page, expr, [card, "src"]) == "192.168.3"
        assert self._call(aci_core_page, expr, [card, "dst"]) == "10.0.0"
        assert self._call(aci_core_page, expr, [card, "none"]) is None

    def test_stats_from_state_rate(self, aci_core_page):
        st = self._call(aci_core_page, "(s) => AciCore.statsFromState(s)", {
            "num_classified": 100, "num_attacks": 20, "num_confident_attacks": 20,
        })
        assert st["total"] == 100
        assert st["attacks"] == 20
        assert st["rate"] == "20.0%"

    def test_stats_from_state_low_guesses_and_zero_total(self, aci_core_page):
        expr = "(s) => AciCore.statsFromState(s)"
        st = self._call(aci_core_page, expr, {
            "num_classified": 10, "num_attacks": 8, "num_confident_attacks": 5,
        })
        assert st["lowGuesses"] == 3
        assert st["rate"] == "50.0%"
        assert self._call(aci_core_page, expr, {})["rate"] is None

    def test_fmt_formats_and_handles_null(self, aci_core_page):
        expr = "(n) => AciCore.fmt(n)"
        assert self._call(aci_core_page, expr, 1234567) == "1,234,567"
        assert self._call(aci_core_page, expr, 0) == "0"
        assert self._call(aci_core_page, expr, None) == "0"


class TestSharedCoreContracts:

    SCAN_CLASSES = {
        "Port Scan", "OS Scan", "Vulnerability Scan", "Ping Sweep", "Host Discovery",
    }

    def test_core_exposes_family_list_and_helper(self):
        text = CORE_JS.read_text()
        for cls in self.SCAN_CLASSES:
            assert f"'{cls}'" in text, f"core.js missing scan class {cls}"
        assert "function groupVerdictDisplay" in text

    def test_console_delegates_effective_group_verdict(self):
        assert "groupEffectiveVerdict" in (HTMX_DIR / "js" / "dashboard.js").read_text()

    def test_core_owns_the_exact_untrusted_guard(self):
        # The guard lives in core.js once, not duplicated in the frontend.
        text = CORE_JS.read_text()
        guard = re.compile(r"v\s*\.\s*trusted\s*===\s*false\s*&&\s*!\s*corroborated")
        assert guard.search(text), "core.js lost the untrusted-window guard"
        confidence_gate = re.compile(
            r"confAtk\s*&&\s*v\s*\.\s*trusted\s*===\s*false")
        assert not confidence_gate.search(text), \
            "core.js must not gate the relabel on window confidence"


# Header tiles and the feed badge update only from snapshot/done messages, so
# the live loop must push a snapshot while running.

class _FakeStop:
    """Minimal stand-in for the App's threading.Event stop/pause state."""

    def __init__(self):
        self._set = False

    def set(self):
        self._set = True

    def is_set(self):
        return self._set


class _LiveApp:
    """Stub with only what ``App._run_live`` reads; the real ``__init__`` loads model weights and Neo4j."""

    _user_stopped = False

    def __init__(self):
        self.state = {
            "packets": 0, "open_flows": 0, "num_classified": 0,
            "num_attacks": 0, "num_benign": 0, "running": True,
            "num_flows": None,
        }
        self.model_set = "scapy"
        self._stop = _FakeStop()
        self._paused = False
        self._buffer = []
        self._routing_v2 = False
        self._flood_gate = None
        self.broadcasts = []

    def _set(self, key, val):
        self.state[key] = val

    def _push_snapshot(self):
        # Mirror the production method by recording the snapshot broadcast.
        snap = dict(self.state)
        snap["clients"] = 0
        snap["running"] = self.state["running"] and not self._user_stopped
        snap["paused"] = self._paused
        self._broadcast({"type": "snapshot", "data": snap})

    def _broadcast(self, msg):
        self.broadcasts.append(msg)

    # Stubbed inference collaborator (no model needed).
    def _consume_rows(self, rows, a):
        self.state["num_classified"] += len(rows)

    # The FlowReassembler's on_flush callback (real one appends to _buffer).
    def _live_flush(self, row):
        self._buffer.append(row)


class TestLiveSnapshotPush:
    """App._run_live must broadcast a snapshot while running so the header
    tiles update in real time (not only when the run ends)."""

    def _wire(self, app, monkeypatch, rounds):
        """Bind real ``_run_live`` to the stub; empty sniff rounds make the loop fast and deterministic."""
        # Bind the stub's collaborators too so ``self`` resolves to the stub.
        app._run_live = GUI.App._run_live.__get__(app, _LiveApp)
        app._push_snapshot = _LiveApp._push_snapshot.__get__(app, _LiveApp)
        app._consume_rows = _LiveApp._consume_rows.__get__(app, _LiveApp)
        app._live_flush = _LiveApp._live_flush.__get__(app, _LiveApp)
        state = {"n": 0}

        def fake_sniff(**kwargs):
            state["n"] += 1
            if state["n"] > rounds:
                app._stop.set()  # self-terminate; skip the terminal flush
            return []

        try:
            import scapy.all as scapy_all
        except ImportError:
            pytest.skip("scapy not installed")
        monkeypatch.setattr(scapy_all, "sniff", fake_sniff)
        return {
            "interface": "lo", "bpf_filter": None, "seconds": None,
            "num_flows": None, "source": "live",
        }

    def test_live_loop_pushes_snapshot_while_running(self, monkeypatch):
        """The live loop must push a stats snapshot while running, not just flow/packet updates."""
        app = _LiveApp()
        a = self._wire(app, monkeypatch, rounds=2)
        app._run_live(a)

        snaps = [m for m in app.broadcasts if m["type"] == "snapshot"]
        assert len(snaps) >= 1, (
            "live loop pushed no stats snapshot -- header tiles would stay at 0 "
            "the whole capture (the all-zero-tiles regression)")

    def test_live_snapshot_carries_counter_fields(self, monkeypatch):
        """The live snapshot must carry the counter fields the client Object.assigns onto its state."""
        app = _LiveApp()
        a = self._wire(app, monkeypatch, rounds=1)
        app.state.update(num_classified=42, num_attacks=17,
                         num_benign=25, packets=1000)
        app._run_live(a)

        snaps = [m for m in app.broadcasts if m["type"] == "snapshot"]
        assert snaps, "no snapshot pushed"
        data = snaps[0]["data"]
        for field in ("num_classified", "num_attacks", "num_benign",
                      "open_flows", "packets"):
            assert field in data, f"live snapshot missing {field!r} (tiles read it)"
        assert data["num_classified"] == 42
        assert data["num_attacks"] == 17
        assert data["num_benign"] == 25
        assert data["packets"] == 1000


# /api/start returns {"started": bool} with no ok/error fields, so the handler must check status + started.

class TestStartResponseContract:
    """The HTMX dashboard Start handler must match what /api/start returns."""

    @staticmethod
    @pytest.fixture(scope="class")
    def sources():
        return ((HTMX_DIR / "js" / "dashboard.js").read_text(),
                (ROOT / "gui" / "routes.py").read_text())

    def test_start_handler_checks_http_status(self, sources):
        js, _ = sources
        assert re.search(r"\bresp\s*\.\s*ok\b", js), \
            "Start handler no longer checks resp.ok -- it will false-alarm"

    def test_start_handler_checks_started_flag(self, sources):
        js, _ = sources
        # Accept either the explicit `started === true` check or `!j.started`;
        # strict equality avoids truthy-string false positives.
        assert (re.search(r"!\s*j\s*\.\s*started\b", js)
                or re.search(r"j\s*\.\s*started\s*===\s*true", js)), \
            "Start handler no longer checks the started flag the route returns"

    def test_start_handler_no_bare_ok_check(self, sources):
        """The Start handler must NOT use the bare ``!j.ok`` false-alarm."""
        js, _ = sources
        match = re.search(r"btnStart\s*\.\s*onclick", js)
        assert match, "btnStart.onclick handler missing"
        tail = js[match.start():]
        stop = re.search(r"btnStop", tail)
        handler = tail[:stop.start()] if stop else tail
        assert not re.search(r"!\s*j\s*\.\s*ok\b", handler), (
            "Start handler uses the bare !j.ok check -- it false-alarms on "
            "every successful start (the /api/start route has no 'ok' field)")

    def test_server_start_route_returns_started(self, sources):
        """The /api/start route must return the ``started`` flag the handler relies on."""
        _, server = sources
        match = re.search(r"async\s+def\s+start\s*\(", server)
        assert match, "/api/start route missing"
        tail = server[match.start():]
        next_route = re.search(r"@app\s*\.\s*(get|post)\s*\(", tail)
        route = tail[:next_route.start()] if next_route else tail
        assert "started" in route, "/api/start no longer returns a 'started' flag"
        assert re.search(r"""JSONResponse\(\s*\{\s*["']started["']\s*:""", route), \
            "/api/start must return JSONResponse with a 'started' key"


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
