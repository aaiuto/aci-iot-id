"""A CLI-staged pcap has no browser file-picker state, so /api/health exposes its name and flow cap to the console."""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import gui.server as GUI  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
HTMX_HTML = ROOT / "gui" / "static-htmx" / "index.html"
DASHBOARD_JS = ROOT / "gui" / "static-htmx" / "js" / "dashboard.js"
CORE_JS = ROOT / "gui" / "static" / "js" / "core.js"

PCAP_NAME = "2023-10-30-09_00_03_wired.pcap"
HEALTH = {
    "ok": True,
    "source": "pcap",
    "staged_file": PCAP_NAME,
    "num_flows": 200,
    "model": "scapy: 13 classes, 0 vocab entries",
    "model_set": "scapy",
    "calibration": None,
    "playback_speed": None,
    "rag": False,
    "kg": False,
}
PER_CLASS_CLASSES = ["Benign", "DNS Flood", "Dictionary Attack", "ICMP Flood",
                     "OS Scan", "Ping Sweep", "Port Scan", "SYN Flood",
                     "Slowloris", "Vulnerability Scan", "Host Discovery",
                     "ARP Spoofing", "UDP Flood"]
PER_CLASS_HEALTH = {
    **HEALTH,
    "calibration": 0.75,
    "calibration_kind": "per-class",
    "calibrated_temperatures": [0.5, 0.5, 1.0, 0.5, 6.0, 0.5, 0.75, 0.5,
                                0.5, 0.5, 0.75, 1.0, 0.5],
    "calibration_classes": PER_CLASS_CLASSES,
}
WINDOW_HEALTH = {
    **PER_CLASS_HEALTH,
    "window_calibration": 0.5,
    "window_calibration_kind": "per-class",
    "window_calibrated_temperatures": [0.5] * 13,
    "window_calibration_classes": PER_CLASS_CLASSES,
    "mirror_threshold": 0.95,
    "trusted_classes": ["Host Discovery", "OS Scan"],
}


_UNSET = object()


def _client(*, source="pcap", staged_file=PCAP_NAME, param_file=PCAP_NAME,
            param_cap=200, runtime_cap=_UNSET, calibrator=None,
            label_mapping=None, mirror_model=None, arbiter=None,
            start=None, state_holder=None, args=None):
    if start is None:
        start = lambda: True
    state = SimpleNamespace(
        state={"source": source, "staged_file": staged_file},
        params={"source": source,
                "file": (param_file if param_file and param_file.startswith("/")
                         else f"/pcaps/{param_file}" if param_file else None),
                "num_flows": param_cap},
        start=start,
        model_set="scapy",
        label_mapping=label_mapping or {0: "Benign"},
        vocab_sizes={},
        calibrator=calibrator or {"temperature": 8.0},
        enricher=None,
        kg_graph=None,
        tshark_model=None,
        _mirror_model=mirror_model,
        _arbiter=arbiter,
    )
    if runtime_cap is not _UNSET:
        # Present-but-None means the user chose 0 = all flows; it must not
        # fall back to the CLI cap.
        state.state["num_flows"] = runtime_cap
    if args is not None:
        state.args = args
    if state_holder is not None:
        state_holder["state"] = state
    return TestClient(GUI.build_app(state))


class TestHealthSourceContract:
    """The health payload must describe the staged file and effective cap."""

    def test_cli_staged_file_and_cap(self):
        with _client() as client:
            h = client.get("/api/health").json()
        assert h["source"] == "pcap"
        assert h["staged_file"] == PCAP_NAME
        assert h["num_flows"] == 200

    def test_falls_back_to_param_basename(self):
        with _client(staged_file=None) as client:
            assert client.get("/api/health").json()["staged_file"] == PCAP_NAME

    def test_runtime_start_cap_overrides_cli_cap(self):
        with _client(runtime_cap=1000) as client:
            assert client.get("/api/health").json()["num_flows"] == 1000

    def test_zero_flow_cap_is_not_replaced_by_cli_cap(self):
        with _client(runtime_cap=None) as client:
            assert client.get("/api/health").json()["num_flows"] is None

    def test_uploaded_file_keeps_original_name(self):
        with _client(staged_file="uploaded.pcap", param_file="tmpabc.pcap") as client:
            assert client.get("/api/health").json()["staged_file"] == "uploaded.pcap"

    def test_live_source_has_no_staged_file(self):
        with _client(source="live", staged_file=None, param_file=None) as client:
            h = client.get("/api/health").json()
        assert h["source"] == "live"
        assert h["staged_file"] is None

    def test_csv_never_reports_the_staged_pcap(self):
        """A pcap upload must not leak its temp name into the CSV source label."""
        holder = {}
        with _client(source="csv", staged_file=None,
                     param_file="/uploaded/tmpc3fy89nn.pcap",
                     state_holder=holder) as client:
            st = holder["state"]
            st.params.update({
                "csv_file": "/corpus/test_data.csv",
                "pcap_file": "/uploaded/tmpc3fy89nn.pcap",
                "pcap_display": "wire.pcap",
            })
            h = client.get("/api/health").json()
        assert h["source"] == "csv"
        assert h["staged_file"] == "test_data.csv"
        assert "pcap" not in h["staged_file"]

    def test_file_for_source_keeps_both_files_separate(self):
        holder = {}
        with _client(source="pcap", staged_file="wire.pcap",
                     param_file="/uploaded/tmpc3fy89nn.pcap",
                     state_holder=holder):
            st = holder["state"]
            st.params.update({
                "csv_file": "/corpus/test_data.csv",
                "pcap_file": "/uploaded/tmpc3fy89nn.pcap",
                "pcap_display": "wire.pcap",
            })
            st._home_params = {"source": "csv", "file": "/corpus/test_data.csv"}
            assert GUI._file_for_source(st, "csv") == "/corpus/test_data.csv"
            assert GUI._file_for_source(st, "pcap") == "/uploaded/tmpc3fy89nn.pcap"
            assert GUI._file_for_source(st, "live") is None
            assert GUI._pcap_display_name(st, "/uploaded/tmpc3fy89nn.pcap") == "wire.pcap"

    def test_switch_back_to_csv_restores_the_csv_file(self, monkeypatch):
        """The source dropdown must not leave the pcap temp path as the CSV input."""
        state = SimpleNamespace(
            state={"source": "pcap", "staged_file": "wire.pcap", "num_flows": 100},
            params={"source": "pcap", "file": "/uploaded/tmpc3fy89nn.pcap",
                    "csv_file": "/corpus/test_data.csv",
                    "pcap_file": "/uploaded/tmpc3fy89nn.pcap",
                    "pcap_display": "wire.pcap", "num_flows": 100},
            args=SimpleNamespace(source="pcap", model_set="scapy",
                                 _cli_model_set="auto",
                                 category_mapping="/corpus/category_mapping.pkl",
                                 coded_inputs=False),
            model_set="scapy", model=object(), label_mapping={0: "Benign"},
            scaler=None, vocab_sizes={}, cat_cols=[], numeric_cols=[],
            calibrator={"temperature": 1.0}, enricher=None,
            _home_args_source="pcap",
            _home_model_set="scapy", _home_params={}, _thread=None,
        )
        monkeypatch.setattr(GUI.RLF, "load_model_artifacts",
                            lambda a: (object(), {0: "Benign"}, None, {}, [], []))
        monkeypatch.setattr(GUI.RLF, "load_calibrator", lambda: {"temperature": 1.0})
        monkeypatch.setattr(GUI.RLF, "make_enricher", lambda a: None)
        with TestClient(GUI.build_app(state)) as client:
            resp = client.post("/api/switch_source?source=csv&num_flows=100")
        assert resp.status_code == 200, resp.text
        assert state.params["file"] == "/corpus/test_data.csv"
        assert state.state["staged_file"] == "test_data.csv"
        assert state._home_params["file"] == "/corpus/test_data.csv"

    def test_health_reports_selected_flow_model_without_kg(self):
        args = SimpleNamespace(flow_model="node", dual_write=False)
        with _client(args=args) as client:
            h = client.get("/api/health").json()
        assert h["flow_model"] == "node"

    def test_health_reports_per_class_calibration(self):
        classes = [f"c{i}" for i in range(13)]
        cal = {"temperature": 0.75, "temperatures": [0.5] * 13,
               "temperature_classes": classes}
        with _client(calibrator=cal,
                     label_mapping={i: c for i, c in enumerate(classes)}) as client:
            h = client.get("/api/health").json()
        assert h["calibration_kind"] == "per-class"
        assert h["calibrated_temperatures"] == [0.5] * 13
        assert h["calibration_classes"] == classes

    def test_health_reports_scalar_calibration(self):
        with _client() as client:
            h = client.get("/api/health").json()
        assert h["calibration_kind"] == "scalar"
        assert h["calibrated_temperatures"] == []

    def test_health_reports_window_calibration_and_gate(self):
        classes = [f"c{i}" for i in range(13)]
        cal = {"temperature": 0.5, "temperatures": [0.6] * 13,
               "temperature_classes": classes}
        mirror = SimpleNamespace(_calibrator=cal, n_class=13)
        arbiter = SimpleNamespace(mirror_threshold=0.95,
                                  trusted={"OS Scan", "Host Discovery"})
        with _client(mirror_model=mirror, arbiter=arbiter) as client:
            h = client.get("/api/health").json()
        assert h["window_calibration_kind"] == "per-class"
        assert h["window_calibrated_temperatures"] == [0.6] * 13
        assert h["window_calibration_classes"] == classes
        assert h["mirror_threshold"] == 0.95
        assert h["trusted_classes"] == ["Host Discovery", "OS Scan"]

    def test_health_without_window_layer(self):
        with _client() as client:
            h = client.get("/api/health").json()
        assert h["window_calibration_kind"] is None
        assert h["window_calibrated_temperatures"] == []
        assert h["mirror_threshold"] is None
        assert h["trusted_classes"] == []


class TestStagedPcapRerun:
    """The Run button reruns the staged file; Play still uses /api/start."""

    def test_reruns_server_held_file_without_touching_home_source(self, tmp_path):
        pcap = tmp_path / "uploaded.pcap"
        pcap.write_bytes(b"\xd4\xc3\xb2\xa1")
        calls = []
        holder = {}

        def fake_start():
            calls.append(True)
            return True

        with _client(staged_file="my-capture.pcap", param_file=str(pcap),
                     start=fake_start, state_holder=holder) as client:
            resp = client.post("/api/run_staged_pcap?num_flows=37")

        assert resp.status_code == 200
        assert resp.json() == {"started": True, "file": "my-capture.pcap"}
        assert calls == [True]
        st = holder["state"]
        assert st.state["source"] == "pcap"       # no home-source restore
        assert st.params["source"] == "pcap"
        assert st.state["num_flows"] == 37
        assert st.params["num_flows"] == 37

    def test_rejects_when_no_pcap_is_staged(self):
        with _client(source="live", staged_file=None, param_file=None) as client:
            resp = client.post("/api/run_staged_pcap?num_flows=10")
        assert resp.status_code == 400
        assert resp.json()["started"] is False
        assert "No pcap" in resp.json()["error"]


@pytest.fixture(scope="module")
def page():
    sync_api = pytest.importorskip("playwright.sync_api")
    playwright = sync_api.sync_playwright().start()
    try:
        browser = playwright.chromium.launch(headless=True)
    except Exception as exc:  # pragma: no cover - environment-dependent
        playwright.stop()
        pytest.skip(f"headless Chromium unavailable: {exc}")
    try:
        yield browser.new_page()
    finally:
        browser.close()
        playwright.stop()


def _serve(page, html, *, dashboard=False, calls=None, health=None,
           reset_error=None):
    def handler(route):
        url = route.request.url
        if calls is not None:
            calls.append(url)
        if "/api/health" in url:
            route.fulfill(json=health or HEALTH)
        elif "/api/start" in url:
            route.fulfill(json={"started": True})
        elif "/api/run_staged_pcap" in url:
            route.fulfill(json={"started": True, "file": PCAP_NAME})
        elif "/api/run_pcap" in url:
            if "stage_only=1" in url:
                m = re.search(r'filename="([^"]+)"', route.request.post_data or '')
                route.fulfill(json={"ok": True,
                                    "staged": m.group(1) if m else "selected.pcap",
                                    "source": "pcap", "model_set": "scapy"})
            else:
                route.fulfill(json={"started": True})
        elif "/api/reset_stats" in url:
            if reset_error:
                route.fulfill(status=500, json={"error": reset_error})
            else:
                route.fulfill(json={"ok": True, "stats": {
                    "num_classified": 0, "num_attacks": 0,
                    "num_confident_attacks": 0, "num_benign": 0,
                    "packets": 0, "open_flows": 0, "last_flow_at": 0,
                    "running": True,
                }})
        elif "/api/state" in url:
            route.fulfill(json={"running": True, "error": None})
        elif "/static-core/core.js" in url:
            route.fulfill(body=CORE_JS.read_text(),
                          content_type="application/javascript")
        elif "/static/js/dashboard.js" in url:
            route.fulfill(body=DASHBOARD_JS.read_text(),
                          content_type="application/javascript")
        elif "/static/vendor/alpine.min.js" in url and dashboard:
            # Minimal shim running the same socDashboard() factory + init() the
            # real vendored build runs from x-data/x-init.
            route.fulfill(body=(
                "window.Alpine={data:(n,f)=>f(),start:()=>{"
                "const r=document.querySelector('[x-data]');"
                "if(r){window._dash=socDashboard();window._dash.init();}}};"
                "document.addEventListener('DOMContentLoaded',"
                "()=>window.Alpine.start());"
            ), content_type="application/javascript")
        elif url.rstrip("/").endswith("aci.test") or url.endswith("/index.html"):
            route.fulfill(body=html.read_text(), content_type="text/html")
        else:
            route.abort()

    page.route("**/*", handler)
    page.goto("http://aci.test/")
    page.wait_for_function(
        "document.getElementById('modelinfo').textContent.includes('source pcap')",
        timeout=10000,
    )


@pytest.mark.slow
class TestClearStats:
    """Clear zeroes the authoritative counters without stopping playback."""

    @staticmethod
    def _seed_stats(page, n):
        page.evaluate("""n => {
            const s = window._dash._state;
            s.num_classified = n;
            s.num_attacks = n;
            s.num_confident_attacks = n;
            s.num_benign = n;
            s.packets = n;
            s.open_flows = n;
            window._dash.renderStats();
        }""", n)

    def test_clear_posts_reset_and_zeroes_tiles(self, page):
        calls = []
        _serve(page, HTMX_HTML, dashboard=True, calls=calls)
        self._seed_stats(page, 41)
        assert page.locator("#sTotal").inner_text() == "41"
        assert page.locator("#sAtk").inner_text() == "41"

        page.locator("#btnClear").click()

        page.wait_for_function(
            "() => document.getElementById('sTotal').textContent === '0' && "
            "document.getElementById('sAtk').textContent === '0'",
            timeout=5000,
        )
        assert any("/api/reset_stats" in c for c in calls)
        assert not any("/api/start" in c or "/api/stop" in c for c in calls)
        assert page.locator("#feedCount").inner_text() == "0 flows"

    def test_failed_reset_restores_tiles(self, page):
        _serve(page, HTMX_HTML, dashboard=True, reset_error="server refused")
        self._seed_stats(page, 7)
        assert page.locator("#sTotal").inner_text() == "7"

        with page.expect_event("dialog") as dialog_info:
            page.locator("#btnClear").click()
        dialog_info.value.accept()

        assert "Could not reset stats" in dialog_info.value.message
        assert page.locator("#sTotal").inner_text() == "7"
        assert page.locator("#sAtk").inner_text() == "7"


@pytest.mark.slow
class TestFrontendSourceDisplay:
    """The console must show the staged file and mirror the flow cap."""

    def test_staged_source_display(self, page):
        _serve(page, HTMX_HTML, dashboard=True)
        info = page.locator("#modelinfo").inner_text()
        assert f"source pcap [{PCAP_NAME}]" in info
        assert page.locator("#numFlows").input_value() == "200"

    def test_run_button_for_staged_pcap(self, page):
        calls = []
        _serve(page, HTMX_HTML, dashboard=True, calls=calls)
        run = page.locator("#btnPcapRun")
        assert run.is_visible()
        assert run.inner_text() == f"Run {PCAP_NAME}"
        # The picker must stay available so a different file can be chosen.
        assert page.locator("#btnPcap").inner_text() == "PCAP"
        run.click()
        assert any("/api/run_staged_pcap?num_flows=200" in c for c in calls)
        assert not any("/api/start" in c for c in calls)
        assert not any("/api/run_pcap" in c for c in calls)

    def test_pcap_picker_remains_after_staged_run(self, page):
        calls = []
        _serve(page, HTMX_HTML, dashboard=True, calls=calls)
        run = page.locator("#btnPcapRun")
        assert run.is_visible()
        before = len(calls)
        run.click()
        # The staged handler hides the Run button after its await resolves.
        page.wait_for_function(
            "() => getComputedStyle(document.getElementById('btnPcapRun')).display === 'none'",
            timeout=5000,
        )
        assert any("/api/run_staged_pcap" in c for c in calls[before:])
        assert not any("/api/start" in c for c in calls[before:])

        # The picker stays usable after the run so a different file can be chosen.
        picker = page.locator("#btnPcap")
        assert picker.is_visible()
        assert picker.inner_text() == "PCAP"

    def test_selecting_new_file_shows_its_own_run_button(self, page, tmp_path):
        pcap = tmp_path / "another.pcap"
        pcap.write_bytes(b"\xd4\xc3\xb2\xa1")
        _serve(page, HTMX_HTML, dashboard=True)
        run = page.locator("#btnPcapRun")
        # A stale CLI-staged Run button must not swallow the picker click.
        assert run.is_visible()
        with page.expect_file_chooser() as chooser:
            page.locator("#btnPcap").click()
        chooser.value.set_files(str(pcap))
        assert run.is_visible()
        assert run.inner_text() == "Run another.pcap"
        assert page.locator("#btnPcap").inner_text() == "PCAP"

    def test_selecting_file_stages_it_and_switches_source(self, page, tmp_path):
        """Picking a pcap switches csv/tshark -> pcap/scapy before Run is pressed."""
        pcap = tmp_path / "wire.pcap"
        pcap.write_bytes(b"\xd4\xc3\xb2\xa1")
        calls = []
        _serve(page, HTMX_HTML, dashboard=True, calls=calls,
               health=dict(HEALTH, staged_file="wire.pcap"))
        with page.expect_file_chooser() as chooser:
            page.locator("#btnPcap").click()
        chooser.value.set_files(str(pcap))
        page.wait_for_function(
            "() => window._dash._pcapFile === null && "
            "window._dash._stagedPcap === 'wire.pcap'",
            timeout=5000,
        )
        assert any("/api/run_pcap?stage_only=1" in c for c in calls)
        assert not any("/api/start" in c for c in calls)
        assert page.locator("#srcSelect").input_value() == "pcap"
        assert page.locator("#btnPcapRun").inner_text() == "Run wire.pcap"

        # Run reuses the staged bytes; it must not re-upload the file.
        before = len(calls)
        page.locator("#btnPcapRun").click()
        page.wait_for_function(
            "() => getComputedStyle(document.getElementById('btnPcapRun')).display === 'none'",
            timeout=5000,
        )
        assert any("/api/run_staged_pcap" in c for c in calls[before:])
        assert not any("/api/run_pcap" in c for c in calls[before:])

    def test_keeps_manual_flow_count_on_next_poll(self, page):
        _serve(page, HTMX_HTML, dashboard=True)
        nf = page.locator("#numFlows")
        assert nf.input_value() == "200"
        nf.fill("37")
        page.evaluate("window._dash.health()")
        assert nf.input_value() == "37"

    def test_applies_new_cap_when_source_changes(self, page):
        health_payload = dict(WINDOW_HEALTH, staged_file="other.pcap", num_flows=9)

        def handler(route):
            if "/api/health" in route.request.url:
                route.fulfill(json=health_payload)
            else:
                route.abort()

        # Reuse _serve then override the health response on a second poll.
        _serve(page, HTMX_HTML, dashboard=True)
        page.unroute("**/*")
        page.route("**/*", handler)
        page.locator("#numFlows").fill("37")
        page.evaluate("window._dash.health()")
        assert page.locator("#numFlows").input_value() == "9"


@pytest.mark.slow
class TestPerClassDisplay:
    """The header must not claim one T was used for every class."""

    def test_shows_per_class_marker(self, page):
        _serve(page, HTMX_HTML, dashboard=True, health=PER_CLASS_HEALTH)
        info = page.locator("#modelinfo")
        assert "T=per-class" in info.inner_text()
        assert "Port Scan: 0.75" in (info.get_attribute("title") or "")


@pytest.mark.slow
class TestWindowCalibrationDisplay:
    """The sequence-model fit and L2 gate are distinct from the per-flow fit."""

    def test_shows_window_calibration_and_gate(self, page):
        _serve(page, HTMX_HTML, dashboard=True, health=WINDOW_HEALTH)
        info = page.locator("#modelinfo")
        title = info.get_attribute("title") or ""
        assert "window T=per-class" in info.inner_text()
        assert "Window temperatures:" in title
        assert "L2 override: trusted Host Discovery, OS Scan at conf>=0.95" in title
