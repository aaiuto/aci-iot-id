"""GUI server/console state-machine invariants: one snapshot shape, a run
generation that blocks stale workers, Start/Stop resets, and rollback of
optimistic UI after failed requests.
"""

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import gui.server as GUI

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
    "model": "tshark: 10 classes", "model_set": "tshark", "calibration": None,
    "playback_speed": None, "rag": False, "kg": False,
}


class _FakeStop:
    def __init__(self):
        self._set = False

    def set(self):
        self._set = True

    def clear(self):
        self._set = False

    def is_set(self):
        return self._set


class _CoreApp:
    """Binds the production App state-machine methods onto a stub so assertions
    run shipped code without model files or an event loop."""

    _CORE_METHODS = ("stats", "_snapshot", "_owns_run", "start", "stop",
                     "pause", "resume", "_publish", "_push_snapshot",
                     "reset_stats", "_tally")

    def __init__(self):
        self.state = {
            "running": False, "num_classified": 0, "num_attacks": 0,
            "num_confident_attacks": 0, "num_benign": 0, "packets": 0,
            "open_flows": 0, "error": None, "status": "stale status",
            "num_flows": None,
        }
        self.params = {"source": "csv"}
        self.clients = set()
        self._stop = _FakeStop()
        self._user_stopped = False
        self._paused = False
        self._run_gen = 1
        self._stats_lock = threading.RLock()
        self._ring = []
        self.kg_graph = None
        self._tls = threading.local()
        self._tls.gen = 1
        self._session_errs = 7
        self._thread = None
        self._flood_gate = None
        self._windower = None
        self._group_kg_cache = {}
        self._group_rag_seen = set()
        self._routing_v2 = True
        self.broadcasts = []
        self._worker_gens = []
        for name in self._CORE_METHODS:
            setattr(self, name, getattr(GUI.App, name).__get__(self, _CoreApp))

    def _set(self, key, val):
        self.state[key] = val

    def broadcast(self, msg):
        self.broadcasts.append(msg)
        return msg

    def push_async(self, coro):
        # No event loop in these tests; dispose the coroutine instead of leaking.
        try:
            coro.close()
        except Exception:
            pass

    def _worker(self):
        gen = self._run_gen
        self._tls.gen = gen
        self._worker_gens.append(gen)
        while not self._stop.is_set():
            time.sleep(0.005)

    def finish(self):
        self.stop()
        if self._thread is not None:
            self._thread.join(timeout=3)


class TestCanonicalSnapshot:
    def test_snapshot_carries_all_derived_fields(self):
        app = _CoreApp()
        snap = app._snapshot(_chunk_start=42)
        for key in ("running", "paused", "routing_v2", "clients", "num_flows",
                    "num_classified", "_chunk_start"):
            assert key in snap, f"snapshot missing {key!r}"
        assert snap["_chunk_start"] == 42
        assert snap["clients"] == 0
        assert snap["routing_v2"] is True

    def test_running_is_effective_immediately_after_stop(self):
        app = _CoreApp()
        app.state["running"] = True
        app._user_stopped = False
        assert app._snapshot()["running"] is True
        app._user_stopped = True
        assert app._snapshot()["running"] is False

    def test_paused_flag_is_in_snapshot(self):
        app = _CoreApp()
        app._paused = True
        assert app._snapshot()["paused"] is True


class TestResetStats:
    """Clear zeroes authoritative counters without stopping the run."""

    COUNTERS = ("num_classified", "num_attacks", "num_confident_attacks",
                "num_benign", "packets", "open_flows")

    def test_reset_zeroes_counters_and_replay_ring(self):
        app = _CoreApp()
        for key in self.COUNTERS:
            app.state[key] = 7
        app.state.update({"running": True, "source": "pcap", "last_flow_at": 123})
        app._ring = [{"class": "SYN Flood"}]

        app.reset_stats()

        for key in self.COUNTERS:
            assert app.state[key] == 0, key
        assert app.state["last_flow_at"] == 0
        assert app._ring == []
        # Clear is not Stop: playback and source survive.
        assert app.state["running"] is True
        assert app.state["source"] == "pcap"

    def test_next_flow_counts_from_zero(self):
        app = _CoreApp()
        for key in self.COUNTERS:
            app.state[key] = 99
        app.reset_stats()
        app._tally({"class": "SYN Flood", "conf": 0.9,
                    "is_attack": True, "is_confident_attack": True,
                    "ts": 42.0})

        assert app.state["num_classified"] == 1
        assert app.state["num_attacks"] == 1
        assert app.state["num_confident_attacks"] == 1
        assert app.state["num_benign"] == 0
        assert app.state["last_flow_at"] == 42.0

    def test_endpoint_resets_and_broadcasts_snapshot(self):
        client, state = _fake_client()
        for key in self.COUNTERS:
            state.state[key] = 5
        state.state.update({"running": True, "source": "csv", "last_flow_at": 99})
        state._stats_lock = threading.RLock()
        state._ring = [{"class": "old"}]
        state.clients = set()
        state._routing_v2 = True
        state._user_stopped = False
        state.reset_stats = GUI.App.reset_stats.__get__(state, SimpleNamespace)
        state._snapshot = GUI.App._snapshot.__get__(state, SimpleNamespace)
        state.stats = GUI.App.stats.__get__(state, SimpleNamespace)
        state.broadcasts = []
        state.broadcast = (lambda msg: state.broadcasts.append(msg)
                           or SimpleNamespace(close=lambda: None))
        state.push_async = lambda coro: coro.close()

        with client:
            resp = client.post("/api/reset_stats")
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        for key in self.COUNTERS:
            assert body["stats"][key] == 0, key
        assert body["stats"]["running"] is True
        assert all(app_msg["type"] == "snapshot" for app_msg in state.broadcasts)
        assert state.broadcasts[0]["data"]["num_classified"] == 0


class TestRunGeneration:
    def test_owns_run_tracks_generation(self):
        app = _CoreApp()
        assert app._owns_run() is True
        app._run_gen += 1
        assert app._owns_run() is False
        app._tls.gen = app._run_gen
        assert app._owns_run() is True

    def test_stale_worker_publish_is_a_noop(self):
        app = _CoreApp()
        before = dict(app.state)
        app._tls.gen = app._run_gen - 1  # superseded worker
        app._publish({"class": "SYN Flood", "conf": 0.99})
        assert app.state == before, "stale worker mutated the new run's counters"
        assert app.broadcasts == []

    def test_stale_worker_snapshot_push_is_a_noop(self):
        app = _CoreApp()
        app._tls.gen = app._run_gen - 1
        app._push_snapshot()
        assert app.broadcasts == []

    def test_worker_tags_itself_with_current_generation(self):
        app = _CoreApp()
        try:
            assert app.start() is True
            # start() bumps the generation before spawning the worker.
            assert app._run_gen == 2
            assert app._worker_gens == [2]
            # _tls is thread-local, so the main thread keeps its original gen.
            assert app._tls.gen == 1
        finally:
            app.finish()


class TestLifecycleReset:
    def test_start_resets_flags_generation_and_buffers(self):
        app = _CoreApp()
        app._paused = True
        app._session_errs = 7
        app.state["error"] = "old error"
        app.state["num_classified"] = 99
        try:
            assert app.start() is True
            assert app._run_gen == 2
            assert app._paused is False
            assert app._session_errs == 0
            assert app.state["error"] is None
            assert app.state["status"] == ""
            assert app.state["num_classified"] == 0
            assert app.state["running"] is True
        finally:
            app.finish()

    def test_restart_bumps_generation_again(self):
        app = _CoreApp()
        try:
            assert app.start() is True
            assert app.start() is True
            assert app._run_gen == 3
            assert app._worker_gens == [2, 3]
        finally:
            app.finish()

    def test_stop_clears_paused_and_marks_not_running(self):
        app = _CoreApp()
        try:
            app.start()
            app.pause()
            assert app._paused is True
            app.stop()
            assert app._paused is False
            assert app._snapshot()["running"] is False
            assert app._snapshot()["paused"] is False
        finally:
            app.finish()

    def test_pause_resume_broadcast_full_snapshot(self):
        app = _CoreApp()
        app.pause()
        app.resume()
        assert [m["type"] for m in app.broadcasts] == ["snapshot", "snapshot"]
        for msg in app.broadcasts:
            assert "num_classified" in msg["data"]


def _fake_client(**overrides):
    state = SimpleNamespace(
        state={"source": "csv", "staged_file": None, "num_flows": 20,
               "running": False},
        params={"source": "csv", "file": None, "num_flows": 20},
        args=SimpleNamespace(source="csv", model_set="tshark", rag=True,
                             kg=True),
        model_set="tshark", model=object(), label_mapping={0: "Benign"},
        scaler=None, vocab_sizes={}, cat_cols=[], numeric_cols=[],
        calibrator={"temperature": 1.0}, enricher=None,
        _home_args_source="csv", _home_model_set="tshark",
        _home_params={"source": "csv", "file": None},
        _thread=None, _paused=False,
        start=lambda: True, stop=lambda: None,
    )
    state.__dict__.update(overrides)
    return TestClient(GUI.build_app(state)), state


class TestApiGuards:
    def test_switch_source_while_worker_alive_returns_409(self):
        alive = SimpleNamespace(is_alive=lambda: True)
        client, _ = _fake_client(_thread=alive)
        with client:
            resp = client.post("/api/switch_source?source=live&num_flows=10")
        assert resp.status_code == 409
        assert "Stop the current run" in resp.json()["error"]

    def test_rejected_upload_preserves_previously_staged_pcap(self):
        # Rejected uploads must not sweep away a previously staged pcap.
        updir = GUI.STATIC_DIR.parent / "uploaded"
        updir.mkdir(exist_ok=True)
        sentinel = updir / "sentinel-staged.pcap"
        sentinel.write_bytes(b"\xd4\xc3\xb2\xa1")
        try:
            client, _ = _fake_client()
            with client:
                resp = client.post(
                    "/api/run_pcap?num_flows=10",
                    files={"file": ("bad.pcap", b"this is not a pcap", "application/octet-stream")},
                )
            assert resp.status_code == 400
            assert "bad magic" in resp.json()["error"]
            assert sentinel.is_file(), "rejected upload deleted the staged pcap"
        finally:
            sentinel.unlink(missing_ok=True)

    def test_unsupported_extension_is_rejected_before_any_write(self):
        client, _ = _fake_client()
        with client:
            resp = client.post(
                "/api/run_pcap",
                files={"file": ("notes.txt", b"\xd4\xc3\xb2\xa1", "text/plain")},
            )
        assert resp.status_code == 400
        assert "unsupported file" in resp.json()["error"]

    def test_start_returns_503_when_worker_will_not_die(self):
        # Surface a failed join/start rather than reporting a phantom start.
        client, state = _fake_client()
        state.start = lambda: False
        with client:
            resp = client.post("/api/start?num_flows=10")
        assert resp.status_code == 503
        assert resp.json()["started"] is False


class TestKgVerdictParity:
    """KG flow records must carry the arbiter's final verdict, not the raw
    per-flow one, so a window override that turns a cohort red is not recorded
    as Benign in the graph."""

    def test_kg_flow_records_prefer_final_class_and_conf(self):
        import run_live_flows as RLF
        recs = RLF._kg_flow_records([{
            "src_ip": "10.0.0.1", "dst_ip": "10.0.0.2",
            "src_port": 1234, "dst_port": 443,
            "class": "Benign", "conf": 0.2,
            "final_class": "SYN Flood", "final_conf": 0.99,
        }])
        assert len(recs) == 1
        assert recs[0]["label"] == "SYN Flood"
        assert recs[0]["confidence"] == 0.99

    def test_kg_flow_records_fall_back_to_per_flow(self):
        import run_live_flows as RLF
        recs = RLF._kg_flow_records([{
            "src_ip": "10.0.0.1", "dst_ip": "10.0.0.2",
            "class": "Port Scan", "conf": 0.8,
        }])
        assert recs[0]["label"] == "Port Scan"
        assert recs[0]["confidence"] == 0.8


class TestPureNormalizers:
    def test_normalize_cap(self):
        assert GUI._normalize_cap(0) is None
        assert GUI._normalize_cap(-5) is None
        assert GUI._normalize_cap(None) is None
        assert GUI._normalize_cap(37) == 37

    def test_runtime_flags_respect_cli_optouts(self):
        args = SimpleNamespace(rag=False, kg=False)
        assert GUI._runtime_flags(args) == {
            "rag": False, "kg": False,
            # Source/model reloads must keep the selected flow model too.
            "flow_model": "relationship", "dual_write": None,
        }
        # Missing attrs default to enabled (backwards compatible).
        flags = GUI._runtime_flags(SimpleNamespace())
        assert flags["rag"] is True
        assert flags["flow_model"] == "relationship"
        assert flags["dual_write"] is None
        assert GUI._runtime_flags(
            SimpleNamespace(flow_model="node", dual_write=False))["flow_model"] == "node"
        assert GUI._runtime_flags(
            SimpleNamespace(flow_model="node", dual_write=False))["dual_write"] is False


# Frontend: optimistic UI must roll back when the server refuses a run.
WS_SHIM = """
class FakeWS {
  constructor(){ this.readyState = 1; window.__ws = this; }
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
    page.on("dialog", lambda d: d.accept())
    outcomes = {"start": {"status": 200, "body": {"started": True}},
                "staged": {"status": 200, "body": {"started": True, "file": "cap.pcap"}}}

    def handler(route):
        url = route.request.url
        if "/api/health" in url:
            route.fulfill(json=HEALTH)
        elif "/api/state" in url:
            route.fulfill(json={"running": False, "error": None})
        elif "/api/situation" in url:
            route.fulfill(json={"enabled": False})
        elif "/api/start" in url:
            o = outcomes["start"]
            route.fulfill(status=o["status"], json=o["body"])
        elif "/api/run_staged_pcap" in url:
            o = outcomes["staged"]
            route.fulfill(status=o["status"], json=o["body"])
        elif "/static-core/core.js" in url:
            route.fulfill(body=CORE_JS.read_text(), content_type="application/javascript")
        elif "/static/js/dashboard.js" in url:
            route.fulfill(body=DASH_JS.read_text(), content_type="application/javascript")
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
    yield page, is_htmx, outcomes
    page.close()


def start_state(page, is_htmx):
    if is_htmx:
        return page.evaluate("() => ({running: window._dash._state.running, disabled: document.getElementById('btnStart').disabled, label: document.getElementById('btnStart').textContent.trim()})")
    return page.evaluate("() => ({running: state.running, disabled: document.getElementById('btnStart').disabled, label: document.getElementById('btnStart').textContent.trim()})")


@pytest.mark.slow
class TestFailedRequestRollback:
    def test_failed_start_restores_button_and_running_state(self, dash):
        page, is_htmx, outcomes = dash
        outcomes["start"] = {"status": 503,
                             "body": {"started": False, "error": "Previous run is still stopping"}}
        before = start_state(page, is_htmx)
        page.evaluate("() => document.getElementById('btnStart').onclick()")
        page.wait_for_function(
            "() => document.getElementById('btnStart').textContent.trim() !== 'Starting…'",
            timeout=5000,
        )
        after = start_state(page, is_htmx)
        assert after == before, "failed Start left optimistic UI in place"
        assert after["disabled"] is False
        assert after["running"] is before["running"]

    def test_failed_staged_run_keeps_run_button_retryable(self, dash):
        page, is_htmx, outcomes = dash
        outcomes["staged"] = {"status": 503,
                              "body": {"started": False, "error": "Staged file gone"}}
        # Seed a staged Run button through a health payload like the real UI.
        staged_health = dict(HEALTH, source="pcap", staged_file="cap.pcap")
        page.unroute("**/*")
        def handler(route):
            url = route.request.url
            if "/api/health" in url:
                route.fulfill(json=staged_health)
            elif "/api/run_staged_pcap" in url:
                route.fulfill(status=503, json=outcomes["staged"]["body"])
            elif "/static-core/core.js" in url:
                route.fulfill(body=CORE_JS.read_text(), content_type="application/javascript")
            elif "/static/js/dashboard.js" in url:
                route.fulfill(body=DASH_JS.read_text(), content_type="application/javascript")
            elif "/static/vendor/alpine.min.js" in url and is_htmx:
                route.fulfill(body=(
                    "window.Alpine={data:(n,f)=>f(),start:()=>{"
                    "const r=document.querySelector('[x-data]');"
                    "if(r){window._dash=socDashboard();window._dash.init();}}};"
                    "document.addEventListener('DOMContentLoaded',()=>window.Alpine.start());"
                ), content_type="application/javascript")
            elif url.rstrip("/").endswith("aci.test") or url.endswith("/index.html"):
                route.fulfill(body=FRONTENDS["htmx"][0].read_text(),
                              content_type="text/html")
            else:
                route.abort()
        page.route("**/*", handler)
        page.reload()
        page.wait_for_timeout(100)
        run = page.locator("#btnPcapRun")
        before = run.inner_text()
        run.click()
        page.wait_for_function(
            "() => document.getElementById('btnPcapRun').textContent.trim() !== 'Starting…'",
            timeout=5000,
        )
        assert run.is_visible(), "failed staged run hid the Run button (no retry)"
        assert run.inner_text() == before
        assert run.is_enabled()


@pytest.mark.slow
class TestDisplayStateParity:
    def snapshot(self, page, **data):
        page.evaluate(
            "data => window.__ws.onmessage({data: JSON.stringify({type:'snapshot', data})})",
            data,
        )

    def test_paused_row_hidden_for_stopped_snapshot(self, dash):
        page, _is_htmx, _ = dash
        self.snapshot(page, running=False, paused=True)
        row = page.evaluate(
            "() => getComputedStyle(document.getElementById('pausedRow')).display !== 'none'")
        assert row is False, "stale paused snapshot painted PAUSED over a dead feed"

    def test_feed_badge_reports_authoritative_count(self, dash):
        page, is_htmx, _ = dash
        self.snapshot(page, running=False, num_classified=42, num_attacks=3,
                      num_confident_attacks=2, num_benign=39)
        badge = page.locator("#feedCount").inner_text()
        assert badge == "42 flows"
        # Filtering changes visible cards, never the authoritative count.
        if is_htmx:
            page.evaluate("() => { window._dash._feedFilter = 'attack'; window._dash.reapplyFilters(); }")
        else:
            page.evaluate("() => { feedFilter = 'attack'; reapplyFilters(); }")
        assert page.locator("#feedCount").inner_text() == "42 flows"
