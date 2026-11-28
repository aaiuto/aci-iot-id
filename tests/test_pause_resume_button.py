"""The console drives one Pause/Resume button from authoritative state.paused
snapshots; label, style and POST target must stay in sync."""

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

# FakeWS is exposed so tests can replay server snapshots.
WS_SHIM = """
class FakeWS {
  constructor(){ this.readyState = 1; window.__ws = this; }
  send(){} close(){ this.readyState = 3; }
  addEventListener(){} removeEventListener(){}
}
window.WebSocket = FakeWS;
"""

BUTTON = """() => {
  const b = document.getElementById('btnPauseResume');
  const row = document.getElementById('pausedRow');
  return {
    text: (b?.textContent || '').trim(),
    title: b?.getAttribute('title') || '',
    visible: b ? getComputedStyle(b).display !== 'none' : false,
    disabled: !!b?.disabled,
    pauseClass: !!b?.classList.contains('pause'),
    resumeClass: !!b?.classList.contains('resume'),
    pausedRow: row ? getComputedStyle(row).display !== 'none' : false,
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
    calls = []

    def handler(route):
        url = route.request.url
        if "/api/health" in url:
            route.fulfill(json=HEALTH)
        elif "/api/state" in url:
            route.fulfill(json={"running": False, "error": None})
        elif "/api/situation" in url:
            route.fulfill(json={"enabled": False})
        elif "/api/pause" in url or "/api/resume" in url:
            calls.append(url.rstrip("/").rsplit("/", 1)[-1])
            route.fulfill(json={"ok": True})
        elif "/api/start" in url:
            calls.append("start")
            route.fulfill(json={"started": True})
        elif "/api/stop" in url:
            calls.append("stop")
            route.fulfill(json={"stopped": True})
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
    yield page, calls
    page.close()


def snapshot(page, **data):
    page.evaluate(
        "data => window.__ws.onmessage({data: JSON.stringify({type:'snapshot', data})})",
        data,
    )
    return page.evaluate(BUTTON)


class TestPauseResumeButton:
    def test_hidden_and_disabled_when_not_running(self, dash):
        page, _calls = dash
        b = page.evaluate(BUTTON)
        assert b["text"] == "Pause"
        assert b["disabled"] is True
        assert b["visible"] is False

    def test_running_snapshot_shows_pause_and_click_pauses(self, dash):
        page, calls = dash
        b = snapshot(page, running=True, paused=False)
        assert b["text"] == "Pause"
        assert b["visible"] is True and b["disabled"] is False
        assert b["pauseClass"] is True and b["resumeClass"] is False
        assert b["pausedRow"] is False
        assert b["title"] == "Pause flow playback"

        page.click("#btnPauseResume")
        b = page.evaluate(BUTTON)
        assert calls == ["pause"]
        assert b["text"] == "Resume"
        assert b["title"] == "Resume flow playback"
        assert b["pauseClass"] is False and b["resumeClass"] is True
        assert b["pausedRow"] is True
        assert b["disabled"] is False  # running, just paused

    def test_paused_snapshot_shows_resume_and_click_resumes(self, dash):
        page, calls = dash
        b = snapshot(page, running=True, paused=True)
        assert b["text"] == "Resume"
        assert b["visible"] is True and b["disabled"] is False
        assert b["resumeClass"] is True and b["pausedRow"] is True

        page.click("#btnPauseResume")
        b = page.evaluate(BUTTON)
        assert calls == ["resume"]
        assert b["text"] == "Pause"
        assert b["pauseClass"] is True and b["resumeClass"] is False
        assert b["pausedRow"] is False

    def test_reconnect_snapshot_resets_label(self, dash):
        page, _calls = dash
        snapshot(page, running=True, paused=True)
        assert page.evaluate(BUTTON)["text"] == "Resume"
        b = snapshot(page, running=True, paused=False)
        assert b["text"] == "Pause"  # no stale optimistic state after reconnect

    def test_start_resets_paused_state(self, dash):
        page, _calls = dash
        snapshot(page, running=True, paused=True)
        # Start is disabled while running, but a restart still clears the pause flag.
        page.evaluate("() => document.getElementById('btnStart').onclick()")
        b = page.evaluate(BUTTON)
        assert b["text"] == "Pause"
        assert b["resumeClass"] is False

    def test_stop_hides_button_and_clears_paused_state(self, dash):
        page, _calls = dash
        snapshot(page, running=True, paused=True)
        page.click("#btnStop")
        b = page.evaluate(BUTTON)
        assert b["visible"] is False and b["disabled"] is True
        assert b["text"] == "Pause"
        # A stale paused snapshot for the old run must not resurrect "Resume".
        b = snapshot(page, running=True, paused=False)
        assert b["text"] == "Pause"
