"""Grouping/sorting are views over the page-load layout; disabling them must restore that exact layout.

Drives the real HTML + JS in headless Chromium, skipping if no browser is available.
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

# Distinct src/dst per flow so tuple text identifies a card. The routing-v2
# dst-cohort group is a different axis from the manual chips and must survive toggles.
FLOWS = []
for _i in range(1, 9):
    _cls = ["Benign", "Port Scan", "SYN Flood", "Benign"][_i % 4]
    _rec = {
        "_id": f"f{_i}", "class": _cls, "is_attack": _cls != "Benign",
        "conf": 0.9, "ts": 1700000000 + _i,
        "src_ip": f"10.0.0.{_i}", "dst_ip": f"10.1.0.{_i % 3 + 1}",
        "src_port": 1000 + _i, "dst_port": 2000 + _i, "proto": "TCP",
    }
    if _i in (2, 5, 7):
        _rec["group"] = {"key": f"dst:10.1.0.{_i % 3 + 1}",
                         "dst": f"10.1.0.{_i % 3 + 1}", "label": _cls,
                         "conf": 0.9, "trusted": True}
    FLOWS.append(_rec)

# `v2` is derived from the "dst:" data key the console uses for cohort groups
# (only the HTMX markup adds .grp-verdict).
SNAPSHOT = """() => {
  const feed = document.querySelector('#feed');
  const cards = el => Array.from(el.querySelectorAll('.card')).map(c => ({
    tuple: c.querySelector('.tuple')?.textContent || '',
    cls: c.querySelector('.cls')?.textContent?.trim() || '',
    tag: c.querySelector('.tag')?.textContent?.trim() || '',
    ts: +(c.querySelector('.ts')?.dataset.ts || 0),
    display: c.style.display || '',
  }));
  const detail = el => ({
    tuple: el.querySelector('.tuple')?.textContent || '',
    cls: el.querySelector('.cls')?.textContent?.trim() || '',
    tag: el.querySelector('.tag')?.textContent?.trim() || '',
    ts: +(el.querySelector('.ts')?.dataset.ts || 0),
    display: el.style.display || '',
  });
  return Array.from(feed.children)
    .filter(el => el.classList.contains('card') || el.classList.contains('src-group'))
    .map(el => {
      const g = el.classList.contains('src-group');
      const d = detail(el);
      return {
        kind: g ? 'group' : 'card',
        v2: g && (el.dataset.src || '').startsWith('dst:'),
        label: g ? (el.querySelector('.src-ip')?.textContent || '') : '',
        display: d.display,
        tuple: d.tuple,
        cls: d.cls,
        tag: d.tag,
        ts: g ? Math.max(0, ...cards(el).map(c => c.ts)) : d.ts,
        cards: g ? cards(el) : [],
      };
    });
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
    """Yield (page, is_htmx) with a loaded, seeded frontend."""
    chromium = browser
    html_path, is_htmx = FRONTENDS[request.param]
    page = chromium.new_page()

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
    if is_htmx:
        page.evaluate("flows => flows.forEach(f => window._dash.addCard({...f}))",
                      FLOWS)
    else:
        page.evaluate("flows => flows.forEach(f => addCard({...f}))", FLOWS)
    # Real flow messages populate the dropdown; injected cards skip that, so
    # mirror it here (Benign is intentionally not a filter option).
    page.evaluate("""classes => {
        const sel = document.querySelector('#clsFilter');
        classes.forEach(c => {
          if (c !== 'Benign' && ![...sel.options].some(o => o.value === c))
            sel.appendChild(new Option(c, c, false, false));
        });
    }""", sorted({f["class"] for f in FLOWS}))
    yield page, is_htmx
    page.close()


def act(page, is_htmx, kind, value=None):
    prefix = "window._dash." if is_htmx else ""
    if kind == "group":
        page.evaluate(f"{prefix}setGroupMode({value!r})")
    elif kind == "sort":
        page.evaluate(f"{prefix}setSortMode({value!r})")
    elif kind == "feed":
        page.evaluate("""v => {
            const el = document.querySelector("[data-f='" + v + "']");
            if (el) el.click();
        }""", value)
    elif kind == "class":
        page.evaluate("""v => {
            const el = document.querySelector('#clsFilter');
            el.value = v;
            el.dispatchEvent(new Event('change', {bubbles:true}));
        }""", value)


def snap(page):
    return page.evaluate(SNAPSHOT)


def all_cards(state):
    out = []
    for item in state:
        if item["kind"] == "card":
            out.append(item)
        else:
            out.extend(item["cards"])
    return out


def visible_cards(state):
    out = []
    for item in state:
        if item["display"] == "none":
            continue
        if item["kind"] == "card":
            out.append(item)
        else:
            out.extend(c for c in item["cards"] if c["display"] != "none")
    return out


class TestFilterOptions:
    """Each filter, enabled and disabled, affects only card visibility."""

    @pytest.mark.parametrize("value", ["attack", "benign"])
    def test_feed_filter_shows_only_matching_tag_then_restores(self, dash, value):
        page, is_htmx = dash
        base = snap(page)
        act(page, is_htmx, "feed", value)
        shown = visible_cards(snap(page))
        assert shown, f"{value} filter hid every flow"
        expected = "attack" if value == "attack" else "benign"
        assert all(c["tag"] == expected for c in shown)
        act(page, is_htmx, "feed", "all")
        assert snap(page) == base

    @pytest.mark.parametrize("cls", ["Port Scan", "SYN Flood"])
    def test_class_filter_shows_only_that_class_then_restores(self, dash, cls):
        page, is_htmx = dash
        base = snap(page)
        act(page, is_htmx, "class", cls)
        shown = visible_cards(snap(page))
        assert shown and all(c["cls"] == cls for c in shown)
        act(page, is_htmx, "class", "__all")
        assert snap(page) == base


class TestGroupOptions:
    """src/dst grouping re-buckets loose cards and preserves cohort groups."""

    @pytest.mark.parametrize("mode", ["src", "dst"])
    def test_group_enabled_then_disabled_restores_page_load(self, dash, mode):
        page, is_htmx = dash
        base = snap(page)
        assert any(i["v2"] for i in base), "fixture must include v2 cohorts"

        act(page, is_htmx, "group", mode)
        grouped = snap(page)
        # Cohort groups survive with all of their cards and their verdict head.
        assert [(i["label"], len(i["cards"])) for i in grouped if i["v2"]] == \
               [(i["label"], len(i["cards"])) for i in base if i["v2"]]
        assert not [i for i in grouped if i["kind"] == "card"]
        assert any(i["kind"] == "group" and not i["v2"] for i in grouped)

        act(page, is_htmx, "group", "none")
        assert snap(page) == base

    def test_src_to_dst_to_none_restores_page_load(self, dash):
        page, is_htmx = dash
        base = snap(page)
        for mode in ("src", "dst", "none"):
            act(page, is_htmx, "group", mode)
        assert snap(page) == base


class TestSortOptions:
    """time/count sorting reorders top-level items and keeps cohorts intact."""

    @pytest.mark.parametrize("mode", ["time", "count"])
    def test_sort_enabled_then_disabled_restores_page_load(self, dash, mode):
        page, is_htmx = dash
        base = snap(page)
        act(page, is_htmx, "sort", mode)
        ordered = snap(page)
        # Sorting may reorder cohort groups; it must not change their contents.
        assert sorted((i["label"], len(i["cards"])) for i in ordered if i["v2"]) == \
               sorted((i["label"], len(i["cards"])) for i in base if i["v2"])
        keys = [i["ts"] if mode == "time" else
                (len(i["cards"]) if i["kind"] == "group" else 1)
                for i in ordered]
        assert all(a >= b for a, b in zip(keys, keys[1:]))
        act(page, is_htmx, "sort", "none")
        assert snap(page) == base

    @pytest.mark.parametrize("mode", ["time", "count"])
    def test_disabling_sort_keeps_active_grouping(self, dash, mode):
        """Sort-off removes only sorting; the src/dst view stays active."""
        page, is_htmx = dash
        base = snap(page)
        act(page, is_htmx, "group", "src")
        grouped = snap(page)
        act(page, is_htmx, "sort", mode)
        act(page, is_htmx, "sort", "none")
        assert snap(page) == grouped
        act(page, is_htmx, "group", "none")
        assert snap(page) == base

    @pytest.mark.parametrize("seq", [
        ("src", "time"),
        ("dst", "count"),
        ("count", "src"),  # sort first, then group
    ])
    def test_group_sort_combinations_restore_page_load(self, dash, seq):
        page, is_htmx = dash
        base = snap(page)
        actions = []
        for token in seq:
            kind = "group" if token in ("src", "dst") else "sort"
            actions.append((kind, token))
        for kind, value in actions:
            act(page, is_htmx, kind, value)
        # Unwind in reverse order; the final state must equal page load.
        for kind, _value in reversed(actions):
            act(page, is_htmx, kind, "none")
        assert snap(page) == base

    def test_filter_then_group_then_sort_leaves_no_hidden_residue(self, dash):
        """A cohort card hidden while grouped must reappear when filter clears."""
        page, is_htmx = dash
        base = snap(page)
        for kind, value in (("feed", "attack"), ("group", "src"),
                            ("sort", "time"), ("sort", "none"),
                            ("group", "none"), ("feed", "all")):
            act(page, is_htmx, kind, value)
        assert snap(page) == base
        assert all(c["display"] != "none" for c in all_cards(snap(page)))

    def test_new_flow_under_sort_is_restorable(self, dash):
        page, is_htmx = dash
        base = snap(page)
        act(page, is_htmx, "sort", "time")
        extra = dict(FLOWS[0], _id="f-new", ts=1700001000,
                     src_ip="10.9.9.9", dst_ip="10.9.9.9",
                     src_port=9999, dst_port=9999)
        if is_htmx:
            page.evaluate("f => window._dash.addCard(f)", extra)
        else:
            page.evaluate("f => addCard(f)", extra)
        assert len(snap(page)) == len(base) + 1
        act(page, is_htmx, "sort", "none")
        restored = snap(page)
        assert len(restored) == len(base) + 1
        # The new card is newest, so it is first in the canonical layout.
        assert "10.9.9.9" in restored[0].get("tuple", "")
