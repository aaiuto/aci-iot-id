# Real-time Intrusion-Detection Web Console

A slick, dark "SOC dashboard" that streams **live / captured / simulated**
network flows through the same pipeline the CLI uses (`run_live_flows.py`) and
presents each flow's classification plus its RAG (ATT&CK / NVD / mitigations)
and knowledge-graph (tactics / shared classes / **CISA KEV**) explanations for
review — in a browser.

It *reuses* the pipeline (model, the 85-column feature path, flow reassembly,
RAG + KG integrators) and only adds the serving layer — it does not touch the
existing `run_live_flows` / `run_model` behavior.

## Knowledge-graph backend: Neo4j first, Kuzu as the contingency

The KG engine is **auto-selected** at startup:

1. **Neo4j** — used when a server is reachable (credentials/URI from `.env`:
   `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`; database `aci-iot-kg` is created
   automatically on first run).
2. **Kuzu** (embedded `artifacts/knowledge/kg.kuzu`) — the fallback when Neo4j is
   not reachable (no server, bad credentials, driver missing).

So **the same command runs on your Mac (Neo4j Desktop) and in the container
(no Neo4j) with no config change** — the GUI prints which backend it chose:
`[gui] knowledge graph loaded (--kg) via Neo4j (neo4j://127.0.0.1:7687)` or
`... via KuzuEngine`. The KG layer is additive: if *neither* is available the
gui still runs (no KG enrichment), it just never crashes over it.

To force a backend instead of auto, set `KG_ENGINE=neo4j` or `KG_ENGINE=kuzu`.

> **Mac `.env`:** `NEO4J_URI` should point at your Neo4j Desktop (`127.0.0.1`
> works there) with the *current* password. If the saved password was rotated,
> Neo4j rejects it and the run falls back to Kuzu — fix `.env` to use Neo4j.

### Building the KG

The GUI reads a pre-built KG. Build (or rebuild) it with the same auto
selection — one command that lands it in Neo4j on the Mac, or Kuzu in the
container:

```bash
python -m kg                 # auto: Neo4j if reachable, else embedded Kuzu
python -m kg --engine kuzu   # force Kuzu
python -m kg --engine neo4j  # force Neo4j (creates/uses the `aci-iot-kg` db)
```

It reports the backend it resolved to plus the node/edge counts. Re-running
rebuilds from the RAG artifacts; the `aci-iot` graph is never touched.

## Run it (from your Mac)

```bash
cd <project root>

# Simulated (default): stream the pre-encoded test split
python -m gui --source csv Datasets/test_data.csv --coded-inputs

# A full historical capture CSV (needs the raw 85-col file, not --coded-inputs)
python -m gui --source csv Datasets/ACI-IoT/ACI-IoT-2023.csv

# Real-time: sniff an interface (needs scapy; sudo on a non-loopback interface)
sudo python -m gui --source live --interface en0

# Recorded capture
python -m gui --source pcap capture.pcapng
```

CSV runs use the tshark model per-flow; pcap/live runs the 13-class
payload-CNN stack (served: `artifacts/scapy_cnn_v44_relabel`, 44 numeric
features) with the **routing stack on by default**: the
destination-mirror window model plus the flood/scan gate, arbitrated per flow
(see `--routing-v2` / `--no-routing-v2` below; `--no-routing-v2` rolls back
to per-flow only). The mirror's trusted set is currently empty, so the mirror
never overrides a per-flow verdict — only the flood gate can override benign
verdicts (see the flags table).

(`python -m gui.server` is equivalent to `python -m gui`.)

Then open **http://localhost:8787/**.

### Keep the pre-built KG (fast startup)

```bash
# A full historical capture CSV (needs the raw 85-col file, not --coded-inputs)
KG_REBUILD=0 python -m gui.server --source csv Datasets/ACI-IoT/ACI-IoT-2023.csv

# Real-time: sniff an interface (needs scapy; root on a non-loopback interface)
KG_REBUILD=0 python -m gui.server --source live --interface en0

# Recorded capture
KG_REBUILD=0 python -m gui.server --source pcap capture.pcapng
```

`KG_REBUILD=0` keeps the already-built `artifacts/knowledge/kg.kuzu` (92.4 MiB)
instead of the builder's default rebuild, so the server starts fast and only
*appends* live flow rows at runtime. The console already sets `KG_REBUILD=0`
by default when `--kg` is on (only if the variable is unset), so the explicit
prefix is redundant but harmless. Use `--no-kg` to skip the knowledge graph,
`--no-rag` to skip RAG enrichment.

### Useful flags

| flag / env | meaning |
|------|---------|
| `--source csv\|pcap\|live` | flow source (default `csv`) |
| `--num-flows N` | stop after N classified flows (default 1000; `0` = all) |
| `--interface IF` | sniff interface for `--source live` |
| `--filter "tcp port 80"` | BPF filter for `--source live` |
| `--port 8787` | HTTP/WebSocket port (default 8787) |
| `--kg` / `--no-kg` | attach / skip knowledge-graph context (default on) |
| `--rag` / `--no-rag` | attach / skip RAG enrichment (default on) |
| `--coded-inputs` | csv only: categoricals are pre-encoded (e.g. `test_data.csv`) |
| `--model-set tshark\|scapy\|expanded\|auto` | which model set (default `auto`: csv → tshark, pcap/live → scapy CNN) |
| `--routing-v2` / `--no-routing-v2` | the two-model routing stack for pcap/live (default **on**: 13-class scapy per-flow + dst-mirror window model + flood gate, with two-scope group cards; off = per-flow only) |
| `--routing-v2-model PATH` | with `--routing-v2`: the dst-mirror window model (default: the deployed 13-class CNN mirror) |
| `--routing-config PATH` | with `--routing-v2`: trust set + threshold + gate tuning JSON (default `artifacts/flow_model/routing.json`; pass `''` for the built-in defaults, whose trusted set is empty — fail-closed) |
| `--flood-gate` | enable the rule-based flood/scan gate (default off as a flag, but the gate is already enabled whenever `--routing-v2` is on); only matters with `--no-routing-v2`; overrides benign verdicts on flood/scan patterns |
| `--flood-gate-window S` / `--flood-gate-min-flows N` | gate sliding window (default 30 s) and minimum flows in window (default 50); the routing config's `gate` section takes precedence when present |
| `--scapy-model-dir PATH` | scapy artifact directory for pcap/live (default: `artifacts/scapy_cnn_v44_relabel`) |
| `--shadow` / `--shadow-model-dir PATH` | shadow mode (default off): load a second model alongside the served one and log side-by-side predictions + ARP-gate firings; served output unchanged. Default shadow: `artifacts/scapy_cnn_v44_perfile` (44 features, per-file labels). Requires `artifacts/arp_gate.pkl` (threshold 0.5); missing/unreadable gate disables shadow, not the console |
| `--seconds S` | live only: stop after S seconds of capture |
| `--host HOST` | bind host (default `0.0.0.0`) |
| `--no-calibration` | skip the fitted calibrator (raw softmax confidence) |
| `--playback-speed R` | CSV/PCAP replay speed in flows/s (0.1–1000; default unlimited) |
| `--flow-model node\|relationship` | reversible flow storage/query model (default `relationship`; `node` restores the legacy `:Flow` queries) |
| `KG_ENGINE` env | `auto` (default: Neo4j→Kuzu fallback), `neo4j`, or `kuzu` |
| `KG_KG_DB` env | Neo4j database name (default `aci-iot-kg`) |

The KG is read from the selected backend's `aci-iot-kg` database (built by
`python -m kg` / `kg.build_cli`). If it has never been built, the KG brief
gracefully misses (a `found=False` returns empty content) and the RAG path
still provides the ATT&CK / NVD / mitigation / KEV explanation.

## What you see

* **Stats strip** — flows classified, attacks, benign, attack rate, open flows, packets.
  The ATTACKS count is the *confident* attack count (`conf >= 0.5`).
* **Live flow feed** — one card per flow, color-coded attack (red) / uncertain /
  benign (green) with class, confidence, 5-tuple, and a KEV badge. Low-confidence
  attack guesses render **uncertain** and are excluded from the ATTACKS stat;
  scan-family suggestions are display-only ("Scan (subtype unconfirmed)").
  Click a card to expand. The feed badge shows the authoritative CLASSIFIED count,
  not the filtered-visible count. Each card shows a relative timestamp (`now` / `5s` /
  `2m` / `1h`, refreshed every 10 s). The feed is a rolling window: it keeps at most
  5,000 cards — once the cap is reached the oldest cards are culled (the
  `--num-flows` cap governs when the *server* stops, not the display budget).
  Grouped flows (manual src/dst grouping or v2 window-verdict cohorts) show a
  relative "last updated" timestamp in the group head, tracking the most recent
  flow in the group, refreshed on the same 10 s cadence.
* **Explanation (per flow)** — the knowledge-graph brief: ATT&CK tactics, other
  classes sharing an underlying technique, and tied CISA-KEV CVEs.
* **Situation panel** — KG tactical report (active tactics + most-targeted hosts)
  and recurring attack *playbooks*, refreshed every 5 s. Tactic chips generate
  source/attack-path Cypher; targeted-host rows generate victim/source-path
  Cypher. Queries are self-scoped with `USE \`aci-iot-kg\`` and ⌘-click opens
  Neo4j Browser at `/browser?cmd=edit&arg=<query>&db=<db>`. Generated Cypher
  follows the reversible `KG_FLOW_MODEL` (`relationship` default, `node`
  restores the legacy `:Flow` queries).
* **Controls** — Start / Stop the stream, a single state-driven **Pause/Resume**
  toggle (`#btnPauseResume`, whose label and color follow playback state), a
  staged-PCAP **Run `<filename>`** button (reuses server-held bytes, no re-upload),
  and filters (all / attacks / benign + by class). **Clear** empties the feed and
  zeroes the authoritative run counters via `POST /api/reset_stats`; the run keeps
  going and subsequent flows count from zero. Choosing a PCAP with the **PCAP**
  picker immediately stages it via `POST /api/run_pcap?stage_only=1`: the server
  switches source to `pcap` and model to `scapy`/window (for the default
  `--model-set auto`) without starting playback; the subsequent **Run** uses
  `/api/run_staged_pcap`. **Start** keeps its home-source meaning.

## Architecture

`gui/server.py` is a FastAPI app (routes in `gui/routes.py`) with:

* a **worker thread** running the inference pipeline (torch forward off the
  FastAPI event loop) for the chosen source;
* a **WebSocket `/ws`** endpoint broadcasting each classified flow to every
  connected client (plus a recent-history ring so a late joiner catches up);
* REST endpoints: `/api/health`, `/api/state`, `/api/reset_stats` (Clear),
  `/api/start`, `/api/stop`,
  `/api/pause`, `/api/resume`, `/api/switch_source`, `/api/run_pcap` (upload),
  `/api/run_staged_pcap` (re-run the staged pcap without re-uploading),
  `/api/set_playback_speed`, `/api/situation`
  (KG tactics + targeted hosts), `/api/playbooks`, `/api/sessions/clear`.

The console is `gui/static-htmx/` (`index.html` + `js/dashboard.js`, styled by
`css/dashboard.css`), an **HTMX + Alpine.js** frontend served at `/`. No build
step: HTMX and Alpine are vendored in `static-htmx/vendor/` and served from
`/static/vendor/`, so the console works offline / air-gapped. The DOM-free
verdict, filter, and flow-cap helpers live in `gui/static/js/core.js`, served at
`/static-core/core.js`. `/ws` sends full canonical snapshots (also on attach)
and tags reconnect history records `_replayed` so counters are not double-counted.

## Notes

* The KG backend is **auto-selected** (Neo4j → Kuzu fallback). In the Linux
  container there is no Neo4j server, so it always resolves to **Kuzu**; on the
  Mac it uses **Neo4j** when your Desktop is running. Force it with `KG_ENGINE`.
* Real-time `--source live` needs `scapy` and, on a non-loopback interface, sudo.
  The `pcap` source also reads captures through scapy (`PcapReader`); only the
  `csv` source is scapy-free — it is the zero-dependency default.
* Neo4j credentials live in the gitignored `.env` (`NEO4J_URI` /
  `NEO4J_USER` / `NEO4J_PASSWORD`). Keep the password current; if it is stale the
  run logs an auth error and transparently falls back to Kuzu.
