/**
 * Alpine x-data controller for the dashboard; init() wires controls,
 * WebSocket, polling and keyboard shortcuts.
 */

function socDashboard() {
  // Rolling window: the feed keeps at most this many cards; older cards are
  // culled once the cap is reached, regardless of the run cap.
  const MAX_FEED_CARDS = 5000;
  return {

    _feed: null,
    _empty: null,
    _feedWrap: null,
    _open: new Set(),            // open (expanded) card ids
    _clsFilter: '__all',
    _feedFilter: 'all',
    _feedCount: 0,

    // Group mode: "none" | "src" | "dst"
    _groupMode: 'none',
    // Sort mode: "none" | "time" | "count"
    _sortMode: 'none',

    // Seen attack classes (for pulse + toast)
    _seenClasses: new Set(),

    // Group containers: key -> {el, body, count, classes, verdict, corr, kg, rag}
    _srcGroups: {},

    // Insertion-order ledger: lets sorting/grouping be undone to restore the
    // exact page-load layout, including each cohort's card order.
    _feedOrder: [],

    // Class detail cache: class -> {rec, confs:[]}
    _classDetailCache: {},

    // Class registry (for the class-filter dropdown options)
    _classes: new Set(),

    _ws: null,
    _reconnectTimer: null,

    // Server state (mirrors server's state dict)
    _state: {
      running: false, source: '', num_classified: 0,
      num_attacks: 0, num_confident_attacks: 0,
      num_benign: 0, packets: 0, open_flows: 0,
      clients: 0, status: '', error: null, paused: false,
      routing_v2: false, last_flow_at: 0, first_attack_at: null,
      _shown_err: null,
    },

    _sitMinConf: 0.0,
    // CLI-staged pcap: shown as a "Run <name>" button since there is no browser
    // File object to upload.
    _stagedPcap: null,
    _stagedPcapConsumed: false,
    // Auto-fill the flow cap only when the server's staged source/cap changes;
    // later health polls must not overwrite a manual numFlows edit.
    _lastFlowKey: null,

    _neo4jBrowser: 'http://localhost:7474',
    _neo4jDb: 'aci-iot-kg',
    // Reversible KG flow model, mirrored from /api/health. Generated browser
    // Cypher follows the server so --flow-model node works without a UI edit.
    _flowModel: 'relationship',

    _toastsEnabled: true,

    get ATTACK_CONF() { return 0.5; },

    init() {
      this._feed = document.getElementById('feed');
      this._empty = document.getElementById('empty');
      this._feedWrap = document.querySelector('.feed-wrap');

      this.wireUpControls();
      this.connect();
      this.health();
      this.setConn(false);

      setInterval(() => this.pollSituation(), 5000);

      setInterval(() => {
        document.querySelectorAll('.ts[data-ts], .grp-ts[data-ts]').forEach(el => {
          const ts = parseFloat(el.dataset.ts);
          if (ts) el.textContent = this.relTime(ts);
        });
      }, 10000);
    },

    connect() {
      const self = this;
      let ws;
      try {
        ws = new WebSocket((location.protocol === 'https:' ? 'wss' : 'ws') + '://' + location.host + '/ws');
      } catch (e) {
        this.scheduleReconnect();
        return;
      }
      this._ws = ws;

      ws.onopen = () => self.setConn(true);
      ws.onclose = () => { self.setConn(false); self.scheduleReconnect(); };
      ws.onerror = () => {};
      ws.onmessage = ev => {
        let m;
        try { m = JSON.parse(ev.data); } catch { return; }
        self.handleMessage(m);
      };
    },

    scheduleReconnect() {
      if (this._reconnectTimer) return;
      this._reconnectTimer = setTimeout(() => {
        this._reconnectTimer = null;
        this.connect();
      }, 1500);
    },

    handleMessage(m) {
      const d = m.data || {};
      const state = this._state;

      if (m.type === 'snapshot' || m.type === 'done') {
        Object.assign(state, d);
        if (!d.error && state._shown_err) state._shown_err = null;
      }

      if (m.type === 'error') {
        state.running = false;
        // A dead worker sends no further snapshots, so force a control refresh.
        this.renderStats();
        const err = d.error || 'Unknown server error';
        if (state._shown_err !== err) { state._shown_err = err; alert('Worker error: ' + err); }
      }

      // Errors in a snapshot (deduped).
      if ((m.type === 'snapshot' || m.type === 'done') && d.error && !state.running
          && state._shown_err !== d.error) {
        state._shown_err = d.error;
        alert('Worker error: ' + d.error);
      }

      if (d.class) this._classes.add(d.class);

      // Only render live flows: a reconnect replays history, but after Stop no
      // replay should repopulate the feed.
      if (m.type === 'flow' && state.running) this.addCard(d);

      // Counters are authoritative from snapshot/done state only: _tally() keeps
      // num_classified == num_attacks + num_benign. Flow messages must not touch
      // them, or a stale last_flow_at makes the feed and stats disagree.
      if (m.type === 'flow' && state.running) {
        if (d.ts != null) state.last_flow_at = Math.max(state.last_flow_at || 0, d.ts);
        if (d.is_attack && !state.first_attack_at && d.ts != null) state.first_attack_at = d.ts;
      }

      if (m.type === 'flow' || m.type === 'snapshot' || m.type === 'done') {
        this.renderStats();
      }
      if (m.type === 'done') this.pollSituation();
      // Feed badge mirrors the authoritative classified count.
      if (m.type === 'flow' || m.type === 'snapshot' || m.type === 'done') {
        const fc = document.getElementById('feedCount');
        if (fc) fc.textContent = (state.num_classified || 0) + ' flows';
      }
    },

    setConn(on) {
      const el = document.getElementById('conn');
      if (!el) return;
      el.className = 'conn ' + (on ? 'on' : 'off');
      el.textContent = on ? 'live' : 'reconnecting…';
      const pulse = document.getElementById('pulse');
      if (pulse) pulse.style.background = on ? 'var(--benign)' : 'var(--alert)';
    },

    async health() {
      try {
        const h = await (await fetch('/api/health')).json();

        let t = `${h.model}`;
        if (h.hybrid_routing) t += ` + ${h.tshark_model}`;
        // The scalar is a spread multiplier over the fitted per-class vector;
        // a fitted per-class vector is the real setting, so display it when one
        // exists.
        const perClass = h.calibration_kind === 'per-class' &&
          (h.calibrated_temperatures || []).length > 0;
        const calParts = [];
        if (perClass) calParts.push('Per-flow temperatures: ' + h.calibrated_temperatures.map(
          (v, i) => `${(h.calibration_classes || [])[i] || ('class ' + i)}: ${Number(v).toFixed(2)}`
        ).join(', '));
        if (perClass) t += ` · T=per-class`;
        else if (h.calibration) t += ` · T=${h.calibration}`;

        // Sequence model / L2 gate: its own temperature vector and threshold.
        const winClass = h.window_calibration_kind === 'per-class' &&
          (h.window_calibrated_temperatures || []).length > 0;
        if (winClass) {
          t += ` · window T=per-class`;
          calParts.push('Window temperatures: ' + h.window_calibrated_temperatures.map(
            (v, i) => `${(h.window_calibration_classes || [])[i] || ('class ' + i)}: ${Number(v).toFixed(2)}`
          ).join(', '));
        } else if (h.window_calibration) t += ` · window T=${h.window_calibration}`;
        if (h.mirror_threshold != null && (h.trusted_classes || []).length)
          calParts.push(`L2 override: trusted ${h.trusted_classes.join(', ')} at conf>=${h.mirror_threshold}`);
        const calTitle = calParts.join(' | ');
        t += ` · ${h.rag ? 'RAG on' : 'RAG off'} · ${h.kg ? 'KG on' : 'KG off'}`;

        // Show a CLI-staged pcap as ready before Start (no browser file to pick).
        const staged = h.staged_file ? ` [${h.staged_file}]` : '';
        const numFlows = document.getElementById('numFlows');
        const flowKey = `${h.source}|${h.staged_file || ''}|${h.num_flows == null ? '' : h.num_flows}`;
        if (numFlows && flowKey !== this._lastFlowKey) {
          if (h.num_flows != null) numFlows.value = h.num_flows;
          this._lastFlowKey = flowKey;
        }

        const modelinfo = document.getElementById('modelinfo');
        if (modelinfo) {
          modelinfo.textContent = `source ${h.source}${staged} · ${t}`;
          modelinfo.style.color = h.source === 'csv' ? 'var(--warn)' : '';
          modelinfo.title = calTitle || (h.source === 'csv'
            ? 'Running CSV source. Use the PCAP button to run .pcap files.' : '');
        }

        const srcSelect = document.getElementById('srcSelect');
        if (srcSelect && srcSelect.value !== h.source) srcSelect.value = h.source;
        // Server source drives live-UI visibility on load (no onchange fires).
        const liveUI = h.source === 'live' ? 'inline-block' : 'none';
        const liveIface = document.getElementById('liveIface');
        const liveFilter = document.getElementById('liveFilter');
        if (liveIface) liveIface.style.display = liveUI;
        if (liveFilter) liveFilter.style.display = liveUI;

        // Staged pcaps get a separate Run button; #btnPcap stays a picker so a
        // different file can always be chosen.
        const runBtn = document.getElementById('btnPcapRun');
        if (runBtn && !this._pcapFile) {
          if (h.source === 'pcap' && h.staged_file && !this._stagedPcapConsumed) {
            this._stagedPcap = h.staged_file;
            runBtn.textContent = 'Run ' + h.staged_file.slice(-40);
            runBtn.title = 'Click to process: ' + h.staged_file;
            runBtn.style.display = 'inline-block';
          } else {
            this._stagedPcap = null;
            runBtn.style.display = 'none';
          }
        }

        const speedSelect = document.getElementById('speedPreset');
        const speedDisp = document.getElementById('speedDisplay');
        if (speedSelect && speedDisp) {
          const ps = h.playback_speed;
          if (ps != null) {
            speedDisp.textContent = ps.toFixed(1) + ' flows/s';
            for (const opt of speedSelect.options) {
              if (opt.value !== 'unlimited' && parseFloat(opt.value) === ps) { speedSelect.value = opt.value; break; }
            }
          } else {
            speedDisp.textContent = '—';
            if (speedSelect.value === 'unlimited') speedSelect.value = 'unlimited';
          }
        }

        if (h.neo4j_browser) this._neo4jBrowser = h.neo4j_browser;
        if (h.neo4j_database) this._neo4jDb = h.neo4j_database;
        if (h.flow_model) this._flowModel = h.flow_model;
        const tipDb = document.getElementById('kgTipDbName');
        if (tipDb) tipDb.textContent = this._neo4jDb;

      } catch { /* non-fatal */ }
    },

    wireUpControls() {
      const self = this;

      const btnStart = document.getElementById('btnStart');
      const btnStop = document.getElementById('btnStop');
      const btnPauseResume = document.getElementById('btnPauseResume');
      const btnClear = document.getElementById('btnClear');

      btnStart && (btnStart.onclick = async () => {
        const numFlows = window.AciCore
          ? AciCore.parseFlowCap(document.getElementById('numFlows').value, 1000)
          : (parseInt(document.getElementById('numFlows').value, 10) || 1000);
        // Apply the optimistic state but keep a snapshot so a rejected Start can
        // be rolled back; clear the feed only after the server confirms.
        const prev = { ...this._state };
        const prevLabel = btnStart.textContent, prevDisabled = btnStart.disabled;
        btnStart.disabled = true; btnStart.textContent = 'Starting…';
        this._state.running = true;
        this._state.paused = false;
        this.renderStats();
        let ok = false, err = '';
        try {
          const resp = await fetch(`/api/start?num_flows=${numFlows}`, { method: 'POST' });
          const j = await resp.json().catch(() => ({}));
          ok = resp.ok && j.started === true;
          if (!ok) err = j.error || ('HTTP ' + resp.status);
        } catch (e) { err = e.message || String(e); }
        btnStart.disabled = prevDisabled; btnStart.textContent = prevLabel;
        if (!ok) {
          this._state = prev;
          this.renderStats();
          alert('Start failed: ' + err);
          return;
        }
        this.clearFeed();
        this.pollSituation();
      });
      btnStop && (btnStop.onclick = () => {
        self._state.running = false;
        self._state.paused = false;
        self.renderStats();
        fetch('/api/stop', { method: 'POST' }).catch(() => {});
      });
      // Label, colour and endpoint all follow state.paused; the flip is optimistic.
      btnPauseResume && (btnPauseResume.onclick = async () => {
        const wasPaused = !!self._state.paused;
        const endpoint = wasPaused ? '/api/resume' : '/api/pause';
        self._state.paused = !wasPaused;
        self.renderStats();
        try {
          await fetch(endpoint, { method: 'POST' });
          if (wasPaused) self.pollSituation();
        } catch (e) {
          self._state.paused = wasPaused;  // transport failed: undo the flip
          self.renderStats();
        }
      });
      btnClear && (btnClear.onclick = async () => {
        // Clear now resets the authoritative server counters. The run keeps
        // going; zero the local tiles immediately, then resync from the server.
        const keys = ['num_classified', 'num_attacks', 'num_confident_attacks',
          'num_benign', 'packets', 'open_flows'];
        const prev = {};
        keys.forEach(k => { prev[k] = self._state[k]; });
        const prevLast = self._state.last_flow_at;
        const prevFirst = self._state.first_attack_at;
        this.clearFeed();
        try {
          const resp = await fetch('/api/reset_stats', { method: 'POST' });
          const j = await resp.json().catch(() => ({}));
          if (!resp.ok || j.ok === false) {
            throw new Error(j.error || j.detail || ('HTTP ' + resp.status));
          }
          if (j.stats) Object.assign(this._state, j.stats);
          this.renderStats();
        } catch (e) {
          // Transport/server failure: restore the counters so the tiles never
          // claim a reset that did not happen.
          Object.assign(this._state, prev);
          this._state.last_flow_at = prevLast;
          this._state.first_attack_at = prevFirst;
          this.renderStats();
          alert('Could not reset stats: ' + (e.message || e));
        }
      });

      // Picker stays a picker; the separate Run button processes the selected file.
      const btnPcap = document.getElementById('btnPcap');
      if (btnPcap) {
        btnPcap.onclick = () => {
          const tmp = document.createElement('input');
          tmp.type = 'file';
          tmp.accept = '.pcap,.pcapng';
          tmp.style.cssText = 'position:absolute;left:-9999px;top:-9999px;';
          document.body.appendChild(tmp);
          tmp.addEventListener('change', async () => {
            const file = tmp.files[0];
            if (file) {
              self._pcapFile = file;
              const run = document.getElementById('btnPcapRun');
              if (run) {
                run.textContent = 'Run ' + file.name.slice(-40);
                run.title = 'Click to process: ' + file.name;
                run.style.display = 'inline-block';
              }
              // Suppress the older CLI-staged name on later health polls.
              self._stagedPcap = null;
              self._stagedPcapConsumed = true;

              // Choosing a file must switch the server to pcap/scapy + window
              // right away, not wait for the Run click. Stage_only uploads the
              // bytes and switches source/model without starting playback.
              const n = window.AciCore
                ? AciCore.parseFlowCap(document.getElementById('numFlows')?.value, 0)
                : (parseInt(document.getElementById('numFlows')?.value, 10) || 0);
              try {
                const fd = new FormData();
                fd.append('file', file);
                const resp = await fetch('/api/run_pcap?stage_only=1&num_flows='
                  + encodeURIComponent(n), { method: 'POST', body: fd });
                const j = await resp.json().catch(() => ({}));
                if (!resp.ok || j.ok !== true) {
                  throw new Error(j.error || j.detail || ('HTTP ' + resp.status));
                }
                // Bytes now live on the server: Run can reuse them, so keep the
                // staged name and let the next health poll show "Run <name>".
                self._pcapFile = null;
                self._stagedPcap = j.staged || file.name;
                self._stagedPcapConsumed = false;
                const sel = document.getElementById('srcSelect');
                if (sel) sel.value = 'pcap';
                if (run) {
                  run.textContent = 'Run ' + (j.staged || file.name).slice(-40);
                  run.title = 'Click to process: ' + (j.staged || file.name);
                }
                self.health();
              } catch (e) {
                // Keep the local file so Run can still upload-and-run if the
                // staged request failed (e.g. offline or rejected file).
                alert('PCAP staging failed: ' + (e.message || e));
              }
            }
            document.body.removeChild(tmp);
          });
          tmp.click();
        };
      }
      const runBtn = document.getElementById('btnPcapRun');
      if (runBtn) runBtn.onclick = () => self.runPcap();

      const clsFilter = document.getElementById('clsFilter');
      clsFilter && (clsFilter.onchange = () => {
        self._clsFilter = clsFilter.value;
        self.reapplyFilters();
      });

      document.querySelectorAll('[data-f]').forEach(chip => {
        chip.onclick = () => {
          const f = chip.dataset.f;
          document.querySelectorAll('[data-f]').forEach(c => c.classList.remove('on'));
          chip.classList.add('on');
          self._feedFilter = f;
          self.reapplyFilters();
        };
      });

      const grpSrc = document.getElementById('grpSrc');
      const grpDst = document.getElementById('grpDst');
      grpSrc && (grpSrc.onclick = () => self.setGroupMode(self._groupMode === 'src' ? 'none' : 'src'));
      grpDst && (grpDst.onclick = () => self.setGroupMode(self._groupMode === 'dst' ? 'none' : 'dst'));

      const sortTime = document.getElementById('sortTime');
      const sortCount = document.getElementById('sortCount');
      sortTime && (sortTime.onclick = () => self.setSortMode(self._sortMode === 'time' ? 'none' : 'time'));
      sortCount && (sortCount.onclick = () => self.setSortMode(self._sortMode === 'count' ? 'none' : 'count'));

      const chkSide = document.getElementById('chkSide');
      if (chkSide) {
        chkSide.onclick = () => {
          chkSide.classList.toggle('on');
          const side = document.getElementById('side');
          const app = document.getElementById('app');
          if (chkSide.classList.contains('on')) { side.style.display = ''; app.classList.remove('no-side'); }
          else { side.style.display = 'none'; app.classList.add('no-side'); }
        };
      }

      const chkToast = document.getElementById('chkToast');
      if (chkToast) {
        chkToast.onclick = () => {
          chkToast.classList.toggle('on');
          self._toastsEnabled = chkToast.classList.contains('on');
        };
      }

      const btnSitConf = document.getElementById('btnSitConf');
      if (btnSitConf) {
        btnSitConf.onclick = () => {
          self._sitMinConf = self._sitMinConf === 0.0 ? 0.5 : 0.0;
          btnSitConf.textContent = self._sitMinConf === 0.0 ? 'all' : '≥50%';
          btnSitConf.classList.toggle('on', self._sitMinConf > 0);
          self.pollSituation();
        };
      }

      const btnClearSess = document.getElementById('btnClearSess');
      if (btnClearSess) {
        btnClearSess.onclick = () => {
          fetch('/api/sessions/clear', { method: 'POST' })
            .then(r => r.json())
            .then(j => { if (!j.ok) alert('KG reset failed: ' + (j.error || 'unknown')); else self.pollSituation(); })
            .catch(() => {});
        };
      }

      const speedPreset = document.getElementById('speedPreset');
      if (speedPreset) {
        speedPreset.addEventListener('change', () => {
          const val = speedPreset.value;
          let speed = null;
          if (val !== 'unlimited') speed = parseFloat(val);
          const url = speed != null ? `/api/set_playback_speed?speed=${encodeURIComponent(speed)}` : '/api/set_playback_speed';
          fetch(url, { method: 'POST' }).then(r => r.json()).then(j => {
            if (!j.ok) alert('Speed set failed: ' + (j.error || 'unknown'));
            else {
              const disp = document.getElementById('speedDisplay');
              if (disp) disp.textContent = j.playback_speed != null ? j.playback_speed.toFixed(1) + ' flows/s' : '—';
            }
          }).catch(() => {});
        });
      }

      const srcSelect = document.getElementById('srcSelect');
      if (srcSelect) {
        srcSelect.onchange = async () => {
          const src = srcSelect.value, prev = self._state.source || 'live';
          const liveIface = document.getElementById('liveIface');
          const liveFilter = document.getElementById('liveFilter');
          if (liveIface) liveIface.style.display = src === 'live' ? 'inline-block' : 'none';
          if (liveFilter) liveFilter.style.display = src === 'live' ? 'inline-block' : 'none';
          if (src === 'pcap' && !self._stagedPcap) {
            // No pcap on the server yet: the picker stages it, which switches
            // source/model too. If one is already staged, fall through to the
            // normal switch_source call below.
            document.getElementById('btnPcap')?.click();
            setTimeout(() => self.health(), 500);
            return;
          }
          const n = window.AciCore
            ? AciCore.parseFlowCap(document.getElementById('numFlows').value, 1000)
            : (parseInt(document.getElementById('numFlows').value, 10) || 1000);
          const iface = liveIface ? liveIface.value.trim() : '';
          const bpf = liveFilter ? liveFilter.value.trim() : '';
          try {
            const r = await fetch(`/api/switch_source?source=${src}&num_flows=${n}` +
              (iface ? `&interface=${encodeURIComponent(iface)}` : '') +
              (bpf ? `&bpf_filter=${encodeURIComponent(bpf)}` : ''), { method: 'POST' });
            const j = await r.json();
            if (!j.ok) {
              srcSelect.value = prev;  // never leave a rejected source selected
              alert('Source switch failed: ' + (j.error || 'unknown'));
              self.health();
            } else { self._state.source = src; self.health(); }
          } catch (e) { srcSelect.value = prev; alert('Source switch failed: ' + e); self.health(); }
        };
      }

      this.wireUpResizeHandle();

      this.wireUpKeyboard();

      const modalOverlay = document.getElementById('modalOverlay');
      if (modalOverlay) {
        modalOverlay.addEventListener('click', e => { if (e.target === modalOverlay) this.closeClassModal(); });
      }
      document.addEventListener('keydown', e => { if (e.key === 'Escape') this.closeClassModal(); });
    },

    wireUpResizeHandle() {
      const resizeHandle = document.getElementById('statsResizeHandle');
      const stats = document.getElementById('stats');
      if (!resizeHandle || !stats) return;
      let startY, startHeight;
      resizeHandle.addEventListener('mousedown', e => {
        startY = e.clientY;
        startHeight = stats.offsetHeight;
        e.preventDefault();
        const onMove = ev => {
          const h = Math.max(40, Math.min(300, startHeight + (ev.clientY - startY)));
          stats.style.height = h + 'px';
        };
        const onUp = () => {
          document.removeEventListener('mousemove', onMove);
          document.removeEventListener('mouseup', onUp);
        };
        document.addEventListener('mousemove', onMove);
        document.addEventListener('mouseup', onUp);
      });
    },

    wireUpKeyboard() {
      document.addEventListener('keydown', e => {
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
        if (e.key === ' ') {
          e.preventDefault();
          this._state.running ? document.getElementById('btnStop').click() : document.getElementById('btnStart').click();
        } else if (e.key === 'a') {
          document.querySelector('[data-f="all"]')?.click();
        } else if (e.key === 'b') {
          document.querySelector('[data-f="benign"]')?.click();
        } else if (e.key === 't') {
          document.querySelector('[data-f="attack"]')?.click();
        } else if (e.key === '/') {
          e.preventDefault();
          document.getElementById('clsFilter')?.focus();
        } else if (e.key === 'g') {
          this.setGroupMode(this._groupMode === 'src' ? 'none' : 'src');
        }
      });
    },

    _pcapFile: null,

    async runPcap() {
      const f = this._pcapFile;
      const staged = this._stagedPcap;
      const runBtn = document.getElementById('btnPcapRun');
      if (!f && !staged) {
        if (runBtn) runBtn.style.display = 'none';
        return;
      }

      // Reset feed and counters so a repeat run starts clean with no stale last_flow_at.
      this.clearFeed();
      this._state.running = true;
      this._state.paused = false;  // a new run starts playing (server resets too)
      this._state.first_attack_at = null;
      this._state.last_flow_at = 0;
      this._state.num_classified = 0;
      this._state.num_attacks = 0;
      this._state.num_confident_attacks = 0;
      this._state.num_benign = 0;
      this._state.packets = 0;
      this._state.open_flows = 0;
      this.renderStats();

      const n = window.AciCore
        ? AciCore.parseFlowCap(document.getElementById('numFlows')?.value, 0)
        : (parseInt(document.getElementById('numFlows')?.value, 10) || 0);

      // Staged files are re-run via the staged route: /api/start would restore
      // the home source and start the wrong capture.
      if (!f) {
        // Snapshot optimistic UI so a rejected rerun leaves Run usable for retry.
        const prev = { ...this._state };
        const prevLabel = runBtn ? runBtn.textContent : null;
        if (runBtn) { runBtn.disabled = true; runBtn.textContent = 'Starting…'; }
        let ok = false, err = '';
        try {
          const resp = await fetch('/api/run_staged_pcap?num_flows=' + encodeURIComponent(n),
                                   { method: 'POST' });
          const j = await resp.json().catch(() => ({}));
          ok = resp.ok && j.started === true;
          if (!ok) err = j.error || ('HTTP ' + resp.status);
        } catch (e) { err = e.message || String(e); }
        if (!ok) {
          this._state = prev;
          this.clearFeed(true);
          this.renderStats();
          if (runBtn) { runBtn.disabled = false; runBtn.textContent = prevLabel; }
          alert('PCAP run failed: ' + err);
          return;
        }
        if (runBtn) {
          runBtn.disabled = false;
          runBtn.textContent = 'Run';
          runBtn.style.display = 'none';
        }
        this._stagedPcap = null;
        this._stagedPcapConsumed = true;
        setTimeout(() => this.health(), 2000);
        setTimeout(() => this.health(), 5000);
        return;
      }

      if (runBtn) { runBtn.disabled = true; runBtn.textContent = 'Uploading…'; }
      const fd = new FormData();
      fd.append('file', f);

      try {
        const resp = await fetch('/api/run_pcap?num_flows=' + encodeURIComponent(n), { method: 'POST', body: fd });
        let bodyText = '';
        try { bodyText = await resp.text(); } catch {}
        let r = {};
        try { r = JSON.parse(bodyText || '{}'); } catch {}

        let msg = '';
        if (resp.ok) {
          if (!r.started) msg = r.error || 'server returned no status';
        } else {
          msg = r.error || (Array.isArray(r.detail) ? r.detail.map(d => (d.msg || d.type || String(d))).join(', ') : String(r.detail || 'server error ' + resp.status));
        }

        if (msg) {
          alert('PCAP run failed: ' + msg);
        } else {
          // Poll state to catch a silent worker crash.
          try {
            const st = await (await fetch('/api/state')).json();
            if (st.error) alert('PCAP run failed: ' + st.error);
          } catch { /* non-critical */ }
        }
      } catch (e) {
        alert('PCAP request failed: ' + (e.message || e));
      }

      if (runBtn) {
        runBtn.disabled = false;
        runBtn.textContent = 'Run';
        runBtn.style.display = 'none';
      }
      this._pcapFile = null;
      this._stagedPcap = null;
      // Consume the staged name so health polls don't re-show an old Run button.
      this._stagedPcapConsumed = true;
      setTimeout(() => this.health(), 2000);
      setTimeout(() => this.health(), 5000);
    },

    addCard(r) {
      r._id = Math.random().toString(36).slice(2);
      this._empty.style.display = 'none';

      const card = this.makeCard(r);

      // Per-flow-scope attack-ness (two-scope display for routing v2).
      const v2Overrode = r.final_source && r.final_source !== 'per_flow';
      const pfAtk = v2Overrode
        ? (r.class ? String(r.class).toLowerCase() !== 'benign' : !!r.is_attack)
        : !!r.is_attack;

      if (pfAtk && !this._seenClasses.has(r.class)) {
        this._seenClasses.add(r.class);
        card.classList.add('new-cls');
        this.showToast(r.class, r.src_ip);
      }

      // Track confidence for the class-detail histogram.
      this.trackConf(r.class, r.conf);

      // Verdict groups use `grp-verdict` so manual src/dst grouping preserves them:
      // they are a separate grouping axis (window-model cohorts).
      if (r.group && r.group.key) {
        const gkey = r.group.key; // "dst:<ip>"
        let grp = this._srcGroups[gkey];
        if (!grp) {
          const g = document.createElement('div');
          g.className = 'src-group grp-verdict';
          g.dataset.src = gkey;
          g.dataset.v2 = gkey;
          g.innerHTML = `<div class="src-head"><span class="src-caret">▶</span><span class="src-ip">to ${this.esc(r.group.dst || '?')}</span><span class="grp-cls"></span><span class="grp-conf"></span><span class="src-count">1 flow</span><span class="grp-ts" data-ts=""></span><span class="grp-stats"></span><span class="grp-info" title="Group details (window verdict + KG/RAG)">ⓘ</span></div><div class="src-body"></div>`;
          const head = g.querySelector('.src-head');
          head.onclick = () => { g.classList.toggle('open'); if (!g.classList.contains('open')) { this.scrollFeedTop(); if (this._sortMode !== 'none') this.reorderFeed(); } };
          const info = g.querySelector('.grp-info');
          if (info) info.onclick = (e) => { e.stopPropagation(); this.openGroupModal(gkey); };
          const clsEl = g.querySelector('.grp-cls');
          if (clsEl) clsEl.onclick = (e) => { e.stopPropagation(); this.openGroupModal(gkey); };
          this._srcGroups[gkey] = grp = { el: g, body: g.querySelector('.src-body'), count: 0, classes: new Set(), v2: true, verdict: null, kg: null, rag: null, pfClasses: {}, pfConfSum: {}, pfCtx: {}, pfKg: {} };
          this._feed.prepend(g);
        }
        grp.count++;
        grp.classes.add(r.class);
        grp.lastTs = Math.max(grp.lastTs || 0, r.ts || 0);
        // Track per-flow consensus: without a window override it is the arbiter's
        // final verdict (and the ATTACKS counter), so the group head follows it.
        const pfClass = r.class || 'Benign';
        grp.pfClasses[pfClass] = (grp.pfClasses[pfClass] || 0) + 1;
        grp.pfConfSum[pfClass] = (grp.pfConfSum[pfClass] || 0) + (r.conf || 0);
        // The dominant per-flow class's layer (context + KG brief) — the
        // modal's headline class — is tracked per class.
        if (r.context && !grp.pfCtx[pfClass]) grp.pfCtx[pfClass] = r.context;
        if (r.kg && !grp.pfKg[pfClass]) grp.pfKg[pfClass] = r.kg;
        grp.el.querySelector('.src-count').textContent = grp.count + ' flows';
        // Reset corroboration when the window verdict label changes.
        if (!grp.verdict || grp.verdict.label !== r.group.label) grp.corr = 0;
        grp.verdict = r.group;
        if (r.class === r.group.label && (r.conf || 0) >= this.ATTACK_CONF) grp.corr = (grp.corr || 0) + 1;
        grp.kg = grp.kg || r.group.kg;
        grp.rag = grp.rag || r.group.rag;
        this.renderGroupHead(grp);
        if (r.group.label) this._classes.add(r.group.label);
        if ((this._feedFilter === 'attack' && !pfAtk) || (this._feedFilter === 'benign' && pfAtk)
            || (this._clsFilter !== '__all' && r.class !== this._clsFilter)) { card.style.display = 'none'; }
        grp.body.prepend(card);
        // Remember this card's place inside its cohort for later restores.
        let grpEntry = this._feedOrder.find(e => e.el === grp.el);
        if (!grpEntry) grpEntry = this._trackFeedItem(grp.el, 'group', grp.body);
        grpEntry.cards.unshift(card);
        this._feedCount++;
        // Trim: v2 cohort groups share the display budget.
        const groups = Object.values(this._srcGroups);
        while (groups.length > this.getMaxCards() && groups[groups.length - 1].count > 1) {
          const old = groups.pop();
          old.el.remove();
          delete this._srcGroups[old.el.dataset.src];
        }
        if (this._groupMode === 'none') {
          while (this._feed.children.length > this.getMaxCards() + groups.length) {
            const last = this._feed.lastChild;
            if (last.classList.contains('src-group')) delete this._srcGroups[last.dataset.src];
            last.remove();
          }
        }
        this._pruneFeedOrder();
        if (r.kg_context || r.context) this._open.add(r._id);
        this.reapplyFilters();
        if (this._sortMode !== 'none') this.reorderFeed();
        return;
      }

      const rawKey = this._groupMode === 'src' ? r.src_ip : this._groupMode === 'dst' ? r.dst_ip : null;
      let groupKey = rawKey;
      if (groupKey) {
        const lastColon = groupKey.lastIndexOf(':');
        if (lastColon > 0 && /^\d+$/.test(groupKey.slice(lastColon + 1))) {
          groupKey = groupKey.slice(0, lastColon);
        }
      }
      if (groupKey) {
        const displayKey = groupKey.replace(/:\d+$/, '');
        if (!this._srcGroups[groupKey]) {
          const g = document.createElement('div');
          g.className = 'src-group';
          g.dataset.src = groupKey;
          const label = this._groupMode === 'src' ? 'from' : 'to';
          g.innerHTML = `<div class="src-head"><span class="src-caret">▶</span><span class="src-ip">${label} ${this.esc(displayKey)}</span><span class="src-count">1 flow</span><span class="grp-ts" data-ts=""></span><span class="src-classes"></span></div><div class="src-body"></div>`;
          g.querySelector('.src-head').onclick = () => { g.classList.toggle('open'); if (!g.classList.contains('open')) { this.scrollFeedTop(); if (this._sortMode !== 'none') this.reorderFeed(); } };
          this._srcGroups[groupKey] = { el: g, body: g.querySelector('.src-body'), count: 0, classes: new Set() };
          this._feed.prepend(g);
        }
        const grp = this._srcGroups[groupKey];
        grp.count++;
        grp.classes.add(r.class);
        grp.lastTs = Math.max(grp.lastTs || 0, r.ts || 0);
        grp.el.querySelector('.src-count').textContent = grp.count + ' flows';
        grp.el.querySelector('.src-classes').textContent = [...grp.classes].join(', ');
        const tsEl = grp.el.querySelector('.grp-ts');
        if (tsEl) {
          tsEl.dataset.ts = grp.lastTs ? String(grp.lastTs) : '';
          tsEl.textContent = grp.lastTs ? this.relTime(grp.lastTs) : '';
        }
        if (!this.passesFilter(r)) card.style.display = 'none';
        grp.body.prepend(card);
        // Record as loose so toggling grouping off restores the flat position.
        this._trackFeedItem(card, 'card');
      } else {
        if (!this.passesFilter(r)) card.style.display = 'none';
        this._feed.prepend(card);
        this._trackFeedItem(card, 'card');
      }

      this._feedCount++;

      if (this._groupMode !== 'none') {
        const groups = Object.values(this._srcGroups);
        while (groups.length > this.getMaxCards() && groups[groups.length - 1].count > 1) {
          const old = groups.pop();
          old.el.remove();
          delete this._srcGroups[old.el.dataset.src];
        }
      } else {
        while (this._feed.children.length > this.getMaxCards()) this._feed.lastChild.remove();
      }
      this._pruneFeedOrder();

      if (r.kg_context || r.context) this._open.add(r._id);
      this.reapplyFilters();
      if (this._sortMode !== 'none') this.reorderFeed();
    },

    makeCard(r) {
      const card = document.createElement('div');
      const conf = r.conf != null ? r.conf : 0;
      const v2Overrode = r.final_source && r.final_source !== 'per_flow';
      const atk = v2Overrode
        ? (r.class ? String(r.class).toLowerCase() !== 'benign' : !!r.is_attack)
        : !!r.is_attack;
      const confAtk = v2Overrode
        ? (atk && conf >= this.ATTACK_CONF)
        : (r.is_confident_attack != null ? r.is_confident_attack : (atk && conf >= this.ATTACK_CONF));

      let verdict, tagLabel;
      if (atk) {
        verdict = confAtk ? 'attack' : 'uncertain';
        tagLabel = verdict;
      } else {
        verdict = conf >= this.ATTACK_CONF ? 'benign' : 'uncertain benign';
        tagLabel = conf >= this.ATTACK_CONF ? 'benign' : 'uncertain';
      }
      card.className = 'card ' + verdict;
      // The server tallies ATTACKS/BENIGN from is_attack (the final verdict
      // under routing v2). Keep that bit on the card so the benign filter can
      // exclude unconfirmed attack guesses instead of treating them as benign.
      card.dataset.attack = String(r.is_attack != null ? !!r.is_attack : atk);

      const head = document.createElement('div');
      head.className = 'head';
      const nkev = r.kg && r.kg.kev ? r.kg.kev.length : 0;
      const nmit = r.kg && r.kg.mitigations ? r.kg.mitigations.length : 0;
      const hasDetail = !!(r.kg || r.kg_context || r.context);
      head.innerHTML =
        `<span class="cls"${hasDetail ? ' style="cursor:pointer;text-decoration:underline dotted;text-underline-offset:3px"' : ''}>${this.esc(r.class)}</span>
         <span class="tag">${tagLabel}</span>
         ${nmit ? `<span class="tag" style="background:rgba(46,194,126,.15);color:var(--benign)">${nmit} MIT</span>` : ``}
         ${nkev ? `<span class="tag" style="background:rgba(192,132,252,.15);color:var(--kev)">${nkev} KEV</span>` : ``}
         ${r.dual_model === 'tshark' ? `<span class="tag" style="background:rgba(77,159,255,.15);color:var(--accent)" title="Dual-model: the tshark model was more confident and its prediction was used">tshark</span>` : ``}
         <span class="conf">conf ${(conf * 100).toFixed(1)}%</span>
         <span class="tuple">${this.esc(this.tuple(r))}</span>
         <span class="ts" data-ts="${r.ts || ''}">${this.relTime(r.ts)}</span>
         ${hasDetail ? '<span class="caret" style="color:var(--accent)" title="Click class name for full details">ⓘ</span>' : '<span class="caret">▶</span>'}`;

      if (hasDetail) {
        const clsEl = head.querySelector('.cls');
        clsEl.addEventListener('click', e => { e.stopPropagation(); this.openClassModal(r); });
      }
      head.onclick = () => {
        if (hasDetail) {
          card.classList.toggle('open');
          card.classList.contains('open') ? this._open.add(r._id) : this._open.delete(r._id);
        }
      };
      card.appendChild(head);

      if (hasDetail) {
        const det = document.createElement('div');
        det.className = 'detail';
        det.innerHTML = '<div class="none">Click the class name above for full knowledge-graph &amp; RAG details.</div>';
        card.appendChild(det);
      }
      return card;
    },

    renderGroupHead(grp) {
      const v = grp.verdict;
      if (!v) return;
      // Use the arbiter's effective verdict so the head, alarm and filters match
      // the stats (a Benign window over counted attacks must not hide them).
      const eff = (typeof AciCore !== 'undefined' && AciCore.groupEffectiveVerdict)
        ? AciCore.groupEffectiveVerdict(grp, this.ATTACK_CONF)
        : { label: v.label, conf: v.conf || 0,
            atk: String(v.label).toLowerCase() !== 'benign', alarm: false,
            isFamily: false, hint: null, corroborated: (grp.corr || 0) > 0,
            overridden: false, agree: (grp.corr || 0) };
      const clsEl = grp.el.querySelector('.grp-cls');
      if (clsEl) {
        clsEl.textContent = (eff.alarm ? '⚠ ' : '') + eff.label;
        // "Not a counted attack" is not the same as "benign". A scan-family
        // relabel is display-only and unconfirmed, so it gets the same dim
        // uncertain treatment as an untrusted window suggestion -- never green.
        clsEl.style.color = eff.alarm ? 'var(--alert)'
          : ((eff.atk || eff.isFamily) ? 'var(--dim)' : 'var(--benign)');
        clsEl.onclick = (e) => { e.stopPropagation(); this.openGroupModal(grp.el.dataset.src); };
        clsEl.title = eff.hint
          || (eff.corroborated && !v.trusted
            ? 'Window model and the per-flow model agree on this class.' : '');
      }
      const confEl = grp.el.querySelector('.grp-conf');
      if (confEl) {
        if (!eff.atk && !eff.isFamily) confEl.textContent = '';
        else if (eff.alarm) {
          confEl.textContent = (eff.conf * 100).toFixed(0) + '%'
            + (eff.agree ? ` · ${eff.agree}/${grp.count} agree` : '');
        } else {
          // Both untrusted suggestions and scan-family relabels get the "*"
          // marker: the number is a suggestion, not a confirmed attack conf.
          confEl.textContent = (eff.conf * 100).toFixed(0) + '% *';
          confEl.title = eff.hint || 'Window-model suggestion only: the arbiter does not trust this verdict (untrusted class or conf < 0.85) and the per-flow calls do not confirm it.';
        }
      }
      grp.el.classList.toggle('grp-alarm', eff.alarm);
      const cntEl = grp.el.querySelector('.src-count');
      if (cntEl) cntEl.textContent = grp.count + ' flows';
      const tsEl = grp.el.querySelector('.grp-ts');
      if (tsEl) {
        const ts = grp.lastTs || 0;
        tsEl.dataset.ts = ts ? String(ts) : '';
        tsEl.textContent = ts ? this.relTime(ts) : '';
      }
      const stEl = grp.el.querySelector('.grp-stats');
      if (stEl) stEl.textContent = (v.n_srcs != null || v.pkt_rate != null)
        ? `${v.n_srcs ?? 0} src · ${this.fmt(v.pkt_rate)} pkt/s · ${v.span ?? ''}s win` : '';
      // Toast once per (group, effective label) when a confident alarm appears.
      if (eff.alarm && !grp._alarms) grp._alarms = new Set();
      if (eff.alarm && !grp._alarms.has(eff.label)) {
        grp._alarms.add(eff.label); this.showToast(eff.label, v.dst);
      }
    },

    passesFilter(r) {
      // The attacks chip follows the confident-attack tag shown on the card;
      // the benign chip excludes anything the server counted as an attack,
      // including unconfirmed guesses and display-only scan-family cohorts.
      const tagAttack = window.AciCore
        ? AciCore.attackTag(r)
        : (String(r.class).toLowerCase() !== 'benign' && (r.conf || 0) >= this.ATTACK_CONF);
      const countedAttack = r.is_attack != null ? !!r.is_attack : tagAttack;
      const eff = {
        is_attack: this._feedFilter === 'benign' ? countedAttack : tagAttack,
        class: r.class,
      };
      if (window.AciCore) return AciCore.passesFilter(eff, this._feedFilter, this._clsFilter);
      // Fallback when core.js is unavailable.
      if (this._feedFilter === 'attack' && !eff.is_attack) return false;
      if (this._feedFilter === 'benign' && eff.is_attack) return false;
      if (this._clsFilter !== '__all' && r.class !== this._clsFilter) return false;
      return true;
    },

    reapplyFilters() {
      const feed = this._feed;
      let visible = 0;
      // Walk nested cards too: cohort groups stay in the feed in flat mode, and
      // skipping them leaves children stuck at display:none after a filter clears.
      const allCards = feed.querySelectorAll('.card');
      allCards.forEach(function (card) {
        const cls = card.querySelector('.cls');
        const tag = card.querySelector('.tag');
        if (!cls || !tag) return;
        const classText = cls.textContent.trim();
        const tagAttack = (tag.textContent.trim() === 'attack');
        // Attack chip = confident tag; benign chip = not counted as an attack.
        // An "uncertain" attack guess belongs to neither filter.
        const countedAttack = card.dataset.attack === 'true';
        if (this._feedFilter === 'attack' && !tagAttack) { card.style.display = 'none'; return; }
        if (this._feedFilter === 'benign' && countedAttack) { card.style.display = 'none'; return; }
        if (this._clsFilter !== '__all' && classText !== this._clsFilter) { card.style.display = 'none'; return; }
        card.style.display = '';
        visible++;
      }.bind(this));

      let anyGroupVisible = false;
      Object.values(this._srcGroups).forEach(function (grp) {
        let anyVisible = false;
        grp.body.querySelectorAll('.card').forEach(c => { if (c.style.display !== 'none') anyVisible = true; });
        let show = anyVisible;
        if (!show && grp.verdict) {
          // A Benign window with confident per-flow attacks is still an ATTACK group.
          const eff = (typeof AciCore !== 'undefined' && AciCore.groupEffectiveVerdict)
            ? AciCore.groupEffectiveVerdict(grp, this.ATTACK_CONF) : null;
          if (eff) {
            if (this._feedFilter === 'attack' && eff.alarm) show = true;
            // A scan-family relabel is unconfirmed, not benign: neither the
            // attack nor the benign filter should claim it by itself.
            else if (this._feedFilter === 'benign' && !eff.atk && !eff.isFamily) show = true;
            if (!show && this._clsFilter !== '__all' && eff.label === this._clsFilter) show = true;
          } else {
            const v = grp.verdict;
            const atk = String(v.label).toLowerCase() !== 'benign';
            if (this._feedFilter === 'attack' && atk && (v.conf || 0) >= this.ATTACK_CONF && (v.trusted !== false || (grp.corr || 0) > 0)) show = true;
            else if (this._feedFilter === 'benign' && !atk) show = true;
            if (!show && this._clsFilter !== '__all' && v.label === this._clsFilter) show = true;
          }
        }
        if (!show && this._clsFilter !== '__all' && grp.classes.has(this._clsFilter)) show = true;
        grp.el.style.display = show ? '' : 'none';
        if (show) anyGroupVisible = true;
      }.bind(this));

      this._empty.style.display = (visible || anyGroupVisible) ? 'none' : 'block';
      // Badge shows the authoritative classified count, not the filtered count.
      document.getElementById('feedCount').textContent = (this._state.num_classified || 0) + ' flows';
    },

    // Record a new top-level item in insertion order. `unshift` matches the
    // `_feed.prepend()` addCard uses, so entry 0 is always the newest.
    _trackFeedItem(el, type, body) {
      const entry = { el, type, body: body || null, cards: type === 'group' ? [] : null };
      this._feedOrder.unshift(entry);
      return entry;
    },

    // Drop ledger entries whose DOM node was trimmed by the display budget.
    _pruneFeedOrder() {
      this._feedOrder = this._feedOrder.filter(e => {
        if (!e.el.isConnected) return false;
        if (e.type === 'group') e.cards = e.cards.filter(c => c.isConnected);
        return true;
      });
    },

    // Restore the canonical layout from the ledger: only top-level nodes move,
    // so cohort groups keep their cards and verdict; manual wrappers are dropped.
    _restoreDefaultOrder() {
      this._pruneFeedOrder();
      const frag = document.createDocumentFragment();
      this._feedOrder.forEach(e => {
        if (e.type === 'group') e.cards.forEach(c => e.body.appendChild(c));
        frag.appendChild(e.el);
      });
      this._feed.replaceChildren(frag);
      for (const k in this._srcGroups) {
        if (!this._srcGroups[k].el.isConnected) delete this._srcGroups[k];
      }
    },

    // Always start from the canonical layout so src -> dst -> none is
    // deterministic and verdict groups keep their cards/verdict.
    setGroupMode(mode) {
      this._groupMode = mode;
      const grpSrc = document.getElementById('grpSrc');
      const grpDst = document.getElementById('grpDst');
      if (grpSrc) grpSrc.classList.toggle('on', mode === 'src');
      if (grpDst) grpDst.classList.toggle('on', mode === 'dst');

      this._restoreDefaultOrder();
      const feed = this._feed;
      if (mode !== 'none') {
        // Only loose cards are re-bucketed; verdict-group cards stay nested.
        const cards = Array.from(feed.children).filter(c => c.classList.contains('card'));
        cards.forEach(card => {
          const tupleEl = card.querySelector('.tuple');
          if (!tupleEl) return;
          const parts = tupleEl.textContent.split('→').map(s => s.trim());
          const extractIp = s => {
            if (!s) return null;
            s = s.trim();
            const lc = s.lastIndexOf(':');
            if (lc > 0 && /^\d+$/.test(s.slice(lc + 1))) return s.slice(0, lc);
            return s;
          };
          const key = mode === 'src' ? extractIp(parts[0]) : extractIp(parts[1]);
          if (!key) return;
          if (!this._srcGroups[key]) {
            const g = document.createElement('div');
            g.className = 'src-group';
            g.dataset.src = key;
            const label = mode === 'src' ? 'from' : 'to';
            g.innerHTML = `<div class="src-head"><span class="src-caret">▶</span><span class="src-ip">${label} ${this.esc(key)}</span><span class="src-count">0 flows</span><span class="grp-ts" data-ts=""></span><span class="src-classes"></span></div><div class="src-body"></div>`;
            g.querySelector('.src-head').onclick = () => { g.classList.toggle('open'); if (!g.classList.contains('open')) { this.scrollFeedTop(); if (this._sortMode !== 'none') this.reorderFeed(); } };
            this._srcGroups[key] = { el: g, body: g.querySelector('.src-body'), count: 0, classes: new Set() };
            feed.prepend(g);
          }
          const grp = this._srcGroups[key];
          grp.count++;
          const cardTs = parseFloat(card.querySelector('.ts')?.dataset.ts || 0);
          if (cardTs) grp.lastTs = Math.max(grp.lastTs || 0, cardTs);
          const clsEl = card.querySelector('.cls');
          if (clsEl) grp.classes.add(clsEl.textContent.trim());
          grp.el.querySelector('.src-count').textContent = grp.count + ' flows';
          grp.el.querySelector('.src-classes').textContent = [...grp.classes].join(', ');
          const tsEl = grp.el.querySelector('.grp-ts');
          if (tsEl) {
            tsEl.dataset.ts = grp.lastTs ? String(grp.lastTs) : '';
            tsEl.textContent = grp.lastTs ? this.relTime(grp.lastTs) : '';
          }
          grp.body.prepend(card);
        });
      }
      if (this._sortMode !== 'none') this.reorderFeed();
      this.reapplyFilters();
      this.scrollFeedTop();
    },

    setSortMode(mode) {
      this._sortMode = mode;
      const sortTime = document.getElementById('sortTime');
      const sortCount = document.getElementById('sortCount');
      if (sortTime) sortTime.classList.toggle('on', mode === 'time');
      if (sortCount) sortCount.classList.toggle('on', mode === 'count');
      // Sort off keeps any active manual grouping: rebuild it from the ledger so
      // only the sort is removed.
      if (mode === 'none') {
        if (this._groupMode === 'none') this._restoreDefaultOrder();
        else this.setGroupMode(this._groupMode);
      } else this.reorderFeed();
      this.reapplyFilters();
    },

    // Reorder only top-level nodes so a group's cards and verdict survive sorting.
    reorderFeed() {
      if (this._sortMode === 'none') return;
      this._pruneFeedOrder();
      const feed = this._feed;
      const items = Array.from(feed.children)
        .filter(el => el.classList.contains('card') || el.classList.contains('src-group'))
        .map(el => {
          let newest = 0, count = 1;
          if (el.classList.contains('src-group')) {
            const grp = Object.values(this._srcGroups).find(g => g.el === el);
            count = grp ? grp.count : 1;
            el.querySelectorAll('.card').forEach(c => {
              const ts = parseFloat(c.querySelector('.ts')?.dataset.ts || 0);
              if (ts > newest) newest = ts;
            });
          } else {
            newest = parseFloat(el.querySelector('.ts')?.dataset.ts || 0);
          }
          return { el, newest, count };
        });
      if (!items.length) return;
      if (this._groupMode !== 'none' && Object.values(this._srcGroups).some(g => g.el.classList.contains('open'))) return;
      items.sort((a, b) => this._sortMode === 'time' ? (b.newest - a.newest) : (b.count - a.count));
      items.forEach(it => feed.appendChild(it.el));
      this.reapplyFilters();
    },

    clearFeed(displayOnly = false) {
      const feed = this._feed;
      feed.innerHTML = '';
      this._open.clear();
      this._feedCount = 0;
      this._empty.style.display = 'block';
      // Clear resets the local counters too (the handler also resets the server's
      // authoritative counters). last_flow_at is always reset because a stale
      // anchor would drop new cards.
      this._state.last_flow_at = 0;
      this._state.first_attack_at = null;
      if (!displayOnly) {
        this._state.num_classified = 0;
        this._state.num_attacks = 0;
        this._state.num_confident_attacks = 0;
        this._state.num_benign = 0;
        this._state.packets = 0;
        this._state.open_flows = 0;
      }
      document.getElementById('feedCount').textContent =
        (this._state.num_classified || 0) + ' flows';
      for (const k in this._srcGroups) delete this._srcGroups[k];
      this._feedOrder = [];
      this._seenClasses.clear();
      for (const k in this._classDetailCache) delete this._classDetailCache[k];
      this.scrollFeedTop();
      this.renderStats();
    },

    scrollFeedTop() {
      if (!this._feedWrap) return;
      this._feedWrap.scrollTop = 0;
      void this._feedWrap.offsetHeight; // force reflow
      requestAnimationFrame(() => { this._feedWrap.scrollTop = 0; });
    },

    getMaxCards() {
      return MAX_FEED_CARDS;
    },

    renderStats() {
      const state = this._state;
      const v2b = document.getElementById('v2Badge');
      if (v2b) v2b.style.display = state.routing_v2 ? '' : 'none';

      // Derive the strip values from the shared core (single source of truth).
      const st = window.AciCore ? AciCore.statsFromState(state)
        : { total: state.num_classified || 0, attacks: state.num_confident_attacks || 0,
            benign: state.num_benign || 0,
            rate: state.num_classified ? ((state.num_confident_attacks || 0) / state.num_classified * 100).toFixed(1) + '%' : '—',
            openFlows: state.open_flows || 0, packets: state.packets || 0,
            lowGuesses: Math.max(0, (state.num_attacks || 0) - (state.num_confident_attacks || 0)) };
      const confAtk = st.attacks;
      document.getElementById('sTotal').textContent = AciCore.fmt(st.total);
      const sAtk = document.getElementById('sAtk');
      sAtk.textContent = AciCore.fmt(confAtk);
      document.getElementById('sBen').textContent = AciCore.fmt(st.benign);
      document.getElementById('sRate').textContent = st.rate || '—';
      document.getElementById('sOpen').textContent = AciCore.fmt(st.openFlows);
      document.getElementById('sPkts').textContent = AciCore.fmt(st.packets);

      const raw = state.num_attacks || 0;
      if (confAtk > 0 && state.first_attack_at) {
        sAtk.title = confAtk + ' confident attack(s) since ' + this.relTime(state.first_attack_at)
          + (raw > confAtk ? '  (' + (raw - confAtk) + ' low-confidence attack guess(es) not counted)' : '');
      } else {
        sAtk.title = confAtk + ' confident attack(s)'
          + (raw > confAtk ? '  (' + (raw - confAtk) + ' low-confidence attack guess(es) not counted)' : '');
      }
      document.getElementById('sPkts').title = state.source === 'live'
        ? 'Packets sniffed off the wire'
        : 'Packets folded into flows (pcap file); 0 for CSV sources (rows are pre-aggregated flows, no per-packet count)';

      // Shadow comparison panel (server --shadow only; served output unaffected).
      const shPanel = document.getElementById('shadowPanel');
      if (shPanel) {
        const sh = state.shadow || {};
        shPanel.style.display = sh.enabled ? '' : 'none';
        if (sh.enabled) {
          document.getElementById('shDir').textContent = sh.dir ? sh.dir.split('/').pop() : '—';
          document.getElementById('shCompared').textContent = AciCore.fmt(sh.compared || 0);
          document.getElementById('shAgree').textContent = sh.compared
            ? ((sh.agree / sh.compared * 100).toFixed(1) + '%') : '—';
          document.getElementById('shFired').textContent = AciCore.fmt(sh.override_fired || 0);
          let top = '—';
          for (const [served, subs] of Object.entries(sh.disagreements || {})) {
            for (const [shadowCls, n] of Object.entries(subs)) {
              if (top === '—' || n > top.n) top = { n, text: served + ' → ' + shadowCls + ' (' + n + ')' };
            }
          }
          document.getElementById('shTop').textContent = top.text;
        }
      }

      const running = !!state.running;
      const paused = !!state.paused;
      const bStart = document.getElementById('btnStart');
      const bStop = document.getElementById('btnStop');
      if (bStart) { bStart.disabled = running; bStart.textContent = running ? 'Running…' : 'Start'; }
      if (bStop) { bStop.disabled = !running; bStop.textContent = running ? 'Stop' : 'Stopped'; }
      // Label, colour and action follow state.paused; snapshots resync it after reloads.
      const bPR = document.getElementById('btnPauseResume');
      if (bPR) {
        bPR.disabled = !running;
        bPR.style.display = running ? 'inline-block' : 'none';
        bPR.textContent = paused ? 'Resume' : 'Pause';
        bPR.title = paused ? 'Resume flow playback' : 'Pause flow playback';
        bPR.classList.toggle('pause', !paused);
        bPR.classList.toggle('resume', paused);
      }

      const pausedRow = document.getElementById('pausedRow');
      if (pausedRow) pausedRow.style.display = (state.running && state.paused) ? 'flex' : 'none';

      const loadingEl = document.getElementById('loading');
      if (loadingEl) {
        loadingEl.className = running ? 'loading active' : 'loading';
        const txtEl = loadingEl.querySelector('.loading-text');
        if (txtEl) txtEl.textContent = state.status || 'Processing…';
      }

      const clsFilter = document.getElementById('clsFilter');
      if (clsFilter) {
        for (const c of this._classes) {
          let opt = [...clsFilter.options].find(o => o.value === c);
          if (!opt && c !== 'Benign') { opt = new Option(c, c, false, false); clsFilter.appendChild(opt); }
        }
      }
    },

    showToast(cls, src) {
      if (!this._toastsEnabled) return;
      const c = document.getElementById('toastContainer');
      const el = document.createElement('div');
      el.className = 'toast-item';
      el.innerHTML = `<span class="t-cls">${this.esc(cls)}</span> detected <span class="t-src">from ${this.esc(src || '?')}</span>`;
      c.appendChild(el);
      setTimeout(() => {
        el.style.opacity = '0';
        el.style.transition = 'opacity .4s';
        setTimeout(() => el.remove(), 400);
      }, 5000);
    },

    trackConf(cls, conf) {
      if (!this._classDetailCache[cls]) this._classDetailCache[cls] = { rec: null, confs: [] };
      this._classDetailCache[cls].confs.push(conf);
      if (this._classDetailCache[cls].confs.length > 500) this._classDetailCache[cls].confs.shift();
    },

    openClassModal(r, opts = {}) {
      const modalOverlay = document.getElementById('modalOverlay');
      const modalBox = document.getElementById('modalBox');
      const key = opts.key || r.class;

      let entry = opts.entry || this._classDetailCache[key];
      if (!entry) entry = this._classDetailCache[key] = { rec: null, confs: [] };
      let rec = entry.rec;
      if (opts.forceRec || !rec || (!rec.context && r.context)) { rec = r; entry.rec = rec; }
      if (r.verdict) rec.verdict = r.verdict;
      if (r.hint) rec.hint = r.hint;
      if (!entry.confs.includes(r.conf)) entry.confs.push(r.conf);

      const verdict = rec.verdict || (rec.is_attack ? 'Attack' : 'Benign');
      let h = `<button class="close-btn" id="modalClose">✕ Close</button>`;
      h += `<h3>${this.esc(rec.class)}</h3>`;
      h += `<div class="modal-sub">${this.esc(verdict)} · ${((rec.conf || 0) * 100).toFixed(1)}% conf · shared across all ${this.esc(rec.class)} flows</div>`;
      if (rec.hint) {
        h += `<div class="modal-hint">${this.esc(rec.hint)}</div>`;
      }
      // The head's verdict, demoted: shown only when the group-level verdict
      // overrules it. The modal headline is the group-level verdict; the head
      // is one card's call, not the headline.
      if (rec.headLabel && rec.headLabel !== rec.class) {
        h += `<div class="modal-head">${this.esc(rec.headPrefix || 'Head')}: ${this.esc(rec.headLabel)} · ${((rec.headConf || 0) * 100).toFixed(1)}% conf${rec.headHint ? ' — ' + this.esc(rec.headHint) : ''}</div>`;
      }

      if (rec.kg) {
        if (rec.kg.tactics && rec.kg.tactics.length) {
          h += `<div class="sec"><h4>ATT&CK Tactics</h4><div class="chips">`;
          rec.kg.tactics.forEach(t => { h += `<span class="cchip atk">${this.esc(t)}</span>`; });
          h += `</div></div>`;
        }
        if (rec.kg.techniques && rec.kg.techniques.length) {
          h += `<div class="sec"><h4>Techniques</h4><div class="chips">`;
          rec.kg.techniques.forEach(t => { h += `<span class="cchip mit">${this.esc(t)}</span>`; });
          h += `</div></div>`;
        }
        if (rec.kg.mitigations && rec.kg.mitigations.length) {
          h += `<div class="sec"><h4>Profile Mitigations</h4><div class="chips">`;
          rec.kg.mitigations.forEach(t => { h += `<span class="cchip ben">${this.esc(t)}</span>`; });
          h += `</div></div>`;
        }
        if (rec.kg.attack_mitigations && rec.kg.attack_mitigations.length) {
          h += `<div class="sec"><h4>ATT&amp;CK Mitigations</h4><div class="chips">`;
          rec.kg.attack_mitigations.forEach(t => { h += `<span class="cchip ben">${this.esc(t)}</span>`; });
          h += `</div></div>`;
        }
        if (rec.kg.shared_classes && rec.kg.shared_classes.length) {
          h += `<div class="sec"><h4>Related Classes (shared technique)</h4><div class="chips">`;
          rec.kg.shared_classes.forEach(o => { h += `<span class="cchip dim" title="via ${this.esc(o.via || '')}">${this.esc(o.label)}${o.via ? ' · ' + this.esc(o.via) : ''}</span>`; });
          h += `</div></div>`;
        }
        if (rec.kg.kev && rec.kg.kev.length) {
          h += `<div class="sec kev"><h4>CISA KEV (Known Exploited Vulnerabilities)</h4><div class="chips">`;
          rec.kg.kev.forEach(k => { h += `<span class="cchip kev">${this.esc(k)}</span>`; });
          h += `</div></div>`;
        }
        if (rec.kg.cves && rec.kg.cves.length) {
          h += `<div class="sec kev"><h4>CVEs</h4><div class="chips">`;
          rec.kg.cves.forEach(c => { h += `<span class="cchip kev">${this.esc(c)}</span>`; });
          h += `</div></div>`;
        }
        if (rec.kg.weaknesses && rec.kg.weaknesses.length) {
          h += `<div class="sec kev"><h4>Weakness hotspots (CWE)</h4><div class="chips">`;
          rec.kg.weaknesses.forEach(w => { h += `<span class="cchip kev">${this.esc(w)}</span>`; });
          h += `</div></div>`;
        }
      }
      if (rec.context) {
        h += `<div class="sec"><h4>RAG Profile</h4><pre>${this.esc(rec.context)}</pre></div>`;
      } else if (!rec.briefWithheld) {
        h += `<div class="sec"><h4>RAG Profile</h4><div class="none">No RAG profile available for this class (may be blacklisted or undocumented).</div></div>`;
      }
      if (rec.kg_context) {
        h += `<div class="sec"><h4>KG Graph Brief</h4><pre>${this.esc(rec.kg_context)}</pre></div>`;
      }

      if (entry.confs.length >= 3) {
        const bins = [0, 0, 0, 0, 0];
        entry.confs.forEach(c => { const b = Math.min(4, Math.floor((c || 0) * 5)); bins[b]++; });
        const max = Math.max(...bins);
        const labels = ['0–20%', '20–40%', '40–60%', '60–80%', '80–100%'];
        h += `<div class="sec"><h4>Confidence Distribution (${entry.confs.length} flows)</h4><div class="chips">`;
        bins.forEach((b, i) => { if (b > 0) h += `<span class="cchip" title="${labels[i]}">${labels[i]}: ${b}</span>`; });
        h += `</div>`;
        h += `<div style="display:flex;gap:3px;align-items:flex-end;height:40px;margin-top:8px">`;
        bins.forEach((b, i) => {
          const pct = max ? Math.round(b / max * 100) : 0;
          h += `<div style="flex:1;background:var(--accent);opacity:${(0.3 + 0.7 * (b / max)).toFixed(3)};height:${pct}%;border-radius:3px 3px 0 0;min-height:2px" title="${labels[i]}: ${b} flows"></div>`;
        });
        h += `</div></div>`;
      }

      if (!rec.kg && !rec.context && !rec.kg_context) {
        h += `<div class="none">No enrichment available for this class.</div>`;
      }

      modalBox.innerHTML = h;
      modalOverlay.classList.add('open');
      document.getElementById('modalClose').onclick = () => this.closeClassModal();
    },

    closeClassModal() {
      const modalOverlay = document.getElementById('modalOverlay');
      if (modalOverlay) modalOverlay.classList.remove('open');
    },

    openGroupModal(key) {
      const grp = this._srcGroups[key];
      if (!grp || !grp.verdict) return;
      // Same effective verdict as the head, alarm and ATTACKS tile.
      const eff = AciCore.groupEffectiveVerdict(grp, this.ATTACK_CONF);
      if (!eff) return;
      const v = grp.verdict;
      // The modal headline is the head's verdict — the name on the card the
      // user clicked. The layer is the headline class's own layer (the
      // dominant per-flow class), not the window label's layer.
      const headLabel = eff.label;
      const headConf = eff.conf || 0;
      const headAtk = eff.atk || eff.isFamily;
      let pfLabel = null, pfN = 0;
      for (const [c, n] of Object.entries(grp.pfClasses || {})) {
        if (n > pfN) { pfN = n; pfLabel = c; }
      }
      const pfCtx = pfLabel ? grp.pfCtx[pfLabel] : null;
      const pfKg = pfLabel ? grp.pfKg[pfLabel] : null;
      // The headline class's layer is the dominant per-flow class's layer.
      // For the display-only family label there is no such class, so the
      // window label's layer (the group's own layer) is the only honest one.
      const useGroupLayer = !!eff.isFamily;
      const kg = useGroupLayer ? (grp.kg || null) : (pfKg || grp.kg || null);
      const context = useGroupLayer ? (grp.rag || null) : (pfCtx || grp.rag || null);
      // The window label (the group's window verdict) is demoted below the
      // headline whenever it differs from the head.
      const headDiffers = headLabel !== v.label;
      // Own cache entry so a stale per-flow rec cannot win; the histogram is
      // seeded from the dominant class's per-flow confidence tracking.
      const classEntry = pfLabel ? this._classDetailCache[pfLabel] : null;
      const groupKey = `group:${headLabel}`;
      let gEntry = this._classDetailCache[groupKey];
      if (!gEntry) gEntry = this._classDetailCache[groupKey] = { rec: null, confs: [] };
      const confs = new Set((classEntry && classEntry.confs) || []);
      confs.add(headConf);
      gEntry.confs = [...confs].slice(-500);
      this.openClassModal({
        class: headLabel,
        conf: headConf,
        is_attack: headAtk,
        // Headline verdict is the head's call; the scan-family relabel is a
        // display-only suggestion, not a confirmed attack.
        verdict: eff.isFamily ? 'Unconfirmed scan family (suggestion only)'
          : (eff.atk ? 'Attack' : 'Benign'),
        headLabel: headDiffers ? v.label : null,
        headConf: headDiffers ? (v.conf || 0) : null,
        headHint: headDiffers ? (eff.hint || null) : null,
        headPrefix: 'Window verdict',
        kg: kg,
        context: context,
        kg_context: null,
        briefWithheld: false,
      }, { key: groupKey, entry: gEntry, forceRec: true });
    },

    async pollSituation() {
      try {
        const s = await (await fetch('/api/situation?window=3600&min_conf=' + this._sitMinConf)).json();
        if (!s.enabled) {
          document.getElementById('sitBody').innerHTML = '<div class="muted">KG disabled (--no-kg).</div>';
          document.getElementById('pbBody').innerHTML = '<div class="muted">—</div>';
          return;
        }
        let h = '';
        if (s.tactics && s.tactics.length) {
          document.getElementById('sitWin').textContent = 'last 60m';
          const maxT = Math.max(...s.tactics.map(t => t.flows || 1));
          s.tactics.slice(0, 10).forEach(t => {
            const pct = Math.round((t.flows || 1) / maxT * 100);
            h += `<div class="tactic-bar"><div class="tb-top"><span class="tb-name">${this.esc(t.tactic)}</span><span class="tb-n">${this.fmt(t.flows)} flows · ${this.fmt(t.hosts)} hosts</span></div><div class="tb-track"><div class="tb-fill" style="width:${pct}%"></div></div></div>`;
          });
        } else {
          h = '<div class="muted">no active attack tactics in the window.</div>';
        }
        if (s.targeted && s.targeted.length) {
          h += '<div class="muted" style="margin-top:10px">top targeted hosts</div>';
          const maxTgt = Math.max(...s.targeted.map(t => t.flows || 1));
          h += '<table class="tgt-table">';
          s.targeted.slice(0, 6).forEach(t => {
            const pct = Math.round((t.flows || 1) / maxTgt * 100);
            h += `<tr><td class="tgt-host">${this.esc(t.host)}</td><td><div class="tgt-bar"><div class="tgt-bar-fill" style="width:${pct}%"></div></div></td><td class="tgt-n">${this.fmt(t.flows)}</td></tr>`;
          });
          h += '</table>';
        }
        if (s.subnets && s.subnets.length) {
          h += '<div class="muted" style="margin-top:10px">top targeted subnets</div>';
          const maxSub = Math.max(...s.subnets.map(t => t.flows || 1));
          h += '<table class="tgt-table">';
          s.subnets.slice(0, 6).forEach(t => {
            const pct = Math.round((t.flows || 1) / maxSub * 100);
            h += `<tr><td class="tgt-subnet">${this.esc(t.subnet)}</td><td><div class="tgt-bar"><div class="tgt-bar-fill" style="width:${pct}%"></div></div></td><td class="tgt-n">${this.fmt(t.flows)} · ${this.fmt(t.hosts || 0)} hosts</td></tr>`;
          });
          h += '</table>';
        }
        document.getElementById('sitBody').innerHTML = h;

        const p = await (await fetch('/api/playbooks?min_len=2')).json();
        document.getElementById('pbBody').innerHTML =
          (p.playbooks && p.playbooks.length)
            ? p.playbooks.slice(0, 8).map(x => `<div class="playbook">${this.esc((x.path || []).join(' → '))} <span style="color:var(--faint)">×${x.sessions}</span></div>`).join('')
            : '<div class="muted">— none yet —</div>';

        // Re-attach interactive KG handlers (innerHTML destroys prior listeners).
        this.attachTacticHandlers(document.getElementById('sitBody'));
        this.attachTargetedHandlers(document.getElementById('sitBody'));
        this.attachSubnetHandlers(document.getElementById('sitBody'));
        this.attachPlaybookHandlers(document.getElementById('pbBody'));
      } catch { /* ignore */ }
    },

    showTooltip(anchorEl, title, cypher, note) {
      const tooltip = document.getElementById('kgTooltip');
      const tipTitle = document.getElementById('kgTipTitle');
      const tipNote = document.getElementById('kgTipNote');
      if (!tooltip) return;
      if (tipTitle) tipTitle.textContent = title;
      // The full Cypher is too long for the tooltip box (it scrolls/cut-off);
      // show a short note of what the query retrieves. Click / ⌘Click still act
      // on the full query (copied / opened in Neo4j Browser).
      if (tipNote) tipNote.textContent = note || '';
      const rect = anchorEl.getBoundingClientRect();
      tooltip.style.left = Math.min(rect.left, window.innerWidth - 500) + 'px';
      tooltip.style.top = (rect.bottom + 5) + 'px';
      tooltip.classList.add('visible');
      tooltip.onclick = (e) => {
        if (!cypher) return;
        if (e.metaKey || e.ctrlKey) this.openNeo4jBrowser(cypher);
        else this.copyToClipboard(this.withDbUse(cypher));
      };
    },

    hideTooltip() {
      const tooltip = document.getElementById('kgTooltip');
      if (tooltip) tooltip.classList.remove('visible');
    },

    copyToClipboard(text) {
      if (!text) return;
      if (navigator.clipboard) {
        navigator.clipboard.writeText(text).then(() => this.flashCopied()).catch(() => this.fallbackCopy(text));
      } else {
        this.fallbackCopy(text);
      }
    },

    flashCopied() {
      const tip = document.getElementById('kgTipHint');
      if (!tip) return;
      tip.innerHTML = `✓ Copied — paste into Neo4j Browser (select <b>${this.esc(this._neo4jDb)}</b> db)`;
      setTimeout(() => {
        tip.innerHTML = `Click to copy · ⌘Click to open Neo4j Browser (select <b id="kgTipDbName">${this.esc(this._neo4jDb)}</b> db)`;
      }, 2500);
    },

    fallbackCopy(text) {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand('copy'); this.flashCopied(); } catch { /* ignore */ }
      document.body.removeChild(ta);
    },

    neo4jBrowserBase() {
      // Health reports an origin (http://host:7474). Accept a trailing slash or
      // a base already including /browser without producing /browser/browser.
      return this._neo4jBrowser.replace(/\/+$/, '').replace(/\/browser$/, '');
    },

    openNeo4jBrowser(cypher) {
      if (!cypher) return;
      // Neo4j Browser deep link: /browser?cmd=edit&arg=...&db=... (cmd=edit does not
      // auto-run). `db` only pre-fills the connection frame; Browser may stay on its
      // current DB, so withDbUse() embeds USE in the query to select the KG DB.
      const url = `${this.neo4jBrowserBase()}/browser?cmd=edit&arg=`
        + `${encodeURIComponent(this.withDbUse(cypher))}&db=${encodeURIComponent(this._neo4jDb)}`;
      window.open(url, '_blank');
    },

    withDbUse(cypher) {
      if (!cypher) return cypher;
      const q = String(cypher);
      if (!this._neo4jDb || /^\s*USE\b/i.test(q)) return q;
      return 'USE `' + String(this._neo4jDb).replace(/`/g, '``') + '`\n' + q;
    },

    buildPlaybookCypher(path) {
      if (!path || !path.length) return '';
      // Sessions are ordered :STEP edges to :AttackClass nodes (kg/store.py
      // SESSION_NODE_SPECS), not an s.steps list property.
      const escaped = path.map(p => `'${String(p).replace(/'/g, "\\'")}'`);
      const n = path.length;
      const target = `[${escaped.join(', ')}]`;
      // Slide a window of size n over ordered step names; matchFlags marks starts
      // equal to the playbook, the first becomes winStart, and its :STEP edges are
      // unwound for display.
      return `MATCH (s:Session)-[st:STEP]->(c:AttackClass)
WITH s, st, c ORDER BY s, st.step_idx
WITH s, collect({st: st, c: c, idx: st.step_idx, name: c.name}) AS seq,
       count(st) AS total
WHERE total >= ${n}
WITH s, seq, total,
     [i IN range(0, total - ${n}) | [j IN range(0, ${n - 1}) | seq[i + j].name] = ${target}] AS matchFlags
WHERE size([f IN matchFlags WHERE f]) > 0
WITH s, seq, total,
     head([i IN range(0, size(matchFlags) - 1) WHERE matchFlags[i] | i]) AS winStart
UNWIND [k IN range(winStart, winStart + ${n - 1}) | seq[k]] AS w
RETURN s, w.st AS step, w.c AS attack_class, w.idx AS step_idx, total AS total_steps
ORDER BY s, step_idx
LIMIT 200`;
    },

    // Extra graph context for the Neo4j Browser deep links. Return paths, not just
    // nodes: Browser's graph view only draws explicit relationship/path values.
    // Pattern comprehensions keep a technique's large CVE fan-out bounded.
    technicalContextCypher() {
      return `,
       [p = (t)<-[:MITIGATES]-(:Mitigation) | p][..5] AS mitigation_paths,
       [p = (t)<-[:HAS_COMPONENT]-(:CVE) | p][..8] AS cve_paths,
       [p = (t)<-[:HAS_COMPONENT]-(:CVE)-[:EXPLOITS]->(:CWE) | p][..8] AS weakness_paths`;
    },

    // Tactic-wide context: aggregate once before the flow MATCH so Browser always
    // draws the Mitigation/CVE/CWE nodes linked to the tactic, even when the first
    // 50 flow rows happen to use techniques with no direct CVE links.
    tacticContextCypher(tacticName) {
      const escaped = String(tacticName).replace(/'/g, "\\'");
      return `MATCH (tac:Tactic {name: '${escaped}'})
OPTIONAL MATCH pm = (tac)<-[:USES]-(:Technique)<-[:MITIGATES]-(:Mitigation)
WITH tac, collect(DISTINCT pm)[..5] AS mitigation_paths
OPTIONAL MATCH pc = (tac)<-[:USES]-(:Technique)<-[:HAS_COMPONENT]-(:CVE)
WITH tac, mitigation_paths, collect(DISTINCT pc)[..8] AS cve_paths
WITH tac, mitigation_paths, cve_paths, [p IN cve_paths | nodes(p)[2]] AS cve_nodes
OPTIONAL MATCH pw = (v:CVE)-[:EXPLOITS]->(:CWE)
WHERE v IN cve_nodes
WITH tac, mitigation_paths, cve_paths, collect(DISTINCT pw)[..8] AS weakness_paths
`;
    },

    buildTacticCypher(tacticName) {
      const since = Math.floor(Date.now() / 1000) - 3600;
      const context = this.tacticContextCypher(tacticName);
      if (this._flowModel === 'node') {
        return `${context}MATCH p = (h:Host)<-[:FROM]-(f:Flow)-[:PREDICTED_IN]->(c:AttackClass)-[:INSTANCE_OF]->(t:Technique)-[:USES]->(tac)
WHERE f.ts >= ${since}
RETURN p, mitigation_paths, cve_paths, weakness_paths
ORDER BY f.ts DESC
LIMIT 50`;
      }
      // Relationship model: the source anchors both the flow edge and the
      // per-host/class aggregate edge that connects the ATT&CK chain.
      return `${context}MATCH p = (h:Host)-[f:FLOWS_TO]->(victim:Host),
       q = (h)-[u:USED_CLASS {class: f.class}]->(c:AttackClass)-[:INSTANCE_OF]->(t:Technique)-[:USES]->(tac)
WHERE f.ts >= ${since}
RETURN p, q, mitigation_paths, cve_paths, weakness_paths
ORDER BY f.ts DESC
LIMIT 50`;
    },

    buildTargetedHostCypher(host, since = Math.floor(Date.now() / 1000) - 3600) {
      // The tactic chip is source-centric; this companion starts at a victim and
      // shows who attacked it. Two path patterns in one MATCH keep `f` bound
      // without a cross-MATCH join.
      const escaped = String(host).replace(/\\/g, '\\\\').replace(/'/g, "\\'");
      const ts = Math.floor(Number(since));
      if (this._flowModel === 'node') {
        return `MATCH p = (v:Host {ip: '${escaped}'})<-[:TO]-(f:Flow)-[:FROM]->(attacker:Host),
       q = (f)-[:PREDICTED_IN]->(c:AttackClass)-[:INSTANCE_OF]->(t:Technique)-[:USES]->(tac:Tactic)
WHERE f.ts >= ${ts}
RETURN p, q${this.technicalContextCypher()}
ORDER BY f.ts DESC
LIMIT 50`;
      }
      return `MATCH p = (attacker:Host)-[f:FLOWS_TO]->(v:Host {ip: '${escaped}'}),
       q = (v)-[u:TARGETED_BY {class: f.class}]->(c:AttackClass)-[:INSTANCE_OF]->(t:Technique)-[:USES]->(tac:Tactic)
WHERE f.ts >= ${ts}
RETURN p, q${this.technicalContextCypher()}
ORDER BY f.ts DESC
LIMIT 50`;
    },

    attachTacticHandlers(container) {
      if (!container) return;
      container.querySelectorAll('.tactic, .tactic-bar').forEach(el => {
        const nameEl = el.querySelector('.name') || el.querySelector('.tb-name');
        const name = nameEl ? nameEl.textContent.trim() : '';
        const stats = el.querySelector('.n') || el.querySelector('.tb-n');
        const statsText = stats ? stats.textContent.trim() : '';
        if (!name) return;
        // Scope with the CURRENT health DB at interaction time so tactics rendered
        // before /api/health don't stick to the default `neo4j` database.
        const cypher = this.buildTacticCypher(name);
        el.addEventListener('mouseenter', () => this.showTooltip(el, `Tactic: ${name} (${statsText})`, this.withDbUse(cypher),
          "Cypher over the last hour: every flow predicted into this tactic's techniques, with the attack classes and the tactic's linked mitigations, CVEs and CWEs."));
        el.addEventListener('mouseleave', () => this.hideTooltip());
        el.addEventListener('click', e => {
          e.stopPropagation();
          if (!cypher) return;
          if (e.metaKey || e.ctrlKey) this.openNeo4jBrowser(cypher);
          else this.copyToClipboard(this.withDbUse(cypher));
        });
      });
    },

    attachTargetedHandlers(container) {
      if (!container) return;
      container.querySelectorAll('.tgt-host').forEach(el => {
        const host = el.textContent.trim();
        if (!host) return;
        // Built once per render; DB scoping happens at hover/click time so a
        // late /api/health poll cannot leave the query on the default database.
        const cypher = this.buildTargetedHostCypher(host);
        el.title = 'Click to copy Cypher · ⌘/Ctrl-click to open in Neo4j Browser';
        el.style.cursor = 'pointer';
        el.addEventListener('mouseenter', () =>
          this.showTooltip(el, `Targeted host: ${host}`, this.withDbUse(cypher),
            "Cypher over the last hour: who attacked this host, with the predicted classes, techniques and tactics, plus their mitigations, CVEs and CWEs."));
        el.addEventListener('mouseleave', () => this.hideTooltip());
        el.addEventListener('click', e => {
          e.stopPropagation();
          if (e.metaKey || e.ctrlKey) this.openNeo4jBrowser(cypher);
          else this.copyToClipboard(this.withDbUse(cypher));
        });
      });
    },

    buildSubnetCypher(subnet, since = Math.floor(Date.now() / 1000) - 3600) {
      // Start at the Subnet node and show every flow into its hosts plus the
      // ATT&CK chain, so the rollup is explorable instead of a dead-end number.
      const escaped = String(subnet).replace(/\\/g, '\\\\').replace(/'/g, "\\'");
      const ts = Math.floor(Number(since));
      if (this._flowModel === 'node') {
        return `MATCH p = (attacker:Host)<-[:FROM]-(f:Flow)-[:TO]->(v:Host)-[:BELONGS_TO]->(sn:Subnet {name: '${escaped}'}),
       q = (f)-[:PREDICTED_IN]->(c:AttackClass)-[:INSTANCE_OF]->(t:Technique)-[:USES]->(tac:Tactic)
WHERE f.ts >= ${ts}
RETURN p, q${this.technicalContextCypher()}
ORDER BY f.ts DESC
LIMIT 50`;
      }
      return `MATCH p = (attacker:Host)-[f:FLOWS_TO]->(v:Host)-[:BELONGS_TO]->(sn:Subnet {name: '${escaped}'}),
       q = (v)-[u:TARGETED_BY {class: f.class}]->(c:AttackClass)-[:INSTANCE_OF]->(t:Technique)-[:USES]->(tac:Tactic)
WHERE f.ts >= ${ts}
RETURN p, q${this.technicalContextCypher()}
ORDER BY f.ts DESC
LIMIT 50`;
    },

    attachSubnetHandlers(container) {
      if (!container) return;
      container.querySelectorAll('.tgt-subnet').forEach(el => {
        const subnet = el.textContent.trim();
        if (!subnet) return;
        const cypher = this.buildSubnetCypher(subnet);
        el.title = 'Click to copy Cypher · ⌘/Ctrl-click to open in Neo4j Browser';
        el.style.cursor = 'pointer';
        el.addEventListener('mouseenter', () =>
          this.showTooltip(el, `Targeted subnet: ${subnet}`, this.withDbUse(cypher),
            "Cypher over the last hour: all traffic into this subnet's hosts, with the predicted classes, techniques and tactics."));
        el.addEventListener('mouseleave', () => this.hideTooltip());
        el.addEventListener('click', e => {
          e.stopPropagation();
          if (e.metaKey || e.ctrlKey) this.openNeo4jBrowser(cypher);
          else this.copyToClipboard(this.withDbUse(cypher));
        });
      });
    },

    attachPlaybookHandlers(container) {
      if (!container) return;
      container.querySelectorAll('.playbook').forEach(el => {
        const text = el.textContent.replace(/×\d+$/, '').trim();
        const path = text.split('→').map(s => s.trim().toLowerCase().replace(/[^a-z0-9]/g, ''));
        const sessions = (el.textContent.match(/×(\d+)/) || [])[1] || '?';
        const cypher = this.buildPlaybookCypher(path);  // scoped with the live DB on interaction
        el.addEventListener('mouseenter', () => this.showTooltip(el, `Playbook: ${text} (×${sessions} sessions)`, this.withDbUse(cypher),
          "Cypher: attack sessions whose step sequence matches this playbook, unwound into their steps."));
        el.addEventListener('mouseleave', () => this.hideTooltip());
        el.addEventListener('click', e => {
          e.stopPropagation();
          if (!cypher) return;
          if (e.metaKey || e.ctrlKey) this.openNeo4jBrowser(cypher);
          else this.copyToClipboard(this.withDbUse(cypher));
        });
      });
    },

    relTime(ts) {
      if (!ts) return '';
      const d = Math.max(0, Math.floor(Date.now() / 1000 - ts));
      if (d < 5) return 'now';
      if (d < 60) return d + 's';
      if (d < 3600) return Math.floor(d / 60) + 'm';
      return Math.floor(d / 3600) + 'h';
    },

    fmt(n) {
      if (n == null) return '0';
      return Number(n).toLocaleString();
    },

    esc(s) {
      if (s == null) return '';
      const div = document.createElement('div');
      div.textContent = String(s);
      return div.innerHTML;
    },

    port(s) {
      if (!s) return '';
      const lc = s.lastIndexOf(':');
      if (lc > 0 && /^\d+$/.test(s.slice(lc + 1))) return s.slice(0, lc);
      return s;
    },

    tuple(r) {
      const src = r.src_ip ? (r.src_port ? `${r.src_ip}:${r.src_port}` : r.src_ip) : '?';
      const dst = r.dst_ip ? (r.dst_port ? `${r.dst_ip}:${r.dst_port}` : r.dst_ip) : '?';
      return `${src} → ${dst}`;
    },
  };
}
