"""Stateful application object for the web console."""

import argparse
import asyncio
import json
import os
import threading
import time
from pathlib import Path

import pandas as pd

import run_live_flows as RLF  # noqa: E402  (reused pipeline)
from data_prep.routing import SCAN_DISPLAY_CLASS, scan_family_fires  # noqa: E402

from gui.helpers import (  # noqa: E402
    EVENT_LOOP,
    DUAL_MODEL,
    DUAL_MODEL_MARGIN,
    ATTACK_CONF_THRESHOLD,
)

class App:
    """Holds the model, calibrator, enricher, KG engine, and worker/broadcast plumbing."""

    def __init__(self, args):
        self.args = args
        # Keep the original CLI choice so a PCAP run does not force scapy on a
        # user who explicitly selected another model set.
        args._cli_model_set = args.model_set  # "auto", "tshark", "scapy", or "expanded"
        # Reassembled wire flows (pcap/live) need the scapy model; tshark-derived
        # CSV flows need tshark. Expanded (tshark + payload features) is explicit.
        if args.model_set == "auto":
            args.model_set = "scapy" if args.source in ("pcap", "live") else "tshark"
        self.model_set = args.model_set
        self.model, self.label_mapping, self.scaler, self.vocab_sizes, \
            self.cat_cols, self.numeric_cols = RLF.load_model_artifacts(args)
        # Tshark/expanded use their 10-class fit. Scapy uses its own 13-class
        # per-class fit (calibrate_scapy.py, saved beside the scapy artifacts);
        # the uniform T=8 dict is only a fallback when that file is missing.
        if args.calibration and self.model_set in ("tshark", "expanded"):
            self.calibrator = RLF.load_calibrator()
        elif args.calibration and self.model_set == "scapy":
            self.calibrator = RLF.load_scapy_calibrator(
                getattr(args, "scapy_model_dir", None))
        else:
            self.calibrator = {"type": "temperature",
                               "temperature": RLF.SCAPY_FALLBACK_TEMP}
        # Load tshark at startup for ICMP flows (which need its "ICMP Flood"
        # class) so it is ready even if the server started on CSV.
        self.tshark_model = None
        self.tshark_label_mapping = None
        self.tshark_scaler = None
        self.tshark_vocab_sizes = None
        self.tshark_cat_cols = None
        self.tshark_numeric_cols = None
        self.tshark_cat_mappings = None
        # The legacy scapy set has no "ICMP Flood" class, so ICMP needs tshark.
        _tshark_model_path = str(RLF.ARTIFACTS / "flow_model" / "intrusion_detection_model.pth")
        _tshark_scaler_path = str(RLF.ARTIFACTS / "flow_model" / "scaler.pkl")
        _tshark_vocab_path = str(RLF.ARTIFACTS / "flow_model" / "vocab_sizes.pkl")
        _tshark_label_path = str(RLF.ARTIFACTS / "flow_model" / "label_mapping.pkl")
        _tshark_cat_map_path = str(RLF.ARTIFACTS / "flow_model" / "category_mapping.pkl")
        if all(Path(f).exists() for f in [
                _tshark_model_path, _tshark_scaler_path, _tshark_vocab_path,
                _tshark_label_path, _tshark_cat_map_path]):
            _tshark_args = argparse.Namespace(
                model=_tshark_model_path,
                scaler=_tshark_scaler_path,
                vocab=_tshark_vocab_path,
                label_mapping=_tshark_label_path,
                category_mapping=_tshark_cat_map_path,
                source="csv",
                model_set="tshark",
                calibration=True,
                coded_inputs=False,
                scapy_model_dir=str(RLF.SCAPY_BASELINE_MODEL_DIR),
            )
            try:
                _tmodel, _tlm, _tscaler, _tvocab, _tcat_cols, _tnum_cols = \
                    RLF.load_model_artifacts(_tshark_args)
                self.tshark_model = _tmodel
                self.tshark_label_mapping = _tlm
                self.tshark_scaler = _tscaler
                self.tshark_vocab_sizes = _tvocab
                self.tshark_cat_cols = _tcat_cols
                self.tshark_numeric_cols = _tnum_cols
                import joblib
                self.tshark_cat_mappings = joblib.load(_tshark_cat_map_path)
                print(f"[gui] tshark model (10-class) loaded for hybrid ICMP routing")
            except Exception as e:
                print(f"[gui] tshark model load failed (non-fatal): {e!r}")
                self.tshark_model = None
        else:
            print(f"[gui] tshark model files not all present at startup, hybrid routing unavailable")
        self.enricher = RLF.make_enricher(args)
        self.kg_graph = self._load_kg(args)
        # Drop per-run KG nodes so old "active tactics" do not linger; the
        # static KG (tactics, classes, mitigations, CVEs) is untouched.
        if self.kg_graph is not None:
            try:
                n = self.kg_graph.clear_flow_artifacts()
                total = sum(n.values())
                if total:
                    print(f"[gui] cleared {total} stale KG flow nodes on startup "
                          f"({', '.join(f'{k}={v}' for k, v in n.items() if v)})")
            except Exception as e:  # additive; never fatal
                print(f"[gui] clear_flow_artifacts failed (non-fatal): {e!r}")

        self.params = self._build_params(args)
        # Track the CSV and PCAP files separately: a browser upload replaces the
        # active `file`, but returning to CSV must restore the corpus, not the
        # staged pcap (see _file_for_source).
        self.params["csv_file"] = (self.params.get("file")
                                   if args.source == "csv"
                                   else getattr(args, "file_opt", None))
        self.params["pcap_file"] = (self.params.get("file")
                                    if args.source == "pcap" else None)
        self.params["pcap_display"] = (Path(self.params["pcap_file"]).name
                                       if self.params["pcap_file"] else None)
        # Snapshot startup params so Play resumes the home source after a PCAP
        # run mutates params.
        self._home_params = dict(self.params)
        self._home_args_source = args.source
        self._home_model_set = self.model_set

        # Deployed routing: 13-class scapy per-flow + dst-mirror window + flood gate.
        # Default ON; --no-routing-v2 leaves only per-flow inference.
        self._routing_v2 = bool(getattr(args, "routing_v2", True))
        self._windower = None
        self._mirror_model = None
        self._is_cnn_mirror = False
        self._arbiter = None
        self._routing_cfg: dict = {}
        _rc_path = getattr(args, "routing_config", None)
        if _rc_path and Path(_rc_path).exists():
            try:
                import json
                self._routing_cfg = json.loads(Path(_rc_path).read_text())
                print(f"[gui] routing config: {Path(_rc_path).name} "
                      f"(trusted={self._routing_cfg.get('trusted_classes')}, "
                      f"threshold={self._routing_cfg.get('mirror_threshold')})")
            except Exception as e:
                print(f"[gui] routing config {_rc_path} unreadable ({e!r}); "
                      f"using routing.py defaults")
        self._group_kg_cache: dict = {}
        self._group_rag_seen: set = set()
        if self._routing_v2:
            try:
                from data_prep.window_mirror import load_window_mirror
                from data_prep.routing import (MirrorWindower, RouteArbiter,
                                               TRUSTED_OVERRIDE_CLASSES_MIRROR,
                                               MIRROR_OVERRIDE_THRESHOLD)
                _m = load_window_mirror(args.routing_v2_model)
                self._mirror_model = _m
                self._is_cnn_mirror = RLF.is_cnn_mirror(_m)
                # Live path: at most one mirror model call per dst per this
                # many seconds; between calls the token build and the model
                # call are skipped and the card shows the last verdict (a
                # slightly stale suggestion). Group meta stays fresh.
                self._windower = MirrorWindower(
                    _m,
                    model_call_interval_s=float(self._routing_cfg.get(
                        "windower_call_interval_s", 0.5)),
                )
                self._arbiter = RouteArbiter(
                    trusted=set(self._routing_cfg.get("trusted_classes",
                                                      TRUSTED_OVERRIDE_CLASSES_MIRROR)),
                    mirror_threshold=float(self._routing_cfg.get(
                        "mirror_threshold", MIRROR_OVERRIDE_THRESHOLD)),
                )
                print(f"[gui] routing v2 enabled: dst-mirror window model "
                      f"({Path(args.routing_v2_model).name}, {_m.n_class} classes) + "
                      f"trusted-set gate + flood gate (window layer: pcap/live sources)")
            except Exception as e:
                self._routing_v2 = False
                self._windower = None
                self._arbiter = None
                print(f"[gui] --routing-v2: mirror model unavailable ({e!r}); "
                      f"continuing without the window layer")

        # Flood/scan detection gate. Tuned values come from the routing
        # config when present; --flood-gate-window/--min-flows are the fallback.
        self._flood_gate = None
        if getattr(args, "flood_gate", False) or self._routing_v2:
            from data_prep.flood_gate import FloodGate, FloodGateConfig
            _gate_cfg = self._routing_cfg.get("gate") or {}
            _gw = float(_gate_cfg.get("window_s", getattr(args, "flood_gate_window", 30.0)))
            _gm = int(_gate_cfg.get("min_flows", getattr(args, "flood_gate_min_flows", 50)))
            self._flood_gate = FloodGate(FloodGateConfig(window_s=_gw, min_flows=_gm))
            print(f"[gui] flood gate enabled (window={_gw}s, min_flows={_gm})")

        self.clients: set = set()
        self.state = {
            "running": False,
            "source": args.source,
            # Surfaced by /api/health so the console can show which file is
            # staged (a CLI pcap has no browser file-picker state to display).
            "staged_file": (Path(args.file).name
                            if args.source in ("pcap", "csv") and args.file else None),
            # Effective flow cap for the run; kept here (and mirrored into
            # params by every start route) so /api/state, /ws snapshots and
            # /api/health all report the same number.
            "num_flows": args.num_flows or None,
            "num_classified": 0,
            "num_attacks": 0,
            "num_confident_attacks": 0,
            "num_benign": 0,
            "packets": 0,
            "open_flows": 0,
            "started_at": None,
            "last_flow_at": None,
            "error": None,
            "status": "",
        }
        self._stop = threading.Event()
        self._user_stopped = False  # set the instant the user clicks Stop (see stop())
        self._paused = False  # pause/resume flag (separate from _stop)
        # A run generation token. Every worker records the generation it was
        # started with; late publishes from a worker that failed to exit are
        # ignored once a newer run has begun. Without this, a slow daemon that
        # outlives the 5s join can keep appending to _ring and the counters.
        self._run_gen = 0
        # Guards the authoritative counters and the client replay ring so a
        # Clear click on the HTTP thread cannot race a worker's _tally().
        self._stats_lock = threading.RLock()
        self._tls = threading.local()
        self._thread: "threading.Thread | None" = None  # NOT self._worker: Thread auto-sets a _worker attr
        self._buffer: list = []
        self._ring: list = []   # recent flows, replayed to late-joining clients
        self._session_buffer: list = []  # flows accumulated for session creation
        self._session_flush_interval = 100  # call ingest_sessions every N flows
        self._session_errs = 0  # consecutive ingest_sessions failures (for logging)
        # Batch graph-flow writes: one graph session per flow was too costly.
        # The bounded buffer flushes every N flows and once at run end.
        self._kg_flow_buffer: list = []
        self._kg_flow_flush_interval = 50
        self._kg_flow_buffer_max = 5000
        self._kg_flow_errs = 0  # consecutive ingest_flows failures (for logging)
        self._load_shadow(args)

    def _load_shadow(self, args):
        """Load the shadow model + ARP gate for side-by-side comparison.

        Shadow is strictly observational: the served model is untouched and
        shadow results are only logged/counted. Any load failure disables
        shadow (never fatal to the console).
        """
        self.shadow_enabled = False
        self.shadow = None
        self._arp_acc = None
        self._arp_gate = None
        self._shadow_log = []
        self._shadow_feature_order = None
        self.state["shadow"] = {
            "enabled": False, "dir": None, "compared": 0, "agree": 0,
            "disagreements": {}, "override_fired": 0, "gate_evals": 0,
        }
        if not getattr(args, "shadow", False):
            return
        try:
            import joblib
            shadow_dir = getattr(args, "shadow_model_dir", None) \
                or str(RLF.ARTIFACTS / "scapy_cnn_v44_perfile")
            sargs = argparse.Namespace(scapy_model_dir=shadow_dir)
            model, label_mapping, scaler, vocab_sizes, cat_cols, numeric_cols = \
                RLF.load_scapy_artifacts(sargs)
            cat_map_path = RLF._scapy_layout(shadow_dir) / "cat_mappings.pkl"
            cat_mappings = joblib.load(cat_map_path)
            gate = RLF.load_arp_gate()
            if gate is None:
                print(f"[gui] --shadow requested but no ARP gate artifact at "
                      f"{RLF.ARP_GATE_PATH}; shadow disabled")
                return
            manifest_path = RLF.ARP_GATE_PATH.with_name("arp_gate_manifest.json")
            if manifest_path.exists():
                self._shadow_feature_order = json.load(open(manifest_path)).get("features")
            self.shadow = {"model": model, "label_mapping": label_mapping,
                           "scaler": scaler, "cat_cols": cat_cols,
                           "numeric_cols": numeric_cols, "cat_mappings": cat_mappings,
                           "dir": shadow_dir}
            self._arp_gate = gate
            self._arp_acc = RLF.ArpGateAccumulator()
            self.shadow_enabled = True
            print(f"[gui] shadow mode ON: {shadow_dir} (served model unchanged)")
        except Exception as e:
            print(f"[gui] --shadow requested but shadow load failed ({e}); continuing without shadow")
            self.shadow = None
        self.state["shadow"] = {
            "enabled": self.shadow_enabled,
            "dir": self.shadow["dir"] if self.shadow else None,
            "compared": 0, "agree": 0, "disagreements": {},
            "override_fired": 0, "gate_evals": 0,
        }

    def _arp_tap(self, pkt):
        """Feed one packet to the shadow ARP gate accumulator (shadow only)."""
        if self.shadow_enabled and self._arp_acc is not None:
            self._arp_acc.observe(pkt)

    def _shadow_compare(self, df, served_recs, neutral, clip_z):
        """Compare the shadow model + ARP override against served predictions.

        Observational only: served recs are returned untouched. The live
        "capture" for the ARP gate is the interval since the previous
        inference batch (the flush window). Override is applied identically
        to both models, for comparison only.
        """
        if not self.shadow_enabled or self.shadow is None or not served_recs:
            return
        try:
            feats = self._arp_acc.features()
            self._arp_acc.reset()
            order = self._shadow_feature_order or list(feats)
            gate_prob = float(self._arp_gate.predict_proba([[feats[k] for k in order]])[0][1])
            fired = gate_prob >= RLF.ARP_GATE_THRESHOLD
            s = self.shadow
            shadow_recs = RLF.predict_chunk(
                df, s["model"], s["label_mapping"], s["scaler"],
                s["cat_cols"], s["numeric_cols"], quiet=True,
                cat_mappings=s["cat_mappings"], coded_inputs=False,
                neutral_cols=neutral, clip_z=clip_z, calibrator=None)
            if len(shadow_recs) != len(served_recs):
                print(f"[gui/shadow] rec count mismatch served={len(served_recs)} "
                      f"shadow={len(shadow_recs)}; skipping batch comparison")
                return
            sh = self.state["shadow"]
            sh["gate_evals"] += 1
            sh["override_fired"] += int(fired)
            for srec, hrec in zip(served_recs, shadow_recs):
                served_cls = "ARP Spoofing" if fired else srec.get("class", "")
                shadow_cls = "ARP Spoofing" if fired else hrec.get("class", "")
                sh["compared"] += 1
                if served_cls == shadow_cls:
                    sh["agree"] += 1
                else:
                    sh["disagreements"].setdefault(served_cls, {})[shadow_cls] = \
                        sh["disagreements"].get(served_cls, {}).get(shadow_cls, 0) + 1
                self._shadow_log.append({"served": served_cls, "shadow": shadow_cls,
                                         "gate_prob": round(gate_prob, 4), "fired": fired})
            if len(self._shadow_log) > 1000:
                del self._shadow_log[:-1000]
        except Exception as e:  # shadow must never break served inference
            print(f"[gui/shadow] comparison failed ({e}); served output unaffected")

    def _load_kg(self, args):
        if not args.kg:
            return None
        # Keep the built KG (append flow rows at runtime) rather than rebuilding.
        os.environ.setdefault("KG_REBUILD", "0")
        # Prefer Neo4j when reachable, else embedded Kuzu; KG_ENGINE forces a
        # backend explicitly (see kg.store.get_engine).
        try:
            from kg.store import GraphIntegrator, get_engine
            engine = get_engine()
            if engine is None:  # neither backend available (get_engine reported why)
                return None
            g = GraphIntegrator(
                engine,
                flow_model=getattr(args, "flow_model", None),
                dual_write=getattr(args, "dual_write", None),
            )
            backend = type(engine).__name__
            extra = f" ({engine.uri})" if hasattr(engine, "uri") else ""
            print(f"[gui] knowledge graph loaded (--kg) via {backend}{extra}.")
            return g
        except Exception as e:  # KG is additive; never fatal
            print(f"[gui] --kg requested but unavailable ({e}); continuing without KG.")
            return None

    def _build_params(self, args):
        # Categorical maps live with each model (tshark: category_mapping.pkl;
        # scapy: cat_mappings.pkl beside its weights).
        if self.model_set == "scapy":
            cat_map_path = RLF._scapy_layout(getattr(args, "scapy_model_dir", None)
                                             or RLF.SCAPY_MODEL_DIR) / "cat_mappings.pkl"
        else:
            cat_map_path = Path(args.category_mapping)
        cat_mappings = None
        if args.source in ("pcap", "live") or not args.coded_inputs:
            if cat_map_path.exists():
                import joblib
                cat_mappings = joblib.load(cat_map_path)
        return {
            "source": args.source,
            "file": args.file,
            "interface": args.interface,
            "bpf_filter": args.filter,
            "seconds": args.seconds,
            "cat_mappings": cat_mappings,
            "coded_inputs": args.coded_inputs,
            "neutral_cols": RLF.PCAP_NEUTRAL_COLS,
            "clip_z": RLF.PCAP_CLIP_Z,
            "num_flows": args.num_flows or None,
        }

    async def broadcast(self, msg: dict):
        if not self.clients:
            return
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_text(json.dumps(msg))
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    def push_async(self, coro):
        """Schedule a coroutine on the event loop from a worker thread."""
        if EVENT_LOOP.loop is None or EVENT_LOOP.loop.is_closed():
            # No client has connected yet, so the broadcast cannot be delivered;
            # state is updated and sent on attach. Close the coroutine to avoid
            # a "never awaited" warning.
            try:
                coro.close()
            except Exception:
                pass
            if not getattr(self, "_push_lost_warned", False):
                self._push_lost_warned = True
                print("[gui] push_async: no event loop (no ws client connected); "
                      "broadcast dropped — state updated server-side, clients will "
                      "see it on (re)connect", flush=True)
            return
        try:
            asyncio.run_coroutine_threadsafe(coro, EVENT_LOOP.loop)
        except RuntimeError:
            try:
                coro.close()
            except Exception:
                pass

    def stats(self):
        """Return the current state dict (synchronous — callable from worker thread)."""
        s = dict(self.state)
        s["clients"] = len(self.clients)
        # Report the effective state: false the instant Stop is clicked, so a
        # client reloading mid-drain does not replay the history ring.
        s["running"] = self.state["running"] and not self._user_stopped
        s["paused"] = self._paused
        s["routing_v2"] = bool(self._routing_v2)
        return s

    def _snapshot(self, **extra):
        """One canonical snapshot shape for every broadcast and /ws attach.

        All consumers see the same derived fields, preventing disagreements about
        whether a run is stopped or paused.
        """
        snap = self.stats()
        if extra:
            snap.update(extra)
        return snap

    def _owns_run(self):
        """True when the calling thread belongs to the current run generation."""
        return getattr(self._tls, "gen", None) == self._run_gen

    def _run_inference(self, df, coded_inputs=None):
        """Run one ``predict_chunk`` call off the event loop.

        ``coded_inputs`` lets the CSV worker override the startup default after
        probing the actual file; pcap/live leave it None and keep the params value.
        """
        a = self.params
        coded = a["coded_inputs"] if coded_inputs is None else coded_inputs
        # The run handlers set state["source"] last, so prefer it over params
        # and args when deciding whether pcap preprocessing applies.
        _src = (self.state.get("source")
                or a.get("source")
                or getattr(self.args, "source", None))
        pcap_like = _src in ("pcap", "live")
        neutral, clip_z = RLF._pcap_neutral_clip(self.args)

        # Route all flows through scapy when it has "ICMP Flood"; tshark
        # mislabels reassembled ICMP flows. The hybrid path remains only for
        # older scapy sets that lack that class.
        scapy_has_icmp = "ICMP Flood" in set(self.label_mapping.values())
        use_tshark_hybrid = (pcap_like
                              and self.tshark_model is not None
                              and not df.empty
                              and not scapy_has_icmp)
        if use_tshark_hybrid:
            print(f"[gui/_run_inference] tshark hybrid (scapy lacks ICMP Flood): pcap_like={pcap_like} (src={_src!r})")
            return self._route_inference(df, neutral, clip_z, a)
        print(f"[gui/_run_inference] scapy path: model={self.model_set} ({len(self.label_mapping)} classes, has_icmp={scapy_has_icmp}), pcap_like={pcap_like} (src={_src!r})")
        # Missing payload columns are zero-filled (neutral after scaling) so the
        # expanded model also runs on CSVs without payload features.
        if self.model_set == "expanded":
            for col in RLF.FLOW_PAYLOAD_COLS:
                if col not in df.columns:
                    df[col] = 0.0
        recs = RLF.predict_chunk(
            df, self.model, self.label_mapping, self.scaler,
            self.cat_cols, self.numeric_cols,
            enricher=self.enricher,
            quiet=True,
            cat_mappings=a["cat_mappings"],
            coded_inputs=coded,
            neutral_cols=neutral if pcap_like else None,
            clip_z=clip_z if pcap_like else 0.0,
            calibrator=self.calibrator,
            kg_graph=self.kg_graph,
            stop_check=lambda: self._stop.is_set(),
        )
        if self.shadow_enabled and pcap_like:
            self._shadow_compare(df, recs, neutral, clip_z)
        return recs

    def _predict_scapy(self, df, a, neutral, clip_z):
        """Run the scapy model on a chunk of reassembled flows."""
        return RLF.predict_chunk(
            df, self.model, self.label_mapping,
            self.scaler, self.cat_cols, self.numeric_cols,
            enricher=self.enricher,
            quiet=True,
            cat_mappings=a["cat_mappings"],
            coded_inputs=a["coded_inputs"],
            neutral_cols=neutral,
            clip_z=clip_z,
            calibrator={"type": "temperature",
                        "temperature": RLF.SCAPY_FALLBACK_TEMP},
            kg_graph=self.kg_graph,
            stop_check=lambda: self._stop.is_set(),
        )

    def _predict_tshark(self, df, a, neutral, clip_z):
        """Run the tshark model with its own artifacts and pre-fit calibrator.

        Neutral columns and clipping limit the mismatch on scapy-reassembled flows.
        """
        tshark_cal = RLF.load_calibrator()
        return RLF.predict_chunk(
            df, self.tshark_model, self.tshark_label_mapping,
            self.tshark_scaler, self.tshark_cat_cols,
            self.tshark_numeric_cols,
            enricher=self.enricher,
            quiet=True,
            cat_mappings=self.tshark_cat_mappings,
            coded_inputs=False,
            neutral_cols=neutral,
            clip_z=clip_z,
            calibrator=tshark_cal,
            kg_graph=self.kg_graph,
            stop_check=lambda: self._stop.is_set(),
        )

    def _merge_dual(self, scapy_results, tshark_results):
        """Keep the higher-confidence result per flow, with a margin for tshark."""
        # The models may drop different rows, so positional pairing would
        # misalign flows; fall back to the primary scapy results only.
        if len(scapy_results) != len(tshark_results):
            for r in scapy_results:
                r["dual_model"] = "scapy"
            return scapy_results
        out = []
        for srec, trec in zip(scapy_results, tshark_results):
            if (trec["conf"] - srec["conf"]) >= DUAL_MODEL_MARGIN:
                merged = dict(trec)
                merged["dual_model"] = "tshark"
                out.append(merged)
            else:
                merged = dict(srec)
                merged["dual_model"] = "scapy"
                out.append(merged)
        return out

    def _route_inference(self, df, neutral, clip_z, a):
        """Route ICMP to tshark and TCP/UDP to scapy, preserving row order.

        With DUAL_MODEL, TCP/UDP also get a tshark second opinion.
        """
        icmp_mask = df["Src Port"].isna()
        if icmp_mask.any():
            icmp_df = df.loc[icmp_mask]
            tcp_udp_mask = ~icmp_mask
            tcp_udp_df = df.loc[tcp_udp_mask] if tcp_udp_mask.any() else None
            tshark_cal = RLF.load_calibrator()
            icmp_results = RLF.predict_chunk(
                icmp_df, self.tshark_model, self.tshark_label_mapping,
                self.tshark_scaler, self.tshark_cat_cols,
                self.tshark_numeric_cols,
                enricher=self.enricher,
                quiet=True,
                cat_mappings=self.tshark_cat_mappings,
                coded_inputs=False,
                neutral_cols=neutral,
                clip_z=clip_z,
                calibrator=tshark_cal,
                kg_graph=self.kg_graph,
                stop_check=lambda: self._stop.is_set(),
            )
            if tcp_udp_df is not None and not tcp_udp_df.empty:
                scapy_results = self._predict_scapy(tcp_udp_df, a, neutral, clip_z)
                if DUAL_MODEL and self.tshark_model is not None:
                    tshark_results = self._predict_tshark(tcp_udp_df, a, neutral, clip_z)
                    tcp_udp_results = self._merge_dual(scapy_results, tshark_results)
                else:
                    for r in scapy_results:
                        r["dual_model"] = "scapy"
                    tcp_udp_results = scapy_results
                icmp_indices = set(icmp_df.index)
                result_map = {}
                icmp_iter = iter(icmp_results)
                tcp_iter = iter(tcp_udp_results)
                for idx in df.index:
                    if idx in icmp_indices:
                        result_map[idx] = next(icmp_iter)
                    else:
                        result_map[idx] = next(tcp_iter)
                return [result_map[idx] for idx in df.index]
            else:
                return icmp_results
        else:
            # All TCP/UDP — scapy primary (+ tshark second opinion if enabled).
            scapy_results = self._predict_scapy(df, a, neutral, clip_z)
            if DUAL_MODEL and self.tshark_model is not None:
                tshark_results = self._predict_tshark(df, a, neutral, clip_z)
                return self._merge_dual(scapy_results, tshark_results)
            for r in scapy_results:
                r["dual_model"] = "scapy"
            return scapy_results

    def _worker(self):
        """Classify flows from the chosen source in a daemon thread, off the event loop."""
        a = self.params
        gen = self._run_gen
        self._tls.gen = gen
        self._buffer = []
        self._ring = []
        _src = a.get("source") or "?"
        _f = a.get("file") or "?"
        print(f"[gui/worker] starting source={_src}, file={_f}, model_set={self.model_set}, gen={gen}", flush=True)
        try:
            if a["source"] == "csv":
                self._run_csv(a)
            elif a["source"] == "pcap":
                self._run_pcap(a)
            else:
                self._run_live(a)
            self._set("running", False)
            # Flush short runs whose buffers never reached their interval.
            self._flush_kg_flows()
            if getattr(self, "_session_buffer", None) and self.kg_graph:
                try:
                    n_sess = self.kg_graph.ingest_sessions(
                        self._session_buffer[:],
                        confidence_floor=0.5,
                        group_key="src_ip",
                        run_id=str(int(time.time())),
                    )
                    if n_sess:
                        print(f"[gui/kg] final sessions: {len(n_sess)}")
                except Exception as e:
                    self._session_errs += 1
                    print(f"[gui/kg] final ingest_sessions failed: {e!r}")
            self._set("status", "")
            # A stale worker that outlived its join must not publish a terminal
            # snapshot over the newer run's state.
            if self._owns_run():
                self.push_async(self.broadcast(
                    {"type": "done", "data": self._snapshot()}))
        except Exception as e:  # noqa: BLE001
            import traceback
            print(f"[gui] worker error: {e!r}")
            traceback.print_exc()
            # If a pcap run crashed mid-consume, release the producer's
            # back-pressure wait so it exits instead of spinning.
            if getattr(self, "_pcap_consumer_gone", None) is not None:
                self._pcap_consumer_gone.set()
            if not self._owns_run():
                return
            self._set("error", str(e))
            self._set("running", False)
            self._set("status", "")
            # Send a FULL snapshot with the error, not just {"error": ...}. A
            # partial message left the console believing the dead run was
            # still running (Start stuck on "Running...", Pause/Stop live).
            snap = self._snapshot()
            self.push_async(self.broadcast({"type": "error", "data": snap}))

    def _set(self, key, val):
        self.state[key] = val

    def _bump(self, key, amount=1):
        """Thread-safe counter increment (worker threads + HTTP reset share this)."""
        with self._stats_lock:
            self.state[key] = int(self.state.get(key) or 0) + int(amount)

    def _push_snapshot(self):
        """Broadcast the current state to all connected clients."""
        if not self._owns_run():
            return  # stale worker from a superseded run
        self.push_async(self.broadcast(
            {"type": "snapshot", "data": self._snapshot()}))

    def _run_csv(self, a):
        df = pd.read_csv(a["file"])  # full frame; test_data.csv (245k rows) fits in memory
        # test_data.csv holds training-time embedding codes, not raw ports. Probe
        # the file once (not per row) so the CSV path does not double-encode them
        # through category_mapping.pkl. An explicit --coded-inputs still forces
        # pass-through; auto-detection only fills in the default.
        coded = bool(a.get("coded_inputs")) or RLF.detect_coded_inputs(
            df, self.cat_cols, a.get("cat_mappings"))
        print(f"[gui/_run_csv] {Path(a['file']).name}: categorical inputs "
              f"{'already codes (pass-through)' if coded else 'raw values (mapped)'}")
        # Use the value from state (updated by /api/start) if present,
        # otherwise fall back to the CLI default in a["num_flows"].
        cap = self.state.get("num_flows") or a["num_flows"]
        seen = 0
        # Process one flow at a time (like live capture). This gives the most
        # granular pause/resume checkpointing and real-time stats updates.
        for start in range(0, len(df)):
            if self._stop.is_set():
                break
            if cap and seen >= cap:
                break
            recs = self._run_inference(df.iloc[start:start + 1].reset_index(drop=True),
                                       coded_inputs=coded)
            for rec in recs:
                while self._paused and not self._stop.is_set():
                    time.sleep(0.1)  # paused: stay alive, don't process
                if self._stop.is_set():
                    break
                self._publish(rec)
                seen += 1
                if cap and seen >= cap:
                    break
                # Playback speed: throttle per-flow for CSV/PCAP replay.
                # Only applies when a speed is set (None = unlimited).
                # Use a fixed-interval approach: sleep until 1/speed seconds have
                # elapsed since the last flow, so the effective rate matches the
                # slider even when inference/KG time exceeds the sleep time.
                speed = self.state.get("playback_speed")
                if speed is not None and speed > 0:
                    target_dt = 1.0 / speed
                    now = time.time()
                    elapsed = now - self._last_flow_ts
                    if elapsed < target_dt:
                        time.sleep(target_dt - elapsed)
                    self._last_flow_ts = time.time()
                self.push_async(self.broadcast({"type": "snapshot",
                                                "data": self._snapshot(_chunk_start=start)}))

    def _run_pcap(self, a):
        """Process a pcap with a producer/consumer split so inference starts before parsing ends.

        Stop is checked between batches and individual flows.
        """
        import queue as _queue
        fpath = a.get("file")
        fsize = Path(fpath).stat().st_size
        print(f"[gui/_run_pcap] opening {fpath} ({fsize:,} bytes)")
        include_payload = self.model_set == "expanded"
        include_payload_bytes = (RLF.is_cnn_model(getattr(self, "model", None))
                                 or getattr(self, "_is_cnn_mirror", False))
        self._set("status", f"Reassembling flows from {fsize:,}-byte capture…")
        self._push_snapshot()

        # GUI flow-count input (set by /api/start) takes precedence over the
        # CLI default — same pattern as _run_csv/_run_live.
        cap = self.state.get("num_flows") or a["num_flows"]

        flow_q = _queue.Queue(maxsize=200)  # bounded: back-pressures the producer
        _SENTINEL = object()
        # Set when the consumer has left the loop (cap reached / stop / done):
        # a producer blocked back-pressuring must then drop rows and exit
        # instead of spinning on a queue nobody drains.
        _consumer_gone = threading.Event()
        self._pcap_consumer_gone = _consumer_gone

        def _qput(row):
            """Queue a row, blocking until space or a stop/consumer-exit signal."""
            while not (self._stop.is_set() or _consumer_gone.is_set()):
                try:
                    flow_q.put(row, timeout=1.0)
                    return
                except _queue.Full:
                    continue

        def _producer():
            try:
                reas = RLF.FlowReassembler(
                    on_flush=_qput,
                    include_payload=include_payload,
                    include_payload_bytes=include_payload_bytes,
                )
                # Flush as capture time advances: handle() closes a flow only
                # when its next packet arrives >60s later, so dense captures
                # would emit nothing until EOF. Throttle: flush_stale is O(open flows).
                _last_flush_t = None
                for pkt in RLF.iter_packets(fpath):
                    if self._stop.is_set():
                        break
                    self._arp_tap(pkt)
                    reas.handle(pkt)
                    t = reas.last_t
                    if t is not None and (
                            _last_flush_t is None or t - _last_flush_t >= 5.0):
                        reas.flush_stale(t)
                        _last_flush_t = t
                reas.flush_stale(reas.last_t or 0.0)
                reas.flush_all()
            except Exception as e:
                print(f"[gui/_run_pcap] producer error: {e!r}")
            finally:
                # Sentinel with the same guards: never block forever on a
                # full queue whose consumer is gone.
                while not (self._stop.is_set() or _consumer_gone.is_set()):
                    try:
                        flow_q.put(_SENTINEL, timeout=1.0)
                        break
                    except _queue.Full:
                        continue

        prod_thread = threading.Thread(target=_producer, daemon=True)
        prod_thread.start()

        BATCH = 10
        seen = 0
        total = cap if cap else None  # None = unknown until producer finishes
        t0 = time.time()

        while True:
            if self._stop.is_set():
                print(f"[gui/_run_pcap] stopped by user after {seen} flows")
                break
            if cap and seen >= cap:
                print(f"[gui/_run_pcap] reached flow cap of {cap}")
                break

            batch = []
            producer_done = False
            while len(batch) < BATCH:
                if self._stop.is_set():
                    break
                try:
                    item = flow_q.get(timeout=0.5)
                except _queue.Empty:
                    if not prod_thread.is_alive():
                        producer_done = True
                        break
                    continue
                if item is _SENTINEL:
                    producer_done = True
                    break
                batch.append(item)
                if cap and seen + len(batch) >= cap:
                    break

            if not batch and producer_done:
                break  # queue empty and producer finished

            if batch:
                # Update the gate before inference, from the raw flow dict;
                # it tracks per-endpoint sliding windows.
                if self._flood_gate is not None:
                    for fi, flow in enumerate(batch):
                        self._flood_gate.update(flow, flow_id=seen + fi)

                recs = self._run_inference(pd.DataFrame(batch))
                for ri, rec in enumerate(recs):
                    if self._stop.is_set():
                        break
                    while self._paused and not self._stop.is_set():
                        time.sleep(0.05)  # short sleep: responsive pause
                    if self._stop.is_set():
                        break
                    # v2's arbiter includes the gate as L3, so the inline
                    # override below runs only when v2 is off.
                    self._apply_v2(rec, batch[ri], seen + ri)
                    # Safety net for cardinality attacks the per-flow model
                    # cannot see.
                    if self._flood_gate is not None and not self._routing_v2:
                        flow_id = seen + ri
                        if self._flood_gate.is_flagged(flow_id):
                            orig_class = rec.get("class", "")
                            if orig_class == "Benign" or orig_class == "benign":
                                rec["class"] = "Flood/Scan"
                                rec["conf"] = max(rec.get("conf", 0.0), 0.90)
                                rec["calibrated"] = rec["conf"]
                                rec["_flood_gate"] = True
                    pk = int(rec.get("Total Fwd Packet") or 0) + int(rec.get("Total Bwd packets") or 0)
                    if pk:
                        self._bump("packets", pk)
                    self._publish(rec)
                    seen += 1
                    if cap and seen >= cap:
                        break
                    speed = self.state.get("playback_speed")
                    if speed is not None and speed > 0:
                        target_dt = 1.0 / speed
                        now = time.time()
                        elapsed = now - self._last_flow_ts
                        if elapsed < target_dt:
                            time.sleep(target_dt - elapsed)
                        self._last_flow_ts = time.time()

            if total:
                self._set("status", f"Processing {seen}/{total:,} flows…")
            else:
                self._set("status", f"Processing {seen:,} flows…")
            self._push_snapshot()

            if seen % 500 == 0 and seen > 0:
                print(f"[gui/_run_pcap] processed {seen} flows "
                      f"({time.time() - t0:.0f}s elapsed)", flush=True)

            if producer_done and flow_q.empty():
                break  # all flows consumed

        # Any exit path must release the producer's back-pressure wait so it
        # exits instead of spinning on an undrained queue.
        _consumer_gone.set()
        self._set("status", "")
        self._push_snapshot()
        print(f"[gui/_run_pcap] done: processed {seen} flows in {time.time() - t0:.1f}s", flush=True)

    def _run_live(self, a):
        from scapy.all import sniff
        include_payload = self.model_set == "expanded"
        include_payload_bytes = (RLF.is_cnn_model(getattr(self, "model", None))
                                 or getattr(self, "_is_cnn_mirror", False))
        reas = RLF.FlowReassembler(on_flush=self._live_flush,
                                   include_payload=include_payload,
                                   include_payload_bytes=include_payload_bytes)
        sniff_kwargs = {"timeout": 1.0}
        iface = a["interface"] or RLF.detect_default_interface()
        if iface:
            sniff_kwargs["iface"] = iface
        if a["bpf_filter"]:
            sniff_kwargs["filter"] = a["bpf_filter"]
        print(f"[gui/_run_live] starting: iface={iface!r} filter={a.get('bpf_filter')!r} "
              f"model_set={self.model_set} seconds={a.get('seconds')!r} "
              f"num_flows_cap={self.state.get('num_flows') or a.get('num_flows')!r} "
              f"(uid={os.getuid() if hasattr(os, 'getuid') else '?'})", flush=True)
        t0 = time.time()
        _last_snap_t = 0.0  # throttle the live stats snapshot to ~1/s
        while not self._stop.is_set():
            while self._paused and not self._stop.is_set():
                time.sleep(0.1)  # paused: stay alive, don't capture
            batch = sniff(**sniff_kwargs)
            for pkt in batch:
                self._bump("packets", 1)
                self._arp_tap(pkt)
                reas.handle(pkt)
            reas.flush_stale(time.time())
            if self._buffer:
                self._consume_rows(self._buffer[:], a)
                self._buffer.clear()
            self._set("open_flows", len(reas.open_flows))
            # The console updates header counters only from snapshot/done
            # messages, so push one every second during live capture.
            _now = time.time()
            if _now - _last_snap_t >= 1.0:
                self._push_snapshot()
                _last_snap_t = _now
            cap = self.state.get("num_flows") or a["num_flows"]
            if cap and self.state["num_classified"] >= cap:
                break
            if a["seconds"] and (time.time() - t0) >= a["seconds"]:
                break
        # Flush still-open flows only on a natural cap: with KG enabled each
        # flow costs several round-trips, which made Stop appear to hang.
        # Discard them on a manual stop.
        if not self._stop.is_set():
            reas.flush_all()
            if self._buffer:
                self._consume_rows(self._buffer[:], a)
                self._buffer.clear()

    def _live_flush(self, row):
        self._buffer.append(row)

    def _consume_rows(self, rows, a):
        if not rows:
            return
        # Update the flood gate for each flow (live path).
        if self._flood_gate is not None:
            base_id = self.state.get("num_classified", 0)
            for fi, flow in enumerate(rows):
                self._flood_gate.update(flow, flow_id=base_id + fi)

        recs = self._run_inference(pd.DataFrame(rows))
        for ri, rec in enumerate(recs):
            if self._stop.is_set():
                break  # honor Stop mid-batch (the live path buffers many flows)
            # v2's arbiter includes the gate, so skip the inline override.
            self._apply_v2(rec, rows[ri], self.state.get("num_classified", 0) + ri)
            if self._flood_gate is not None and not self._routing_v2:
                base_id = self.state.get("num_classified", 0)
                flow_id = base_id + ri
                if self._flood_gate.is_flagged(flow_id):
                    orig_class = rec.get("class", "")
                    if orig_class in ("Benign", "benign"):
                        rec["class"] = "Flood/Scan"
                        rec["conf"] = max(rec.get("conf", 0.0), 0.90)
                        rec["calibrated"] = rec["conf"]
                        rec["_flood_gate"] = True
            self._publish(rec)

    def _enrich_kg(self, rec, cls: str | None = None):
        """Attach structured KG detail (tactics, KEV, mitigations) for the console.

        ``cls`` selects the lookup class; routing v2 uses it for the group verdict.
        """
        c = cls if cls is not None else rec["class"]
        if self.kg_graph is None or c.lower() == "benign":
            return None
        try:
            b = self.kg_graph.class_brief(c)
        except Exception as e:
            print(f"[gui/kg] class_brief raised: {e!r}")
            return None
        if not b:
            print(f"[gui/kg] class_brief({c!r}) returned None")
            return None
        if not hasattr(self, "_kg_debug_count"):
            self._kg_debug_count = 0
        if self._kg_debug_count < 3:
            self._kg_debug_count += 1
            print(f"[gui/kg] class={rec['class']!r} brief: "
                  f"found={b.get('found')} has_value={b.get('has_value')} "
                  f"tactics={len(b.get('tactics') or [])} "
                  f"techniques={len(b.get('techniques') or [])} "
                  f"mitigations={len(b.get('mitigations') or [])} "
                  f"kev={len(b.get('kev') or [])} "
                  f"cves={len(b.get('cves') or [])} "
                  f"weaknesses={len(b.get('weaknesses') or [])} "
                  f"attack_mitigations={len(b.get('attack_mitigations') or [])} "
                  f"shared={len(b.get('shared_classes') or [])}")
        if not (b.get("found") and b.get("has_value")):
            return None
        return {
            "label": b.get("label") or c,
            "tactics": [t.get("tactic") for t in b["tactics"] if t.get("tactic")][:6],
            "techniques": [t.get("technique") for t in b["techniques"] if t.get("technique")][:8],
            "mitigations": [m.get("mitigation") for m in b["mitigations"] if m.get("mitigation")][:5],
            "attack_mitigations": [m.get("mitigation") for m in b.get("attack_mitigations") or []
                                   if m.get("mitigation")][:5],
            "cves": [c.get("cve") for c in b.get("cves") or [] if c.get("cve")][:8],
            "weaknesses": [f"{w.get('cwe')} ×{w.get('cves')}"
                           for w in b.get("weaknesses") or [] if w.get("cwe")][:6],
            "shared_classes": [
                {"label": c.get("other_label"), "dataset": c.get("other_dataset"),
                 "via": c.get("shared_technique")}
                for c in b["shared_classes"][:8]
            ],
            "kev": [k.get("cve") for k in b["kev"] if k.get("cve")][:8],
        }

    def _apply_v2(self, rec: dict, flow: dict, flow_id: int):
        """Add routing v2's final verdict fields to one flow.

        The per-flow class/conf stay untouched: the card shows the model's own
        call while the group card carries the window alarm.
        """
        if not self._routing_v2 or self._windower is None:
            return
        _src = (self.state.get("source")
                or self.params.get("source")
                or getattr(self.args, "source", None))
        if _src not in ("pcap", "live"):
            return  # the mirror is calibrated on scapy-reassembled flows;
                     # tshark-derived CSV rows are OOD for the window layer
        window = self._windower.add_flow(flow)
        gate_flagged = bool(self._flood_gate.is_flagged(flow_id)) if self._flood_gate else False
        r = self._arbiter.route(rec.get("class", ""), rec.get("conf", 0.0),
                                 window, gate_flagged)
        rec["final_class"] = r["final_class"]
        rec["final_conf"] = r["final_conf"]
        rec["final_source"] = r["final_source"]
        rec["group"] = r["group"]
        # Opt-in family verdict: an untrusted scan sub-type is reported as the
        # family, which affects the ATTACKS stat and the card colour.
        w_label = window.get("label") if window else None
        w_conf = float(window.get("conf") or 0.0) if window else 0.0
        if scan_family_fires(rec.get("class", ""), w_label, w_conf, self._routing_cfg):
            rec["final_class"] = SCAN_DISPLAY_CLASS
            rec["final_conf"] = w_conf
            rec["final_source"] = "scan_family"
            g0 = r["group"]
            if g0 is not None:
                # Mark the shared group as a trusted alarm so every flow in
                # the cohort renders the red group head.
                g0["label"] = SCAN_DISPLAY_CLASS
                g0["conf"] = w_conf
                g0["trusted"] = True
        g = r["group"]
        if g is None or g["label"].lower() == "benign" or self._stop.is_set():
            return
        # Cache one KG brief and RAG hit per (group, label); the group card
        # owns the alarm context.
        key = (g["key"], g["label"])
        if self.kg_graph is not None:
            gkg = self._group_kg_cache.get(key)
            if gkg is None:
                gkg = self._enrich_kg({"class": g["label"]}, g["label"])
                self._group_kg_cache[key] = gkg  # caches misses too
            if gkg:
                g["kg"] = gkg
        if self.enricher is not None and key not in self._group_rag_seen:
            self._group_rag_seen.add(key)
            try:
                en = self.enricher.enrich_prediction(g["label"], g["conf"])
                if en.get("rag_triggered") and en.get("enriched_context"):
                    g["rag"] = en["enriched_context"]
            except Exception:
                pass  # additive; never fatal

    def _publish(self, rec):
        """Emit one classified flow to all connected clients and tally it."""
        if not self._owns_run():
            return  # superseded worker: never mutate the new run's counters
        rec = dict(rec)
        if self._routing_v2 and "final_class" in rec:
            # The ATTACKS stat follows the arbiter's final verdict while the
            # card keeps the per-flow model's class/conf.
            fcls = rec["final_class"]
            fconf = float(rec.get("final_conf", 0.0))
            rec["is_attack"] = fcls != "Benign"
            rec["is_confident_attack"] = bool(
                rec["is_attack"] and fconf >= ATTACK_CONF_THRESHOLD)
        else:
            rec["is_attack"] = rec["class"] != "Benign"
            # Low-confidence non-Benign calls are still shown but muted and
            # excluded from the ATTACKS stat.
            rec["is_confident_attack"] = bool(
                rec["is_attack"] and rec.get("conf", 0.0) >= ATTACK_CONF_THRESHOLD)
        rec["ts"] = time.time()
        # Skip per-flow KG lookups after Stop (each brief opens several graph
        # sessions) and under v2, where the group card owns enrichment for
        # mirror-override/scan-family/gate-rescued flows (its brief is shown
        # only when the group head is the window label).
        if self._stop.is_set():
            rec["kg"] = None
        elif self._routing_v2 and "final_class" in rec \
                and rec.get("final_source") not in (None, "per_flow"):
            rec["kg"] = None
        else:
            rec["kg"] = self._enrich_kg(rec)
        # Tally and ring update are atomic with respect to /api/reset_stats: a
        # Clear click must not resurrect counters or replay cleared cards.
        with self._stats_lock:
            self._tally(rec)
            # Bounded history ring so a client connecting mid-run sees prior flows.
            self._ring.append(rec)
            if len(self._ring) > 300:
                self._ring = self._ring[-300:]
        self.push_async(self.broadcast({"type": "flow", "data": rec}))

    def _tally(self, rec):
        with self._stats_lock:
            self.state["num_classified"] = int(self.state.get("num_classified") or 0) + 1
            self.state["last_flow_at"] = rec.get("ts") or time.time()
            if rec.get("is_attack"):
                self.state["num_attacks"] = int(self.state.get("num_attacks") or 0) + 1
                if rec.get("is_confident_attack"):
                    self.state["num_confident_attacks"] = \
                        int(self.state.get("num_confident_attacks") or 0) + 1
            else:
                self.state["num_benign"] = int(self.state.get("num_benign") or 0) + 1
        if self.kg_graph is not None and not self._stop.is_set():
            # Batch graph-flow writes to avoid one graph session per flow; the
            # session buffer below is flushed separately.
            self._kg_flow_buffer.append(rec)
            if len(self._kg_flow_buffer) >= self._kg_flow_flush_interval or \
                    len(self._kg_flow_buffer) > self._kg_flow_buffer_max:
                self._flush_kg_flows()
            # Accumulate flows for session creation (playbooks).
            # ingest_sessions needs a batch to group by src_ip and build ordered
            # attack paths. Flush every N flows to keep session data current.
            # Map 'class' to 'label', 'conf' to 'confidence', and add 'ts'
            # since predict_chunk output doesn't have these fields. With
            # routing v2 the arbiter's final class is the ATTACKS verdict, so
            # KG sessions must record that class, not the per-flow one (a
            # trusted window override can turn a per-flow Benign cohort red).
            session_rec = dict(rec)
            session_rec["class"] = rec.get("final_class") or rec.get("class", "")
            session_rec["conf"] = rec.get("final_conf", rec.get("conf", 0.0))
            if "class" in session_rec and "label" not in session_rec:
                session_rec["label"] = session_rec["class"]
            if "conf" in session_rec and "confidence" not in session_rec:
                session_rec["confidence"] = session_rec["conf"]
            if "ts" not in session_rec:
                session_rec["ts"] = int(time.time())
            self._session_buffer.append(session_rec)
            if len(self._session_buffer) >= self._session_flush_interval:
                try:
                    n_sess = self.kg_graph.ingest_sessions(
                        self._session_buffer[:],
                        confidence_floor=0.5,
                        group_key="src_ip",
                        run_id=str(int(time.time())),
                    )
                    had_errs = self._session_errs
                    self._session_errs = 0
                    if not had_errs and n_sess:
                        n_steps = (sum(r.get("n_attack", 0) for r in n_sess)
                                   if isinstance(n_sess, list) else "?")
                        print(f"[gui/kg] sessions: {len(n_sess)} session(s), {n_steps} attack steps")
                except Exception as e:  # additive; never fatal — but don't hide it
                    self._session_errs += 1
                    if self._session_errs == 1 or self._session_errs % 20 == 0:
                        print(f"[gui/kg] ingest_sessions failed "
                              f"({self._session_errs}x): {e!r}")
                self._session_buffer.clear()

    def reset_stats(self):
        """Zero the authoritative run counters and the recent-feed replay ring.

        Clear does not stop the run: the worker keeps classifying and the next
        flow is counted from zero. KG/session history is deliberately untouched —
        only the live counters and the WebSocket attach replay are reset.
        """
        with self._stats_lock:
            self.state.update({
                "num_classified": 0,
                "num_attacks": 0,
                "num_confident_attacks": 0,
                "num_benign": 0,
                "packets": 0,
                "open_flows": 0,
                "last_flow_at": 0,
            })
            self._ring = []

    def _flush_kg_flows(self):
        """Write buffered flows to the graph in one call, then clear.

        Failures drop the batch rather than retrying so a graph outage never
        stalls inference.
        """
        if self.kg_graph is None or not self._kg_flow_buffer:
            return
        try:
            self.kg_graph.ingest_flows(RLF._kg_flow_records(self._kg_flow_buffer))
            self._kg_flow_errs = 0
        except Exception as e:
            self._kg_flow_errs += 1
            if self._kg_flow_errs == 1 or self._kg_flow_errs % 20 == 0:
                print(f"[gui/kg] ingest_flows failed "
                      f"({self._kg_flow_errs}x): {e!r}")
        finally:
            self._kg_flow_buffer.clear()

    # Playback speed is flows/s for CSV/PCAP only; live is real-time.
    # None means unlimited; the supported range is 0.1–1000.
    def set_playback_speed(self, speed: float):
        """Set CSV/PCAP replay speed; None restores unlimited speed.

        Takes effect on the next run.
        """
        if speed is None:
            self.state["playback_speed"] = None
            print(f"[gui] playback speed: unlimited")
            return
        speed = float(speed)
        if speed <= 0:
            raise ValueError(f"playback_speed must be positive, got {speed}")
        self.state["playback_speed"] = speed
        print(f"[gui] playback speed set to {speed:.1f} flows/s")

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            print(f"[gui] start: existing worker alive (classified={self.state.get('num_classified')}), stopping it first")
            self.stop()
            try:
                self._thread.join(timeout=10)
            except RuntimeError:
                pass  # thread already stopped
            if self._thread.is_alive():
                # Two workers sharing _ring/counters produced interleaved feeds
                # and drifting stats. Refuse the new run rather than hope the
                # old daemon exits; the caller reports this to the user.
                print("[gui] start: previous worker still alive after join; refusing new run")
                return False
        self._stop.clear()
        self._user_stopped = False
        self._paused = False
        # Invalidate any lingering old worker and reset per-run logging state.
        self._run_gen += 1
        self._session_errs = 0
        self._buffer = []
        self._ring = []
        self._session_buffer = []
        self._kg_flow_buffer = []
        self._kg_flow_errs = 0
        self._last_flow_ts = time.time()  # reset for fixed-interval speed control
        if self._flood_gate is not None:
            self._flood_gate.reset()
        if self._windower is not None:
            self._windower.reset()
            self._group_kg_cache.clear()
            self._group_rag_seen.clear()
        with self._stats_lock:
            self.state.update({"running": True, "num_classified": 0,
                               "num_attacks": 0, "num_confident_attacks": 0,
                               "num_benign": 0, "packets": 0, "open_flows": 0,
                               "error": None, "status": "",
                               "started_at": time.time(),
                               "last_flow_at": None})
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        return True

    def pause(self):
        """Pause the worker (flows keep being buffered, but no new ones are processed)."""
        self._paused = True
        self.push_async(self.broadcast({"type": "snapshot", "data": self._snapshot()}))

    def resume(self):
        """Resume the worker from where it left off."""
        self._paused = False
        self.push_async(self.broadcast({"type": "snapshot", "data": self._snapshot()}))

    def stop(self):
        # Flip the flag now so the UI shows stopped without waiting for the worker.
        alive = bool(self._thread is not None and self._thread.is_alive())
        self._stop.set()
        self._user_stopped = True  # snapshot now reports running=false immediately
        # A paused run that is stopped is *stopped*, not paused. Leaving this
        # set let a late snapshot paint "PAUSED" over a dead feed.
        self._paused = False
        self._set("running", False)
        # Log liveness so a stale client replay can be told apart from a
        # worker that is still draining.
        try:
            print(f"[gui] stop: worker_thread_alive={alive}  "
                  f"classified={self.state.get('num_classified')}  "
                  f"clients={len(self.clients)}  user_stopped=True")
        except Exception:
            pass


