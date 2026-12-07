"""FastAPI route construction for the web console."""

import argparse
import asyncio
import json
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import run_live_flows as RLF  # noqa: E402  (reused pipeline)
from kg.flow_model import get_flow_model  # noqa: E402

from gui.app import App  # noqa: E402
from gui.helpers import (  # noqa: E402
    STATIC_DIR,
    EVENT_LOOP,
    _normalize_cap,
    _file_for_source,
    _pcap_display_name,
    _runtime_flags,
)

def build_app(state: App):
    from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="ACI-IoT Real-time IDS Console")

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # The DOM-free view-model core is mounted at a fixed path so the console
    # can load /static-core/core.js from outside its own static tree.
    _core_dir = Path(__file__).resolve().parent / "static" / "js"
    app.mount("/static-core", StaticFiles(directory=str(_core_dir)), name="static-core")

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html", headers={
            # Force a fresh HTML fetch so JS changes are picked up immediately.
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        })

    @app.get("/api/health")
    async def health():
        info = {
            "ok": True,
            "source": state.state["source"],
            # The CLI-staged file (or the last browser upload's original name),
            # plus the effective flow cap. The console mirrors these into the
            # header / flow-count box. Resolve the fallback per source so a
            # staged pcap can never be advertised as the CSV input.
            "staged_file": state.state.get("staged_file") or (
                _pcap_display_name(state, _file_for_source(state, state.state["source"]))
                if state.state["source"] == "pcap"
                else Path(f).name
                if state.state["source"] == "csv"
                and (f := _file_for_source(state, "csv"))
                else None),
            "num_flows": (state.state["num_flows"] if "num_flows" in state.state
                          else state.params.get("num_flows")),
            "model_set": state.model_set,
            "model": f"{state.model_set}: {len(state.label_mapping)} classes, "
                     f"{sum(state.vocab_sizes.values())} vocab entries",
            "calibration": state.calibrator.get("temperature") if state.calibrator else None,
            # The fitted per-class temperatures (a scalar-only fit yields none).
            "calibrated_temperatures": (
                list(state.calibrator.get("temperatures") or [])),
            # Frontends show "T=per-class" rather than the scalar summary when a
            # real fitted vector is active.
            "calibration_kind": (
                "per-class"
                if state.calibrator and len(state.calibrator.get("temperatures") or [])
                == len(state.label_mapping)
                else ("scalar" if state.calibrator else None)),
            "calibration_classes": (
                list(state.calibrator.get("temperature_classes") or [])
                if state.calibrator else []),
            "playback_speed": state.state.get("playback_speed"),
            "rag": state.enricher is not None,
            "kg": state.kg_graph is not None,
            # Reversible flow model: the console generates matching browser
            # Cypher from this, so a --flow-model node restart needs no UI change.
            "flow_model": (getattr(state.kg_graph, "flow_model", None)
                           if state.kg_graph is not None
                           else (getattr(getattr(state, "args", None),
                                         "flow_model", None) or get_flow_model())),
            "flow_model_writes": (list(getattr(state.kg_graph, "write_models", ()))
                                  if state.kg_graph is not None else []),
        }
        # Sequence-model calibration. The mirror GRU has its own fitted
        # temperature vector (calibrate_window_mirror.py); it is NOT the
        # per-flow scapy vector and must be reported separately in the header.
        _mirror = getattr(state, "_mirror_model", None)
        mirror_cal = getattr(_mirror, "_calibrator", None)
        info["window_calibration"] = (
            mirror_cal.get("temperature") if mirror_cal else None)
        info["window_calibrated_temperatures"] = (
            list(mirror_cal.get("temperatures") or []) if mirror_cal else [])
        info["window_calibration_kind"] = (
            "per-class"
            if mirror_cal and len(mirror_cal.get("temperatures") or [])
            == _mirror.n_class
            else ("scalar" if mirror_cal else None))
        info["window_calibration_classes"] = (
            list(mirror_cal.get("temperature_classes") or []) if mirror_cal else [])
        # The gate's deployed operating point, so a screenshot explains why a
        # window verdict did or did not override the per-flow call.
        _arbiter = getattr(state, "_arbiter", None)
        info["mirror_threshold"] = (
            _arbiter.mirror_threshold if _arbiter is not None else None)
        info["trusted_classes"] = (
            sorted(_arbiter.trusted) if _arbiter is not None else [])

        if state.tshark_model is not None:
            info["hybrid_routing"] = True
            info["tshark_model"] = f"tshark: {len(state.tshark_label_mapping)} classes, " \
                                   f"{sum(state.tshark_vocab_sizes.values())} vocab entries"
        # Neo4j Browser URL for the frontend's interactive KG links.
        # Derive the HTTP port from the Bolt URI (neo4j://host:7687 -> http://host:7474).
        if state.kg_graph is not None and hasattr(state.kg_graph.engine, "uri"):
            bolt_uri = state.kg_graph.engine.uri
            try:
                from urllib.parse import urlparse
                p = urlparse(bolt_uri)
                host = p.hostname or "127.0.0.1"
                bolt_port = p.port or 7687
                http_port = bolt_port - 213  # 7687 -> 7474 (standard Neo4j offset)
                info["neo4j_browser"] = f"http://{host}:{http_port}"
                info["neo4j_database"] = getattr(state.kg_graph.engine, "database", "aci-iot-kg")
            except Exception:
                info["neo4j_browser"] = "http://localhost:7474"
                info["neo4j_database"] = "aci-iot-kg"
        return info

    @app.get("/api/state")
    async def get_state():
        return state.stats()

    @app.post("/api/reset_stats")
    async def reset_stats():
        """Clear the authoritative run counters (the Clear button).

        The run is not stopped; it keeps classifying and counts from zero.
        A full snapshot is broadcast so every client agrees, including clients
        that never clicked Clear.
        """
        state.reset_stats()
        snap = state._snapshot()
        state.push_async(state.broadcast({"type": "snapshot", "data": snap}))
        return JSONResponse({"ok": True, "stats": snap})

    @app.post("/api/set_playback_speed")
    async def set_playback_speed(speed: float = None):
        """Set CSV/PCAP replay speed in flows/s; null means unlimited."""
        # Some callers send the literal string "null" for an unset speed.
        if speed == "null":
            speed = None
        try:
            state.set_playback_speed(speed)
            return JSONResponse({"ok": True, "playback_speed": state.state.get("playback_speed")})
        except ValueError as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=400)
        except Exception as e:
            return JSONResponse({"ok": False, "error": str(e)}, status_code=500)

    @app.post("/api/start")
    async def start(num_flows: int = 1000):
        # Keep state and params in step: _run_csv/_run_live read `state or
        # params`, and /api/health falls back to params, so writing only one
        # of them made the displayed cap disagree with the actual run.
        state.state["num_flows"] = _normalize_cap(num_flows)
        state.params["num_flows"] = state.state["num_flows"]
        # Restore the original (CLI) source if a PCAP run mutated params.
        # The Play button always means "run the default source" (csv/live),
        # not "re-run the last pcap". The PCAP button is separate.
        if state.params.get("source") != state._home_args_source:
            print(f"[gui/start] restoring home source: {state.params.get('source')!r} -> {state._home_args_source!r}")
            state.params.update(state._home_params)
            state.params["num_flows"] = _normalize_cap(num_flows)
            state.args.source = state._home_args_source
            state.args.model_set = state._home_model_set
            state.model_set = state._home_model_set
            state.state["source"] = state._home_args_source
            # Do not advertise a stale pcap name once Play has switched back
            # to the home source. /api/health would otherwise read
            # "source csv [attack.pcap]" and the staged Run button would
            # disappear even though the file is still on disk.
            _hf = _file_for_source(state, state._home_args_source)
            state.state["staged_file"] = (
                _pcap_display_name(state, _hf)
                if state._home_args_source == "pcap"
                else Path(_hf).name if _hf and state._home_args_source == "csv"
                else None)
            # The PCAP handler may have swapped models; reload the home set.
            # load_model_artifacts dispatches on args.model_set (also for expanded).
            if state._home_model_set != "scapy":
                try:
                    state.model, state.label_mapping, state.scaler, \
                        state.vocab_sizes, state.cat_cols, state.numeric_cols = (
                        RLF.load_model_artifacts(state.args))
                    state.calibrator = RLF.load_calibrator()
                    state.enricher = RLF.make_enricher(state.args)
                    print(f"[gui/start] reloaded {state._home_model_set} model ({len(state.label_mapping)} classes)")
                except Exception as e:
                    print(f"[gui/start] model reload failed: {e!r}")
        ok = state.start()
        if not ok:
            return JSONResponse(
                {"started": False, "error": "Previous run is still stopping; try again."},
                status_code=503)
        return JSONResponse({"started": ok})

    @app.post("/api/run_staged_pcap")
    async def run_staged_pcap(num_flows: int = 0):
        """Re-run the pcap already staged on the server (CLI or prior upload).

        A hard refresh clears the browser's file picker, but the server keeps
        the uploaded bytes (``gui/uploaded/...``) and the CLI file in
        ``state.params['file']``. The dedicated "Run <name>" button uses THIS
        route: ``/api/start`` must keep meaning "run the home source" (live/csv),
        so it restores home params and cannot re-run a staged pcap.
        """
        staged = state.state.get("staged_file")
        f = state.params.get("file")
        if (state.state.get("source") != "pcap"
                or state.params.get("source") != "pcap"
                or not f or not Path(f).is_file()):
            return JSONResponse(
                {"started": False,
                 "error": "No pcap is staged on the server; choose a file first."},
                status_code=400,
            )
        # The flow cap comes from the box in the current page. Keep params in
        # step with state so the worker's `state or params` fallback sees it too.
        cap = num_flows if num_flows > 0 else None
        state.state["num_flows"] = cap
        state.params["num_flows"] = cap
        print(f"[gui/run_staged_pcap] rerunning {staged or Path(f).name} "
              f"(num_flows={cap!r})")
        ok = state.start()
        if not ok:
            return JSONResponse(
                {"started": False, "error": "Previous run is still stopping; try again."},
                status_code=503)
        return JSONResponse({"started": ok, "file": staged or Path(f).name})

    @app.post("/api/switch_source")
    async def switch_source(source: str, num_flows: int = 1000,
                            interface: str = None, bpf_filter: str = None):
        """Switch the capture source at runtime, reloading its model set.

        The user presses Start after switching.
        """
        if source not in ("csv", "pcap", "live"):
            return JSONResponse({"ok": False, "error": f"unknown source {source!r}"},
                                status_code=400)
        if state._thread is not None and state._thread.is_alive():
            return JSONResponse(
                {"ok": False,
                 "error": "Stop the current run before changing the source."},
                status_code=409)
        if source == "pcap" and not (
                state.params.get("file")
                and Path(state.params["file"]).is_file()):
            return JSONResponse(
                {"ok": False,
                 "error": "No pcap is staged; use the PCAP button to choose a file."},
                status_code=400)
        # Save the current description so a failed model reload can restore it
        # without leaving metadata and weights out of sync.
        old = {
            "args_source": state.args.source,
            "args_model_set": state.args.model_set,
            "model_set": state.model_set,
            "model": getattr(state, "model", None),
            "label_mapping": getattr(state, "label_mapping", None),
            "scaler": getattr(state, "scaler", None),
            "vocab_sizes": getattr(state, "vocab_sizes", None),
            "cat_cols": getattr(state, "cat_cols", None),
            "numeric_cols": getattr(state, "numeric_cols", None),
            "calibrator": getattr(state, "calibrator", None),
            "enricher": getattr(state, "enricher", None),
            "params": dict(state.params),
            "source": state.state["source"],
            "staged_file": state.state.get("staged_file"),
            "num_flows": state.state.get("num_flows"),
            "home_args_source": state._home_args_source,
            "home_model_set": state._home_model_set,
            "home_params": dict(state._home_params),
        }

        def _restore_switch():
            state.args.source = old["args_source"]
            state.args.model_set = old["args_model_set"]
            state.model_set = old["model_set"]
            for key in ("model", "label_mapping", "scaler", "vocab_sizes",
                        "cat_cols", "numeric_cols", "calibrator", "enricher"):
                setattr(state, key, old[key])
            state.params.clear()
            state.params.update(old["params"])
            state.state["source"] = old["source"]
            state.state["staged_file"] = old["staged_file"]
            state.state["num_flows"] = old["num_flows"]
            state._home_args_source = old["home_args_source"]
            state._home_model_set = old["home_model_set"]
            state._home_params = old["home_params"]

        state.state["num_flows"] = _normalize_cap(num_flows)
        # Determine the model set this source needs. If the user explicitly
        # chose a model set on the CLI (e.g. --model-set expanded), keep it
        # across source switches. Only fall back to the auto default
        # (scapy for pcap/live, tshark for csv) when the user didn't specify.
        # Use the ORIGINAL CLI choice, not state.args.model_set: startup
        # already resolved "auto" -> tshark/scapy for the initial source
        # (App.__init__), so args.model_set is never "auto" after startup and
        # the check below would never fire — switching to live/pcap would keep
        # the tshark model (10-class) on scapy-reassembled wire flows.
        # /api/run_pcap uses the same _cli_model_set resolution.
        _cli_model_set = getattr(state.args, "_cli_model_set", None) or "auto"
        if _cli_model_set == "auto":
            new_model_set = "scapy" if source in ("pcap", "live") else "tshark"
        else:
            new_model_set = _cli_model_set  # respect the user's explicit --model-set
        state.args.source = source
        state.args.model_set = new_model_set
        state.state["source"] = source
        # Live has no file. CSV/PCAP keep the file the worker will actually
        # read so health and the staged Run button agree with params. A pcap
        # upload must not leak its temp path into the CSV source.
        _src_file = _file_for_source(state, source)
        if source in ("csv", "pcap"):
            state.params["file"] = _src_file
        state.state["staged_file"] = (
            _pcap_display_name(state, _src_file)
            if source == "pcap"
            else Path(_src_file).name if _src_file and source == "csv"
            else None)
        state.params["source"] = source
        state.params["num_flows"] = state.state["num_flows"]
        if interface is not None:
            state.params["interface"] = interface
        if bpf_filter is not None:
            state.params["bpf_filter"] = bpf_filter
        # Snapshot home state after params so /api/start restores the new source.
        state._home_args_source = source
        state._home_model_set = new_model_set
        state._home_params = dict(state.params)  # snapshot for /api/start restore
        # Keep the old model set before overwriting it so the reload below is
        # not skipped when switching back from pcap to csv.
        old_model_set = state.model_set
        state.model_set = new_model_set
        if new_model_set != state._home_model_set or old_model_set != new_model_set:
            pass
        try:
            if new_model_set == "scapy":
                import joblib
                _scapy_dir = getattr(state.args, "scapy_model_dir", None) \
                    or str(RLF.SCAPY_MODEL_DIR)
                sw = argparse.Namespace(
                    source=source, model_set="scapy",
                    scapy_model_dir=_scapy_dir,
                    calibration=False, coded_inputs=False,
                    **_runtime_flags(state.args),
                    num_flows=_normalize_cap(num_flows) or 500,
                )
                _sld = RLF._scapy_layout(_scapy_dir)
                _cmap_path = _sld / "cat_mappings.pkl"
                _cat_mappings = joblib.load(_cmap_path) if _cmap_path.exists() else None
                state.model, state.label_mapping, state.scaler, \
                    state.vocab_sizes, state.cat_cols, state.numeric_cols = (
                    RLF.load_model_artifacts(sw))
                state.calibrator = RLF.load_scapy_calibrator(_scapy_dir)
                state.enricher = RLF.make_enricher(sw)
                state.params["cat_mappings"] = _cat_mappings
                state.params["coded_inputs"] = False
                # Ensure the tshark model is available for hybrid ICMP routing.
                if state.tshark_model is None:
                    _tshark_model = str(RLF.ARTIFACTS / "flow_model" / "intrusion_detection_model.pth")
                    _tshark_scaler = str(RLF.ARTIFACTS / "flow_model" / "scaler.pkl")
                    _tshark_vocab = str(RLF.ARTIFACTS / "flow_model" / "vocab_sizes.pkl")
                    _tshark_label = str(RLF.ARTIFACTS / "flow_model" / "label_mapping.pkl")
                    if all(Path(f).exists() for f in [
                            _tshark_model, _tshark_scaler, _tshark_vocab,
                            _tshark_label, str(RLF.ARTIFACTS / "flow_model" / "category_mapping.pkl")]):
                        _tshark_args = argparse.Namespace(
                            model=_tshark_model, scaler=_tshark_scaler,
                            vocab=_tshark_vocab, label_mapping=_tshark_label,
                            category_mapping=str(RLF.ARTIFACTS / "flow_model" / "category_mapping.pkl"),
                            source="csv", model_set="tshark",
                            calibration=True, coded_inputs=False,
                            scapy_model_dir=str(RLF.SCAPY_BASELINE_MODEL_DIR),
                        )
                        try:
                            _tmodel, _tlm, _tscaler, _tvocab, _tcat_cols, _tnum_cols = \
                                RLF.load_model_artifacts(_tshark_args)
                            state.tshark_model = _tmodel
                            state.tshark_label_mapping = _tlm
                            state.tshark_scaler = _tscaler
                            state.tshark_vocab_sizes = _tvocab
                            state.tshark_cat_cols = _tcat_cols
                            state.tshark_numeric_cols = _tnum_cols
                            state.tshark_cat_mappings = joblib.load(
                                RLF.ARTIFACTS / "flow_model" / "category_mapping.pkl")
                            print(f"[gui] tshark model loaded for hybrid ICMP routing")
                        except Exception as e:
                            print(f"[gui] tshark model load failed: {e!r}")
                print(f"[gui/switch_source] -> {source} (scapy, {len(state.label_mapping)} classes)")
            else:
                state.args.model_set = new_model_set
                state.model, state.label_mapping, state.scaler, \
                    state.vocab_sizes, state.cat_cols, state.numeric_cols = (
                    RLF.load_model_artifacts(state.args))
                # The scapy branch above replaced cat_mappings with scapy's map.
                # Restore tshark's so CSV coded/raw detection probes the right keys.
                import joblib
                _cat_map_path = Path(getattr(state.args, "category_mapping",
                                             RLF.ARTIFACTS / "flow_model" / "category_mapping.pkl"))
                state.params["cat_mappings"] = (
                    joblib.load(_cat_map_path)
                    if _cat_map_path.exists() and not state.args.coded_inputs else None)
                state.calibrator = RLF.load_calibrator()
                state.enricher = RLF.make_enricher(state.args)
                print(f"[gui/switch_source] -> {source} ({new_model_set}, {len(state.label_mapping)} classes)")
        except Exception as e:
            _restore_switch()
            return JSONResponse({"ok": False, "error": f"model reload failed: {e}"},
                                status_code=500)
        return JSONResponse({"ok": True, "source": source, "model_set": new_model_set})

    @app.post("/api/run_pcap")
    async def run_pcap(file: UploadFile = File(...), num_flows: int = 0,
                       stage_only: bool = False):
        r"""Stage an uploaded pcap, and run it unless ``stage_only`` is set.

        The browser sends bytes rather than a real path, so the server stores
        a temporary file. Choosing a file uses ``stage_only=1``: the server
        switches source/model (csv/tshark -> pcap/scapy + window) immediately,
        but waits for the explicit "Run <name>" button before starting a worker.
        ``/api/start`` keeps meaning "run the home source".
        """
        p = None  # the validated upload; only THIS file may be swept on failure
        try:
            name = (file.filename or "").lower()
            if not (name.endswith(".pcap") or name.endswith(".pcapng")):
                return JSONResponse(
                    {"ok": False, "error": f"unsupported file: {file.filename}"},
                    status_code=400,
                )
            # Validate magic bytes before touching disk: classic pcap is
            # 0xa1b2c3d4 / 0xd4c3b2a1; 0x0a0d0d0a is the pcapng section header.
            import struct
            header = await file.read(4)
            if len(header) < 4:
                return JSONResponse(
                    {"ok": False, "error": "file too small to be a pcap"},
                    status_code=400,
                )
            magic = struct.unpack("<I", header)[0]
            if magic not in (0xa1b2c3d4, 0xd4c3b2a1, 0x0a0d0d0a):
                return JSONResponse(
                    {"ok": False, "error": "not a valid pcap file (bad magic)"},
                    status_code=400,
                )
            if state._thread is not None and state._thread.is_alive():
                state.stop()
                try:
                    state._thread.join(timeout=10)
                except RuntimeError:
                    pass  # thread already stopped
                if state._thread.is_alive():
                    return JSONResponse(
                        {"ok": False,
                         "error": "Previous run is still stopping; try again."},
                        status_code=503,
                    )
            (STATIC_DIR.parent / "uploaded").mkdir(exist_ok=True)
            import tempfile
            with tempfile.NamedTemporaryFile(
                suffix=".pcap",
                delete=False,
                dir=str(STATIC_DIR.parent / "uploaded"),
            ) as tmp:
                tmp_path = tmp.name
                tmp.write(header)
                size = len(header)
                # Stream the rest of the upload to disk (1 MiB chunks) so a
                # multi-hundred-MB capture does not sit in server memory.
                while True:
                    chunk = await file.read(1 << 20)
                    if not chunk:
                        break
                    tmp.write(chunk)
                    size += len(chunk)
            p = Path(tmp_path)
            print(f"[gui/run_pcap] saving uploaded file: {tmp_path} ({size:,} bytes)")
            if size > 10_000_000:  # >10MB
                print(f"[gui/run_pcap] WARNING: Large file ({size:,} bytes). "
                      f"Processing may take several minutes.")
            # Respect an explicit --model-set; only "auto" defaults to scapy.
            _cli_model_set = getattr(state.args, "_cli_model_set", None) or "auto"
            if _cli_model_set == "auto":
                target_model_set = "scapy"
            else:
                target_model_set = _cli_model_set  # respect the user's choice

            if state.model_set != target_model_set:
                print(f"[gui/run_pcap] switching from {state.model_set!r} to {target_model_set!r}")
                _scapy_dir = getattr(state.args, "scapy_model_dir", None) \
                    or str(RLF.SCAPY_MODEL_DIR)
                sw = argparse.Namespace(
                    source="pcap",
                    model_set=target_model_set,
                    scapy_model_dir=_scapy_dir,
                    calibration=(target_model_set != "scapy"),
                    coded_inputs=False,
                    **_runtime_flags(state.args),
                    num_flows=_normalize_cap(num_flows)
                               or _normalize_cap(state.state.get("num_flows")) or 500,
                )
                # Store the flow count in BOTH places so state/params/health
                # agree and the worker's `state or params` fallback cannot
                # resurrect a stale cap from an earlier run.
                state.state["num_flows"] = _normalize_cap(sw.num_flows)
                state.params["num_flows"] = state.state["num_flows"]
                import joblib
                if target_model_set == "scapy":
                    _sld = RLF._scapy_layout(_scapy_dir)
                    _cmap_path = _sld / "cat_mappings.pkl"
                    _cat_mappings = joblib.load(_cmap_path) if _cmap_path.exists() else None
                else:
                    _cat_mappings = joblib.load(RLF.ARTIFACTS / "flow_model" / "category_mapping.pkl")
                state.model_set = target_model_set
                state.model, state.label_mapping, state.scaler, \
                    state.vocab_sizes, state.cat_cols, state.numeric_cols = (
                    RLF.load_model_artifacts(sw))
                if target_model_set == "scapy":
                    # The 13-class per-class fit from calibrate_scapy.py (with
                    # the uniform T=8 fallback if the artifact is absent).
                    state.calibrator = RLF.load_scapy_calibrator(_scapy_dir)
                else:
                    state.calibrator = RLF.load_calibrator()
                state.enricher = RLF.make_enricher(sw)
                state.kg_graph = state._load_kg(sw)
                if state.kg_graph is not None:
                    try:
                        state.kg_graph.clear_flow_artifacts()
                    except Exception:
                        pass
                # Ensure the tshark model is available for hybrid ICMP routing.
                if state.tshark_model is None:
                    _tshark_model = str(RLF.ARTIFACTS / "flow_model" / "intrusion_detection_model.pth")
                    _tshark_scaler = str(RLF.ARTIFACTS / "flow_model" / "scaler.pkl")
                    _tshark_vocab = str(RLF.ARTIFACTS / "flow_model" / "vocab_sizes.pkl")
                    _tshark_label = str(RLF.ARTIFACTS / "flow_model" / "label_mapping.pkl")
                    if all(Path(f).exists() for f in [
                            _tshark_model, _tshark_scaler, _tshark_vocab,
                            _tshark_label, str(RLF.ARTIFACTS / "flow_model" / "category_mapping.pkl")]):
                        _tshark_args = argparse.Namespace(
                            model=_tshark_model,
                            scaler=_tshark_scaler,
                            vocab=_tshark_vocab,
                            label_mapping=_tshark_label,
                            category_mapping=str(RLF.ARTIFACTS / "flow_model" / "category_mapping.pkl"),
                            source="csv",
                            model_set="tshark",
                            calibration=True,
                            coded_inputs=False,
                            scapy_model_dir=str(RLF.SCAPY_BASELINE_MODEL_DIR),
                        )
                        try:
                            _tmodel, _tlm, _tscaler, _tvocab, _tcat_cols, _tnum_cols = \
                                RLF.load_model_artifacts(_tshark_args)
                            state.tshark_model = _tmodel
                            state.tshark_label_mapping = _tlm
                            state.tshark_scaler = _tscaler
                            state.tshark_vocab_sizes = _tvocab
                            state.tshark_cat_cols = _tcat_cols
                            state.tshark_numeric_cols = _tnum_cols
                            state.tshark_cat_mappings = joblib.load(
                                RLF.ARTIFACTS / "flow_model" / "category_mapping.pkl")
                            print(f"[gui] tshark model (10-class) loaded for ICMP routing")
                        except Exception as e:
                            if state.tshark_model is None:
                                print(f"[gui] tshark model load failed (non-fatal): {e!r}")
                            else:
                                print(f"[gui] tshark model reload failed, preserving startup model")
                    else:
                        print(f"[gui] tshark model files not all present, hybrid routing unavailable")
                state.params.update({
                    "source": "pcap",
                    "cat_mappings": _cat_mappings,
                    "coded_inputs": False,
                })
                state.params["file"] = str(p)
                state.params["pcap_file"] = str(p)
                state.params["pcap_display"] = file.filename
                state.args.source = "pcap"
                state.args.model_set = target_model_set
                state.state["source"] = "pcap"
                print(f"[gui/run_pcap] model switch complete: {state.model_set} ({len(state.label_mapping)} classes, T={state.calibrator.get('temperature')})")
            else:
                state.params["file"] = str(p)
                state.params["pcap_file"] = str(p)
                state.params["pcap_display"] = file.filename
                state.params["source"] = "pcap"
                state.state["source"] = "pcap"
                print(f"[gui/run_pcap] already on {state.model_set}, reusing model ({len(state.label_mapping)} classes)")
            # One cap semantic everywhere: 0 = all flows, not "the old cap".
            _cap = (_normalize_cap(num_flows)
                    or _normalize_cap(state.state.get("num_flows")))
            state.state["num_flows"] = _cap
            state.params["num_flows"] = _cap
            # Show the user's original filename, not the random upload temp name.
            state.state["staged_file"] = file.filename
            _pf = state.params.get("file") or "?"
            _ps = state.params.get("source") or "?"
            print(f"[gui/run_pcap] staged {file.filename} "
                  f"(params file: {_pf}, source: {_ps})")

            # Keep the current file for re-runs but sweep other uploads once the
            # stage/run is committed; sweeping sooner can delete the file still
            # advertised as staged. Runs in a thread so the event loop is not
            # blocked by directory I/O.
            async def _sweep_old_uploads():
                def _sweep():
                    try:
                        _updir = STATIC_DIR.parent / "uploaded"
                        for _old in _updir.glob("*.pcap*"):
                            if p is not None and _old.resolve() == p.resolve():
                                continue
                            _old.unlink(missing_ok=True)
                            print(f"[gui/run_pcap] deleted old upload: {_old.name}")
                    except Exception as _e:
                        print(f"[gui/run_pcap] cleanup failed: {_e!r}")
                await asyncio.to_thread(_sweep)

            if stage_only:
                # Choosing a file must switch source/model on the server, but
                # must NOT start playback: that is the explicit Run button's job.
                await _sweep_old_uploads()
                return JSONResponse({
                    "ok": True, "staged": file.filename,
                    "source": state.state["source"],
                    "model_set": state.model_set,
                })
            print(f"[gui/run_pcap] starting worker, params file: {_pf}, params source: {_ps}")
            ok = state.start()
            if not ok:
                return JSONResponse(
                    {"ok": False, "error": "Previous run is still stopping; try again."},
                    status_code=503,
                )
            print(f"[gui/run_pcap] worker started: {ok}")
            await _sweep_old_uploads()
            return JSONResponse({"started": ok, "file": file.filename})
        except Exception as e:
            # Only remove the file THIS request created; never sweep existing
            # staged uploads on a failed request.
            if p is not None:
                p.unlink(missing_ok=True)
            return JSONResponse(
                {"ok": False, "error": f"pcap upload failed: {e}"},
                status_code=500,
            )

    @app.post("/api/stop")
    async def stop():
        state.stop()
        return JSONResponse({"stopped": True})

    @app.post("/api/pause")
    async def pause():
        state.pause()
        return JSONResponse({"paused": True})

    @app.post("/api/resume")
    async def resume():
        state.resume()
        return JSONResponse({"resumed": True})

    @app.get("/api/situation")
    async def situation(window: int = 3600, min_conf: float = 0.0):
        """KG situation report; min_conf gates which flows count (0 = all)."""
        if state.kg_graph is None:
            return {"enabled": False}
        since = int(time.time()) - int(window)
        def _query():
            tactics = [dict(r) for r in state.kg_graph.tactic_report(since, attack_only=True, min_conf=min_conf)]
            targeted = [dict(r) for r in state.kg_graph.targeted_report(since, limit=8, min_conf=min_conf)]
            subnets = [dict(r) for r in state.kg_graph.subnet_report(since, limit=6, min_conf=min_conf)]
            return tactics, targeted, subnets
        try:
            # Run the synchronous Neo4j queries off-loop: this endpoint is
            # polled often, and a slow query would stall WebSocket traffic.
            tactics, targeted, subnets = await asyncio.to_thread(_query)
        except Exception as e:  # noqa: BLE001
            return {"enabled": True, "error": str(e)}
        return {"enabled": True, "window_s": window, "min_conf": min_conf,
                "tactics": tactics, "targeted": targeted, "subnets": subnets}

    @app.get("/api/playbooks")
    async def playbooks(limit: int = 8, min_len: int = 1):
        if state.kg_graph is None:
            return {"enabled": False}
        def _query():
            return [dict(r) for r in state.kg_graph.recurring_playbooks(limit=limit, min_len=min_len)]
        try:
            rows = await asyncio.to_thread(_query)
        except Exception as e:  # noqa: BLE001
            return {"enabled": True, "error": str(e)}
        return {"enabled": True, "playbooks": rows}

    @app.post("/api/sessions/clear")
    async def clear_sessions():
        """Delete runtime Flow/Host/Subnet/Session nodes; the static KG is untouched."""
        if state.kg_graph is None:
            return JSONResponse({"ok": False, "error": "KG disabled"},
                                status_code=400)
        try:
            n = await asyncio.to_thread(state.kg_graph.clear_flow_artifacts)
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": str(e)}, status_code=500)
        print(f"[gui/kg] flow artifacts cleared: {n}")
        return {"ok": True, **n}

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket):
        await websocket.accept()
        state.clients.add(websocket)
        # Capture the loop here as well so push_async can schedule broadcasts.
        if EVENT_LOOP.loop is None or EVENT_LOOP.loop.is_closed():
            EVENT_LOOP.loop = asyncio.get_running_loop()
        # Copy the snapshot and replay ring together so a concurrent Clear
        # cannot send zero counters alongside cards from the cleared feed.
        with state._stats_lock:
            snap = state._snapshot()
            replay = list(state._ring)
        await websocket.send_text(json.dumps({"type": "snapshot", "data": snap}))
        # The snapshot already counts these flows, so replayed records are
        # marked _replayed and rendered as cards without re-tallying counters.
        for rec in replay:
            try:
                rec = dict(rec, _replayed=True)
                await websocket.send_text(json.dumps({"type": "flow", "data": rec}))
            except Exception:
                break
        try:
            while True:
                await websocket.receive_text()  # receive-and-drop control pings
        except WebSocketDisconnect:
            pass
        finally:
            state.clients.discard(websocket)

    return app


