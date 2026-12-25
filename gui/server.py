"""FastAPI console that streams classified network flows to browser clients.

Entry point. The application state lives in :mod:`gui.app`, the route layer in
:mod:`gui.routes`, and the pure helpers in :mod:`gui.helpers`. This module
re-exports the public surface for backwards compatibility (the test suite and
the console script import ``gui.server``).
"""

import argparse
import os
import time
from pathlib import Path

import run_live_flows as RLF  # noqa: E402  (reused pipeline)
from kg.flow_model import get_flow_model  # noqa: E402

from gui.app import App  # noqa: E402
from gui.helpers import (  # noqa: E402
    DEFAULT_PORT,
    STATIC_DIR,
    EVENT_LOOP,
    DUAL_MODEL,
    DUAL_MODEL_MARGIN,
    ATTACK_CONF_THRESHOLD,
    _normalize_cap,
    _is_pcap,
    _file_for_source,
    _pcap_display_name,
    _runtime_flags,
)
from gui.routes import build_app  # noqa: E402

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="ACI-IoT real-time intrusion-detection web console")
    p.add_argument("--source", choices=["csv", "pcap", "live"], default="csv")
    p.add_argument("file", nargs="?", default=None)
    p.add_argument("--file", dest="file_opt", default=str(RLF.DATA / "test_data.csv"))
    p.add_argument("--interface", default=None)
    p.add_argument("--filter", default=None, help="BPF filter for --source live")
    p.add_argument("--seconds", type=float, default=None, help="(live) bounded capture")
    p.add_argument("--num-flows", type=int, default=1000,
                   help="stop after N classified flows (csv/pcap); 0 = all "
                        "(live is capped the same way, else runs until Stop)")
    p.add_argument("--rag", action="store_true", default=True)
    p.add_argument("--no-rag", dest="rag", action="store_false")
    p.add_argument("--kg", action="store_true", default=True,
                   help="attach knowledge-graph context (default on)")
    p.add_argument("--no-kg", dest="kg", action="store_false")
    p.add_argument("--flow-model", choices=["node", "relationship"],
                   default=get_flow_model(),
                   help="reversible flow storage/query model (default $KG_FLOW_MODEL "
                        "or 'relationship'). 'node' restores the legacy "
                        "(:Flow)-[:FROM]/[:TO]/[:PREDICTED_IN] queries.")
    p.add_argument("--dual-write", dest="dual_write", action="store_true", default=None,
                   help="write both flow models (default: $KG_FLOW_DUAL_WRITE, on)")
    p.add_argument("--no-dual-write", dest="dual_write", action="store_false",
                   help="write only the selected --flow-model")
    p.add_argument("--no-calibration", dest="calibration", action="store_false", default=True)
    p.add_argument("--playback-speed", type=float, default=None,
                   help="CSV/PCAP replay speed in flows/s (0.1–1000). "
                        "None (default) = unlimited / as fast as possible. "
                        "Can also be set from the dashboard (takes effect on next Start).")
    p.add_argument("--routing-v2", action="store_true", default=True,
                   help="two-model routing stack (default ON for pcap/live): 13-class "
                        "scapy per-flow + dst-mirror window model (confidence-gated to its "
                        "measured trusted set) + flood gate, with the two-scope group-card "
                        "display. CSV still runs the promoted tshark model per-flow.")
    p.add_argument("--no-routing-v2", dest="routing_v2", action="store_false",
                   help="disable routing v2 (per-flow scapy only, no window layer)")
    p.add_argument("--routing-v2-model", default=str(RLF.MIRROR_MODEL),
                   help="(with --routing-v2) path to the dst-mirror window model "
                        "(default: the deployed 13-class CNN mirror; pass the plain "
                        "GRU checkpoint to use the pre-CNN mirror)")
    p.add_argument("--routing-config", default=str(RLF.ROUTING_CONFIG),
                   help="(with --routing-v2) trust set + threshold + gate tuning JSON "
                        "(default: artifacts/flow_model/routing.json; pass '' for routing.py defaults)")
    p.add_argument("--flood-gate", action="store_true", default=False,
                   help="enable the rule-based flood/scan detection gate (default off). "
                        "Overrides per-flow verdicts when a flood/scan pattern is detected.")
    p.add_argument("--flood-gate-window", type=float, default=30.0,
                   help="flood gate sliding window length in seconds (default 30)")
    p.add_argument("--flood-gate-min-flows", type=int, default=50,
                   help="flood gate minimum flows in window to trigger (default 50)")
    p.add_argument("--model-set", choices=["tshark", "scapy", "expanded", "auto"],
                   default="auto",
                   help="auto (default): csv -> promoted tshark (10-class), "
                        "pcap/live -> 13-class scapy. "
                        "expanded = tshark + 13 payload features.")
    p.add_argument("--scapy-model-dir", default=str(RLF.SCAPY_MODEL_DIR),
                   help="directory holding the scapy model set; defaults to the "
                        "13-class set for pcap/live")
    p.add_argument("--shadow", action="store_true", default=False,
                   help="shadow mode: load --shadow-model-dir alongside the served "
                        "model and log side-by-side predictions + ARP override "
                        "firing (served output unchanged)")
    p.add_argument("--shadow-model-dir", default=str(RLF.ARTIFACTS / "scapy_cnn_v44_perfile"),
                   help="directory holding the shadow model set (default: "
                        "artifacts/scapy_cnn_v44_perfile, the 44-feature "
                        "per-file model matched to the served model's features)")
    p.add_argument("--expanded-model-dir", default=str(RLF.DATA),
                   help="directory holding the expanded model set "
                        "(*_expanded artifacts); used when --model-set expanded")
    p.add_argument("--coded-inputs", action="store_true",
                   help="csv only: the categorical columns already hold training-time codes")
    p.add_argument("--category-mapping", default=str(RLF.ARTIFACTS / "flow_model" / "category_mapping.pkl"))
    p.add_argument("--model", default=str(RLF.ARTIFACTS / "flow_model" / "intrusion_detection_model.pth"))
    p.add_argument("--scaler", default=str(RLF.ARTIFACTS / "flow_model" / "scaler.pkl"))
    p.add_argument("--vocab", default=str(RLF.ARTIFACTS / "flow_model" / "vocab_sizes.pkl"))
    p.add_argument("--label-mapping", default=str(RLF.ARTIFACTS / "flow_model" / "label_mapping.pkl"))
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = p.parse_args(argv)

    if args.file is None:
        args.file = args.file_opt
    if args.source != "live" and args.file is None:
        args.file = args.file_opt
    if args.num_flows == 0:
        args.num_flows = None
    if args.coded_inputs and args.source != "csv":
        p.error("--coded-inputs only applies to --source csv")
    return args




def _sweep_old_uploads(max_age_h: float = 24.0):
    """Delete uploaded pcap files older than ``max_age_h`` hours on startup."""
    updir = STATIC_DIR.parent / "uploaded"
    if not updir.exists():
        return
    cutoff = time.time() - max_age_h * 3600
    for f in updir.glob("*.pcap*"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
                print(f"[gui] swept old upload: {f.name}")
        except OSError:
            pass  # file already gone or locked; skip




def main(argv=None):
    import socket
    import uvicorn
    args = parse_args(argv)
    # Fail fast on a busy port: a leftover server would keep answering the
    # browser with stale code and different capture privileges.
    try:
        _probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        _probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        _probe.bind((args.host, args.port))
        _probe.close()
    except OSError as e:
        print(f"[gui] ERROR: port {args.port} is already in use ({e}).")
        print("[gui] A leftover GUI server is holding the port — your browser would"
              " keep talking to IT (stale code / different privileges: a"
              " non-root process cannot open /dev/bpf0, so live capture dies"
              " instantly with 0 flows). Kill it, then start again:")
        print(f"[gui]   kill $(lsof -ti :{args.port})")
        raise SystemExit(1)
    if args.source != "live" and not Path(args.file).exists():
        print(f"input file not found: {args.file}")
        raise SystemExit(1)
    where = args.file if args.source != "live" else (args.interface or "(default iface)")
    print(f"[gui] source={args.source}  {where}")
    print(f"[gui] serving console from {STATIC_DIR}")
    _sweep_old_uploads()
    state = App(args)
    app = build_app(state)

    # uvicorn.run owns the loop that /ws captures for broadcasts and blocks
    # until shutdown, so the server stays up after startup.
    print(f"[gui] open http://{args.host}:{args.port}/   (server pid {os.getpid()})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
