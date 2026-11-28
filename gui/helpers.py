"""Pure helpers and constants for the web console.

No FastAPI/uvicorn imports here: this module is safe to import from the app
state, the route layer and the tests alike.
"""

from pathlib import Path

from kg.flow_model import get_flow_model

# Captured on the first /ws so worker threads can schedule broadcasts onto the loop.
# A holder (not a module attribute) so the reference stays shared across modules.
class _EventLoopHolder:
    loop = None


EVENT_LOOP = _EventLoopHolder()

DEFAULT_PORT = 8787
# The HTMX console is the sole frontend. Its HTMX/Alpine libs are vendored under
# static-htmx/vendor, so it needs no CDN and works in an air-gapped deployment.
STATIC_DIR = Path(__file__).resolve().parent / "static-htmx"

# Captured on the first /ws so worker threads can schedule broadcasts onto the loop.

# The models were trained on different feature distributions, so scapy stays the
# decider on reassembled wire flows; dual inference is a gated second opinion.
# A tshark call must beat scapy by this margin to override it.
DUAL_MODEL = False
DUAL_MODEL_MARGIN = 0.05

# Gate the ATTACKS stat on confidence: low-certainty non-Benign calls are shown
# as uncertain rather than as confident attacks.
ATTACK_CONF_THRESHOLD = 0.5


def _runtime_flags(args):
    """CLI KG/RAG opt-outs that route-driven model reloads must preserve.

    ``/api/run_pcap`` and ``/api/switch_source`` rebuild an argparse Namespace;
    hard-coding ``rag=True, kg=True`` there silently re-enabled both layers
    for users who started with ``--no-rag`` / ``--no-kg``.
    """
    return dict(
        rag=bool(getattr(args, "rag", True)),
        kg=bool(getattr(args, "kg", True)),
        flow_model=getattr(args, "flow_model", None) or get_flow_model(),
        # Preserve an explicit --no-dual-write across route-driven model reloads.
        dual_write=getattr(args, "dual_write", None),
    )


def _normalize_cap(value):
    """One flow-cap semantic: 0 / None / negative all mean 'no cap'."""
    return int(value) if value is not None and int(value) > 0 else None


_PCAP_SUFFIXES = (".pcap", ".pcapng")


def _is_pcap(path):
    return bool(path) and str(path).lower().endswith(_PCAP_SUFFIXES)


def _file_for_source(state, source):
    """Return the file THIS source should read, never a pcap for csv.

    A browser pcap upload replaces ``params['file']`` with a temp pcap path. The
    source switcher used that path for csv too, so the header advertised
    ``source csv [tmpXXXX.pcap]`` and Play would try to parse the pcap as CSV.
    The two source files are tracked separately; this helper resolves the
    active one with fallbacks for older callers/fake states that lack the keys.
    """
    params = getattr(state, "params", {}) or {}
    home = getattr(state, "_home_params", {}) or {}
    args = getattr(state, "args", None)
    if source == "live":
        return None
    if source == "pcap":
        for cand in (params.get("pcap_file"),
                     params.get("file") if _is_pcap(params.get("file")) else None,
                     home.get("file") if _is_pcap(home.get("file")) else None,
                     getattr(args, "file", None) if _is_pcap(getattr(args, "file", None)) else None):
            if cand:
                return cand
        return None
    # csv: prefer the remembered CSV file, then a non-pcap home/CLI file.
    for cand in (params.get("csv_file"),
                 home.get("file") if not _is_pcap(home.get("file")) else None,
                 getattr(args, "file", None) if not _is_pcap(getattr(args, "file", None)) else None,
                 getattr(args, "file_opt", None)):
        if cand and not _is_pcap(cand):
            return cand
    return None


def _pcap_display_name(state, path=None):
    """Prefer the upload's original name over its random temp filename."""
    params = getattr(state, "params", {}) or {}
    return (params.get("pcap_display")
            or (Path(path).name if path else None)
            or params.get("staged_file"))


