"""Deterministic, engine-agnostic builder that turns RAG artifacts into graph nodes/edges.

The KG is a derived index of the RAG layer, so it can be rebuilt or deleted without
touching the RAG; results are plain dicts handed to a :class:`kg.engine.KGEngine`.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from text_utils import norm_key

from .engine import KGEngine, NodeSpec, RelSpec, ACI_IOT_CLASSES


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Datasets"
RAG = DATA / "rag_data"
ARTIFACTS = ROOT / "artifacts"
STIX_REPO = DATA / "attack-stix-data-master"

STIX_CHUNKS = RAG / "chunks" / "stix_chunks.json"
MITIGATION_CHUNKS = RAG / "chunks" / "mitigation_chunks.json"
NVD_CHUNKS = RAG / "chunks" / "nvd_chunks.json"
CLASS_PROFILES = ARTIFACTS / "knowledge" / "class_profiles.json"

# Kuzu caps stored list-property length; Neo4j has no such cap.
_MAX_DESC = 400


def _cpu_count() -> int:
    """Usable CPU count from the affinity mask (respects container/cgroup limits).

    ``os.cpu_count()`` alone reports host cores and would oversubscribe a limited
    container, so fall back to it only when affinity is unavailable.
    """
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


#: Cap on auto-detected construction workers: a big host reports many CPUs, and a
#: large process pool each holding a slice of the CVE rows would inflate memory.
_MAX_CONSTRUCT_WORKERS = 8

#: Max seconds to wait for a process-pool future before degrading to sequential.
#: Sequential construction is ~15s for the current artifacts, so this is generous.
_POOL_TIMEOUT_S = 120


def _map_parallel(fn, rows: list, workers: int | None = None,
                  *extra_args) -> list:
    """Run ``fn(chunk, *extra_args)`` over disjoint, in-order chunks of ``rows``.

    Results are concatenated in chunk order, matching the sequential output;
    ``fn`` must be module-level/picklable (processes beat the GIL for CPU work).
    ``workers=None`` auto-detects, ``1`` runs inline, ``>1`` uses a process pool.

    The pool is bounded: if a worker hangs or the pool dies, we degrade to
    sequential rather than wait forever. Sequential construction is the default
    for good reason — see the CLI help — and is only a few seconds for the
    current artifact sizes.
    """
    n = len(rows)
    if workers is None:
        workers = min(_MAX_CONSTRUCT_WORKERS, _cpu_count())
    workers = max(1, workers)
    if n == 0 or workers == 1:
        return fn(rows, *extra_args)
    n_chunks = min(workers, n)
    step = -(-n // n_chunks)  # ceil division
    chunks = [rows[i:i + step] for i in range(0, n, step)]
    if n_chunks == 1:
        return fn(rows, *extra_args)
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures import TimeoutError as FutureTimeoutError
    pool = ProcessPoolExecutor(max_workers=n_chunks)
    try:
        futs = [pool.submit(fn, chunk, *extra_args) for chunk in chunks]
        results = [f.result(timeout=_POOL_TIMEOUT_S) for f in futs]  # preserves order
    except Exception as e:
        pool.shutdown(wait=False, cancel_futures=True)
        print(f"  [kg] process pool failed ({type(e).__name__}: {e}); "
              "falling back to sequential construction", flush=True)
        return fn(rows, *extra_args)
    else:
        pool.shutdown(wait=True)
    out = []
    for r in results:
        out.extend(r)
    return out


# ACI_IOT_CLASSES lives in engine.py as the shared source of truth: store.py imports
# SCHEMA from builder.py at import time, so defining it here would be circular.
# Values are norm_key form (lowercased, spaces removed) so membership checks match.


#: The graph schema. Property names double as the Cypher property names and the
#: keys the query layer reads, so they are chosen to be stable and descriptive.
SCHEMA = {
    "nodes": [
        NodeSpec("Tactic", (("name", "STRING"),)),
        NodeSpec("Technique", (
            ("name", "STRING"), ("code", "STRING"),
            ("summary", "STRING"), ("collection", "STRING"),
        )),
        NodeSpec("Mitigation", (
            ("name", "STRING"), ("summary", "STRING"), ("collection", "STRING"),
        )),
        NodeSpec("CWE", (("name", "STRING"), ("title", "STRING"))),
        NodeSpec("CVE", (
            ("id", "STRING"), ("name", "STRING"),
            ("summary", "STRING"), ("severity", "STRING"),
            ("kev", "BOOL"), ("kev_name", "STRING"),
        )),
        NodeSpec("AttackClass", (
            ("name", "STRING"), ("dataset", "STRING"),
            ("label", "STRING"), ("definition", "STRING"),
            ("mitigations", "STRING"),  # class-specific mitigations from 27b profile
        )),
    ],
    "rels": [
        RelSpec("USES", "Technique", "Tactic"),
        RelSpec("SUBTECHNIQUE_OF", "Technique", "Technique"),
        RelSpec("MITIGATES", "Mitigation", "Technique"),
        RelSpec("EXPLOITS", "CVE", "CWE"),
        # One edge per exact technique component named in a KEV description, so the
        # KEV join is exact-membership over endpoints rather than a substring test.
        RelSpec("HAS_COMPONENT", "CVE", "Technique"),
        RelSpec("INSTANCE_OF", "AttackClass", "Technique"),
    ],
}


def _short(text: str, limit: int = _MAX_DESC) -> str:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    return text[:limit]


def _load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _stix_repo_tactics() -> dict:
    """{technique-name: [tactics]} read from the raw STIX bundles.

    The shipped chunk file has no tactics, so they come from the raw repo;
    descriptions still come from the chunks to keep KG text identical to RAG text.
    """
    out: dict = {}
    try:
        files = [f for f in STIX_REPO.rglob("*.json")
                 if "index.json" not in f.name and "stix_chunks" not in f.name]
    except OSError:
        return out
    for f in sorted(files):
        try:
            bundle = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        objs = bundle.get("objects") if isinstance(bundle, dict) else (
            bundle if isinstance(bundle, list) else [])
        for o in objs:
            if not isinstance(o, dict) or o.get("type") != "attack-pattern":
                continue
            name = (o.get("name") or "").strip()
            if not name or name in out:
                continue
            tacs = [p["phase_name"] for p in (o.get("kill_chain_phases") or [])
                    if p.get("phase_name")]
            if tacs:
                out[name] = tacs
    return out


def _section_stix(stix: list, tactics_by_name: dict | None = None):
    """Technique + Tactic nodes/USES edges; tactics come from ``tactics_by_name``
    (raw STIX), not the chunk file's possibly-empty ``tactics`` field.
    """
    tactics_by_name = tactics_by_name or {}
    techniques, tactics, uses = {}, {}, []
    for c in stix:
        name = (c.get("name") or "").strip()
        if not name:
            continue
        techniques.setdefault(name, {
            "name": name, "code": c.get("id") or "",
            "summary": _short(c.get("description", "")),
            "collection": c.get("source_type") or "STIX_DATA",
        })
        for tac in tactics_by_name.get(name, []):
            tac = str(tac).strip()
            if tac:
                tactics[tac] = {"name": tac}
                uses.append((name, tac))
    return list(techniques.values()), list(tactics.values()), uses


def _section_mitigation(mit: list, tech_names: set):
    """Mitigation nodes/edges; MITIGATES only to techniques present in the graph."""
    mitigations, mitigates = {}, []
    for c in mit:
        name = (c.get("name") or "").strip()
        if not name:
            continue
        mitigations.setdefault(name, {
            "name": name, "summary": _short(c.get("description", "")),
            "collection": c.get("source_type") or "ATT&CK",
        })
        for ref in c.get("mitigates") or []:
            tname = (ref.get("name") or "").strip()
            if tname in tech_names:
                mitigates.append((name, tname))
    return list(mitigations.values()), mitigates


def _section_cve(nvd: list, tech_names: set, construct_workers: int | None = None):
    """CVE + CWE nodes and EXPLOITS edges parsed from nvd_chunker's ``content`` format.

    KEV components use exact multi-word matches (HAS_COMPONENT), not noisy substrings;
    ``construct_workers`` (None = auto) parallelizes via :func:`_map_parallel`.
    """
    # Per-CVE work is pure and row-parallel; the lowered->original map is pickled
    # into each worker once.
    lowered_to_orig: dict[str, str] = {
        t.lower(): t for t in tech_names if " " in t
    }
    per_row = _map_parallel(_section_cve_chunk, nvd, construct_workers,
                            lowered_to_orig)
    # dict.update keeps an existing key's position while replacing its value, so
    # duplicate CVE ids retain first-seen order and last-seen values.
    cves: dict[str, dict] = {}
    cwe_titles: dict[str, dict] = {}
    exploits: list[tuple] = []
    matched_by: dict[str, list[str]] = {}
    for row in per_row:
        cid, cve_node, cwe_new, exp, matched = row
        cves.update({cid: cve_node})
        for k, v in cwe_new:
            cwe_titles.setdefault(k, v)
        if exp:
            exploits.extend(exp)
        if matched:
            matched_by[cid] = matched
    return list(cves.values()), list(cwe_titles.values()), exploits, matched_by


def _section_cve_chunk(nvd_chunk: list,
                        lowered_to_orig: dict[str, str]):
    """Picklable per-chunk worker for :func:`_section_cve` (module-level for spawn/fork).

    Returns ``(cid, cve_node, cwe_new, exploits, matched)`` per valid row, in chunk order.
    """
    out: list[tuple] = []
    for c in nvd_chunk:
        cid = (c.get("id") or "").strip()
        content = c.get("content") or ""
        if not cid or "Vulnerability:" not in content:
            continue  # not a chunked CVE (defensive)
        cve_node = {"id": cid, "name": cid,
                    "summary": _short(c.get("description", "") or content[:_MAX_DESC])}
        # Scan pre-lowered candidate names against one lowered copy of the content,
        # computed once per CVE rather than once per candidate.
        content_lower = content.lower()
        matched = [orig for low, orig in lowered_to_orig.items()
                   if low in content_lower]
        if "Known to be exploited" in content:
            cve_node["kev"] = True
            m = re.search(r"CISA KEV: ([^.)]+)\)", content)
            cve_node["kev_name"] = m.group(1).strip() if m else ""
        else:
            cve_node["kev"] = False
            cve_node["kev_name"] = ""
        m_sev = re.search(r"Severity: ([\d.]+ [A-Z]+)", content)
        cve_node["severity"] = m_sev.group(1) if m_sev else ""
        # CWEs from the Weakness section; dedup happens on merge.
        cwe_new, exp = [], []
        for num in _CWE_RE.findall(content):
            key = f"CWE-{num}"
            exp.append((cid, key))
            cwe_new.append((key, {"name": key,
                                  "title": f"CWE-{num} (DoS family)" if _is_dos_cwe(num) else key}))
        out.append((cid, cve_node, cwe_new, exp, matched))
    return out


#: Compiled once at module level so the per-row worker doesn't recompile per CVE.
_CWE_RE = re.compile(r"CWE-(\d+)")


def _is_dos_cwe(num: str) -> bool:
    return num in {"400", "401", "248", "252", "770", "772", "835"}


def _section_classes(profiles: dict, tech_names: set,
                     cve_cwe_tech: dict | None = None):
    """AttackClass nodes plus INSTANCE_OF edges for verified profile references.

    Each profile key is a norm_key and ``dataset`` records which label scheme produced
    it. Classes verified only by CVEs are wired via the CVE→technique mapping; edges
    are emitted only when the referenced technique exists in the graph.
    """
    classes, instance_of = {}, []
    for key, prof in profiles.items():
        labels = prof.get("labels") or []
        if not labels:
            continue
        ds = "aci-iot" if any(_looks_aci(l) for l in labels) else "merged"
        # Only the deployed ACI-IoT classes are in the graph; the retired MERGED
        # taxonomy (its own dataset) is not built, even though its profiles
        # still live in the class-profiles file.
        if ds != "aci-iot":
            continue
        class_mits = [m.get("name") for m in (prof.get("mitigations") or []) if m.get("name")]
        classes.setdefault(key, {
            "name": key, "dataset": ds,
            "label": labels[0], "definition": _short(prof.get("definition", ""), 600),
            "mitigations": ", ".join(class_mits) if class_mits else None,
        })
        for v in prof.get("verified") or []:
            tname = (v.get("name") or "").strip()
            if tname in tech_names:
                instance_of.append((key, tname))
        if cve_cwe_tech:
            for v in prof.get("verified") or []:
                cve_id = v.get("id")
                if cve_id and cve_id.startswith("CVE-"):
                    for tname in cve_cwe_tech.get(cve_id, set()):
                        if tname in tech_names:
                            if (key, tname) not in instance_of:
                                instance_of.append((key, tname))
    return list(classes.values()), instance_of


def _looks_aci(label: str) -> bool:
    """True when ``label`` is an ACI-IoT class norm-key (exact membership check)."""
    return norm_key(label) in ACI_IOT_CLASSES


class Build:
    """Everything a graph build needs, as plain node/edge lists."""

    def __init__(self, stix=None, mit=None, nvd=None, profiles=None,
                 construct_workers: int | None = None):
        stix = stix if stix is not None else _load_json(STIX_CHUNKS) or []
        mit = mit if mit is not None else _load_json(MITIGATION_CHUNKS) or []
        nvd = nvd if nvd is not None else _load_json(NVD_CHUNKS) or []
        prof_data = profiles if profiles is not None else _load_json(CLASS_PROFILES) or {}
        profiles = prof_data.get("classes", prof_data)

        # Tactics come from raw STIX (chunks have none); descriptions stay from
        # the chunks to match the RAG.
        tactics_by_name = None if stix is None else _stix_repo_tactics()
        (self.techniques, self.tactics, self.uses) = _section_stix(stix, tactics_by_name)
        tech_names = {t["name"] for t in self.techniques}
        (self.mitigations, self.mitigates) = _section_mitigation(mit, tech_names)
        # matched_by maps each CVE id to component technique names in its description.
        (self.cves, self.cwes, self.exploits, matched_by) = _section_cve(
            nvd, tech_names, construct_workers=construct_workers)
        # One HAS_COMPONENT pair per matched component, so the KEV join is
        # exact-membership over endpoints rather than a substring test.
        self.component_pairs = [(cid, comp) for cid, comps in matched_by.items()
                                for comp in comps]
        # Wire CVE-only classes via description matches: there is no CWE->Technique
        # edge to traverse, so the description is the only per-CVE signal.
        cve_to_tech_names = {cid: list(comps) for cid, comps in matched_by.items()}
        (self.classes, self.instance_of) = _section_classes(
            profiles, tech_names, cve_to_tech_names)

        self.counts = {
            "tactic": len(self.tactics), "technique": len(self.techniques),
            "mitigation": len(self.mitigations), "cwe": len(self.cwes),
            "cve": len(self.cves), "attack_class": len(self.classes),
            "USES": len(self.uses), "MITIGATES": len(self.mitigates),
            "EXPLOITS": len(self.exploits), "HAS_COMPONENT": len(self.component_pairs),
            "INSTANCE_OF": len(self.instance_of),
        }


#: Flow-graph tables. They share the Kuzu database with the KG (so the
#: Flow->Class->Technique->Tactic join works) but live in a separate Neo4j DB.
FLOW_SCHEMA = {
    "nodes": [
        # Host PK is its `ip`; the flow's src/dst edges match Host on `ip`.
        NodeSpec("Host", (("ip", "STRING"),)),
        NodeSpec("Subnet", (("name", "STRING"),)),
        NodeSpec("Flow", (
            ("flow_id", "STRING"), ("src_ip", "STRING"), ("dst_ip", "STRING"),
            ("src_port", "INT64"), ("dst_port", "INT64"),
            ("label", "STRING"), ("confidence", "DOUBLE"),
            ("predicted", "STRING"), ("ts", "INT64"), ("ts2", "INT64"),
        )),
    ],
    "rels": [
        RelSpec("FROM", "Flow", "Host"),
        RelSpec("TO", "Flow", "Host"),
        RelSpec("PREDICTED_IN", "Flow", "AttackClass"),
        RelSpec("BELONGS_TO", "Host", "Subnet"),
    ],
}

#: Reversible replacement: the flow is an edge carrying all per-event properties.
#: `class` is the resolved AttackClass.name; the two aggregate edges attach the
#: ATT&CK chain to hosts without one edge per flow.
_FLOW_CLASS_EDGE_PROPS = (
    ("class", "STRING"), ("flows", "INT64"), ("last_ts", "INT64"),
)
FLOW_REL_SCHEMA = {
    "nodes": [
        NodeSpec("Host", (("ip", "STRING"),)),
        NodeSpec("Subnet", (("name", "STRING"),)),
    ],
    "rels": [
        RelSpec("FLOWS_TO", "Host", "Host", (
            ("flow_id", "STRING"), ("src_ip", "STRING"), ("dst_ip", "STRING"),
            ("src_port", "INT64"), ("dst_port", "INT64"),
            ("label", "STRING"), ("confidence", "DOUBLE"),
            ("predicted", "STRING"), ("class", "STRING"),
            ("ts", "INT64"), ("ts2", "INT64"),
        )),
        RelSpec("USED_CLASS", "Host", "AttackClass", _FLOW_CLASS_EDGE_PROPS),
        RelSpec("TARGETED_BY", "Host", "AttackClass", _FLOW_CLASS_EDGE_PROPS),
        RelSpec("BELONGS_TO", "Host", "Subnet"),
    ],
}


def apply_schema(engine: KGEngine, with_flow: bool = True) -> None:
    """Declare the KG schema and, during validation, both flow models."""
    engine.declare(SCHEMA["nodes"], SCHEMA["rels"])
    if with_flow:
        # Both models are always declared: KG_FLOW_MODEL flips which one queries
        # use, and KG_FLOW_DUAL_WRITE controls which ones receive writes.
        engine.declare(FLOW_SCHEMA["nodes"], FLOW_SCHEMA["rels"])
        engine.declare(FLOW_REL_SCHEMA["nodes"], FLOW_REL_SCHEMA["rels"])


#: Below this many rows a section runs as one task; slicing small tables only
#: adds scheduling noise.
_SPLIT_THRESHOLD = 1024

#: Which Build attribute holds each node table's rows.
_NODE_ATTR = {
    "Tactic": "tactics", "Technique": "techniques", "Mitigation": "mitigations",
    "CWE": "cwes", "CVE": "cves", "AttackClass": "classes",
}

#: Which Build attribute holds each edge type's (src, dst) pairs.
_EDGE_SRC_ATTR = {
    "USES": "uses", "SUBTECHNIQUE_OF": None,  # no subtechniques in current build
    "MITIGATES": "mitigates", "EXPLOITS": "exploits",
    "HAS_COMPONENT": "component_pairs",
    "INSTANCE_OF": "instance_of",
}


def populate(engine: KGEngine, build: Build, batch: int | None = None,
             workers: int = 1) -> dict:
    """Write all nodes then edges of ``build`` into ``engine``; return ``{section: rows_written}``.

    Nodes must precede edges (missing endpoints silently no-op). With a thread-safe
    engine, sections above ``_SPLIT_THRESHOLD`` rows are sliced across a thread pool;
    ``batch`` overrides the UNWIND chunk size.
    """
    tech_by_name = {t["name"]: t["name"] for t in build.techniques}
    matched_pairs = [(cve, comp) for cve, comp in build.component_pairs
                     if comp in tech_by_name]

    # Keys are the schema's canonical names so ``written`` matches verification.
    node_sections = []
    for spec in SCHEMA["nodes"]:
        rows = getattr(build, _NODE_ATTR.get(spec.label, ""), None)
        if not rows:
            continue
        node_sections.append((spec, rows))
    # Technique-keyed destinations are remapped through the names in this build.
    edge_sections = []
    for spec in SCHEMA["rels"]:
        attr = _EDGE_SRC_ATTR.get(spec.rel_type)
        pairs = getattr(build, attr, None) if attr else None
        if not pairs:
            continue  # no rows for this edge type in this build
        src = [s for s, _ in pairs]
        if spec.rel_type in ("MITIGATES", "INSTANCE_OF"):
            dst = [tech_by_name.get(d) for s, d in pairs]
        elif spec.rel_type == "HAS_COMPONENT":
            # Only link components that matched a Technique node; the rest would no-op.
            dst = [k for _, k in matched_pairs]
            src = [c for c, _ in matched_pairs]
        else:
            dst = [d for _, d in pairs]
        # Several source records can resolve to the same pair: STIX chunks with
        # different IDs but one technique name (USES), and class profiles with
        # repeated verified entries (INSTANCE_OF). Nodes are keyed by name, so
        # writing every row would create indistinguishable parallel edges.
        seen: set[tuple] = set()
        unique_src, unique_dst = [], []
        for s, d in zip(src, dst):
            if (s, d) in seen:
                continue
            seen.add((s, d))
            unique_src.append(s)
            unique_dst.append(d)
        edge_sections.append((spec, unique_src, unique_dst))

    written: dict[str, int] = {}
    can_parallel = workers > 1 and engine.thread_safe
    import threading
    _written_lock = threading.Lock()  # guards `written` on the parallel path

    def _do_node(spec, rows):
        print(f"  [kg] writing {spec.label}: {len(rows)} row(s) ...", flush=True)
        n = engine.upsert(spec, rows, batch=batch)
        print(f"  [kg]   {spec.label}: done", flush=True)
        with _written_lock:
            written[spec.label] = written.get(spec.label, 0) + n

    def _do_edge(spec, src_keys, dst_keys):
        print(f"  [kg] writing edge {spec.rel_type}: {len(src_keys)} row(s) ...", flush=True)
        n = engine.link(spec, src_keys, dst_keys, batch=batch)
        print(f"  [kg]   {spec.rel_type}: done", flush=True)
        with _written_lock:
            written[spec.rel_type] = written.get(spec.rel_type, 0) + n

    def _run_phase(section_fns):
        """Run a phase; large sections are sliced into up to ``workers`` tasks when parallel."""
        if not can_parallel:
            for do, args, size, label in section_fns:
                do(*args)
            return
        from concurrent.futures import ThreadPoolExecutor
        tasks = []
        for do, args, size, label in section_fns:
            if size > _SPLIT_THRESHOLD:
                n = min(workers, size)
                step = -(-size // n)  # ceil division
                for i in range(0, size, step):
                    # Slice only list args (row/key lists); the NodeSpec/RelSpec is
                    # constant per section and not per-row data, so pass it whole.
                    tasks.append((do, tuple(
                        a[i:i + step] if isinstance(a, list) else a
                        for a in args), label))
            else:
                tasks.append((do, args, label))
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for f in [pool.submit(do, *args) for do, args, _ in tasks]:
                f.result()  # propagate any exception

    # Phase 1: nodes (all must finish before edges reference them).
    _run_phase([
        (_do_node, (spec, rows), len(rows), spec.label)
        for spec, rows in node_sections
    ])
    # Phase 2: edges (independent of each other once every node exists).
    _run_phase([
        (_do_edge, (spec, src_keys, dst_keys), len(src_keys), spec.rel_type)
        for spec, src_keys, dst_keys in edge_sections
    ])

    return written

def build_into(engine: KGEngine, build: Build | None = None, with_flow: bool = True,
               batch: int | None = None, workers: int = 1) -> dict:
    """Declare the schema, populate it, and return verification counts for nodes and rels."""
    build = build or Build()
    apply_schema(engine, with_flow=with_flow)
    written = populate(engine, build, batch=batch, workers=workers)
    node_counts = {label: engine.count(label) for label in
                   ("Tactic", "Technique", "Mitigation", "CWE", "CVE", "AttackClass")}
    rel_counts = {rel.rel_type: engine.count_rel(rel.rel_type, rel.src_label, rel.dst_label)
                  for rel in SCHEMA["rels"]}
    return {"extracted": build.counts, "in_graph": node_counts,
            "in_graph_rels": rel_counts, "written": written}
