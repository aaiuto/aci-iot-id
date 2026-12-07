"""Query API over the knowledge graph, consumed by RAG enrichment and the flow join.

Engine-agnostic over ``KGEngine``; ``get_engine`` picks Neo4j or a Kuzu fallback
from env vars so callers never import a concrete backend.
"""

from __future__ import annotations

import os
import time
from typing import Any

from text_utils import norm_key

from . import queries
from .engine import KGEngine, NodeSpec, RelSpec, ACI_IOT_CLASSES
from .flow_model import (NODE, RELATIONSHIP, get_flow_model, get_write_models)

# Flow tables share the Kuzu DB with the KG so the tactic join works without cross-DB links.
# Both models are declared during the reversible validation window: the legacy
# (:Flow)-[:FROM]/[:TO]/[:PREDICTED_IN] tables and the new (:Host)-[:FLOWS_TO]->(:Host)
# tables. KG_FLOW_MODEL selects which one queries use.
FLOW_NODE_SPECS = [
    NodeSpec("Host", (("ip", "STRING"),)),
    NodeSpec("Subnet", (("name", "STRING"),)),
    NodeSpec("Flow", (
        ("flow_id", "STRING"), ("src_ip", "STRING"), ("dst_ip", "STRING"),
        ("src_port", "INT64"), ("dst_port", "INT64"),
        ("label", "STRING"), ("confidence", "DOUBLE"),
        ("predicted", "STRING"), ("ts", "INT64"), ("ts2", "INT64"),
    )),
]
FLOW_REL_SPECS = [
    RelSpec("FROM", "Flow", "Host"),
    RelSpec("TO", "Flow", "Host"),
    RelSpec("PREDICTED_IN", "Flow", "AttackClass"),
    RelSpec("BELONGS_TO", "Host", "Subnet"),
]

# Relationship model: the flow is an edge and carries every per-event property.
# `class` is the resolved AttackClass.name (aliases applied), used for the
# property join to ATT&CK techniques/tactics. The two aggregate edges are
# per host/class (not per flow) so the Neo4j Browser graph stays readable while
# still connecting hosts to the KG chain.
FLOW_NODE_SPECS_REL = [
    NodeSpec("Host", (("ip", "STRING"),)),
    NodeSpec("Subnet", (("name", "STRING"),)),
]
FLOW_CLASS_EDGE_PROPS = (
    ("class", "STRING"), ("flows", "INT64"), ("last_ts", "INT64"),
)
FLOW_REL_SPECS_REL = [
    # Kuzu treats labels case-insensitively, so this cannot be named FLOW while
    # the legacy :Flow node table is also declared during the reversible window.
    RelSpec("FLOWS_TO", "Host", "Host", (
        ("flow_id", "STRING"), ("src_ip", "STRING"), ("dst_ip", "STRING"),
        ("src_port", "INT64"), ("dst_port", "INT64"),
        ("label", "STRING"), ("confidence", "DOUBLE"),
        ("predicted", "STRING"), ("class", "STRING"),
        ("ts", "INT64"), ("ts2", "INT64"),
    )),
    RelSpec("USED_CLASS", "Host", "AttackClass", FLOW_CLASS_EDGE_PROPS),
    RelSpec("TARGETED_BY", "Host", "AttackClass", FLOW_CLASS_EDGE_PROPS),
    RelSpec("BELONGS_TO", "Host", "Subnet"),
]

# Session nodes: one source IP's ordered attack sequence, each :STEP pointing at
# its predicted :AttackClass. Declared alongside flow tables for Kuzu's single DB.
SESSION_NODE_SPECS = [
    # Kuzu reserves start/end, hence t_start/t_end. dst_subnet (first attack's /24)
    # is set only for src->dst/24 grouping.
    NodeSpec("Session", (
        ("id", "STRING"), ("src_ip", "STRING"), ("dst_subnet", "STRING"),
        ("t_start", "INT64"), ("t_end", "INT64"),
        ("n_flows", "INT64"), ("n_attack", "INT64"),
    )),
]
#: ``step_idx``/``step_ts`` avoid Kuzu-reserved idx/ts: a step's position and timestamp.
STEP_REL_SPEC = RelSpec("STEP", "Session", "AttackClass",
                        props=(("step_idx", "INT64"), ("step_ts", "INT64")))


#: Predicted norm-keys stored under a different AttackClass node.
#: Reserved as a seam for classes whose profile key differs from the
#: model-emitted name; the deployed 13-class taxonomy needs no aliases.
#: RAG twin: rag_integration.DEFAULT_CLASS_ALIASES.
CLASS_ALIASES: dict = {}


def resolve_class_key(label: str) -> str:
    """The ``AttackClass.name`` a predicted class must match: norm_key remapped through CLASS_ALIASES.
    Every Feature-1 query and PREDICTED_IN/STEP endpoint goes through this single seam.
    """
    key = norm_key(label)
    return CLASS_ALIASES.get(key, key)


def _is_attack(label: str) -> bool:
    """True for a predictable attack class norm-key (benign/unknown are False).

    Uses the raw name, not ``resolve_class_key``: aliases map to KG node names,
    a different namespace from the model's classes.
    """
    key = norm_key(label)
    return key in ACI_IOT_CLASSES and key != "benign"


def _build_kuzu(db_path: str | None) -> KGEngine:
    """Build the embedded Kuzu engine at the configured or default DB path."""
    from .kuzu_engine import KuzuEngine
    from pathlib import Path as _P
    path = db_path or os.environ.get("KG_PATH") or str(
        _P(__file__).resolve().parent.parent / "artifacts" / "knowledge" / "kg.kuzu")
    # Kuzu cannot recreate an existing DB in place, so remove it first (dir in older
    # versions, single file + wal/log in 0.11) unless KG_REBUILD=0.
    rebuild = os.environ.get("KG_REBUILD", "1") != "0"
    if rebuild:
        import shutil
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        elif os.path.exists(path):
            os.remove(path)
        for wal in (path + ".wal", path + ".log"):
            if os.path.exists(wal):
                os.remove(wal)
    eng = KuzuEngine(path)
    # Declare idempotently on every open, not just after a rebuild: an existing
    # DB (KG_REBUILD=0) may predate the reversible relationship model, and Kuzu
    # cannot create a missing table at write time. declare() ignores existing tables.
    from .builder import SCHEMA
    eng.declare(SCHEMA["nodes"], SCHEMA["rels"])
    eng.declare(SESSION_NODE_SPECS, [STEP_REL_SPEC])
    eng.declare(FLOW_NODE_SPECS, FLOW_REL_SPECS)
    eng.declare(FLOW_NODE_SPECS_REL, FLOW_REL_SPECS_REL)
    return eng


def _build_neo4j(database: str, db_path: str | None = None) -> KGEngine:
    """Build the Neo4j engine; ``verify_connectivity()`` raises when the server is down,
    which is the signal get_engine uses to fall back to Kuzu.
    """
    from .neo4j_engine import Neo4jEngine
    engine = Neo4jEngine(database=database)
    # ``aci-iot-kg`` may not exist on a fresh install; create it idempotently via
    # the system DB (available in both editions since 4.3). The original graph is untouched.
    try:
        engine.ensure_database()
    except Exception as e:
        print(f"  note: could not auto-create Neo4j db '{database}' ({e}); "
              f"create it manually in Neo4j or build into an existing db "
              f"via KG_KG_DB")
    return engine


def get_engine(name: str | None = None, db_path: str | None = None,
               database: str | None = None) -> KGEngine:
    """Build the configured engine: ``auto`` tries Neo4j and falls back to embedded Kuzu,
    so the same code runs with or without a server. Explicit ``KG_ENGINE`` forces one backend.
    """
    name = (name or os.environ.get("KG_ENGINE", "auto")).lower()
    database = database or os.environ.get("KG_KG_DB", "aci-iot-kg")

    if name == "auto":
        try:
            engine = _build_neo4j(database, db_path)
            print(f"  [kg] engine: Neo4j ({engine.uri}, db '{engine.database}')")
            return engine
        except Exception as e:
            print(f"  [kg] Neo4j unavailable ({type(e).__name__}: {e}); "
                  f"falling back to embedded Kuzu.")
            try:
                engine = _build_kuzu(db_path)
            except ModuleNotFoundError:
                # Both backends unavailable: continue without the KG rather than dumping a traceback.
                print("  [kg] Kuzu fallback also unavailable (the 'kuzu' package "
                      "is not installed here). Continuing without the knowledge graph.")
                print("       - To use Neo4j: start it (Neo4j Desktop) and re-run.")
                print("       - To use the Kuzu fallback: pip install kuzu")
                return None
            print(f"  [kg] engine: Kuzu ({os.environ.get('KG_PATH') or 'artifacts/knowledge/kg.kuzu'})")
            return engine
    if name == "kuzu":
        return _build_kuzu(db_path)
    if name == "neo4j":
        return _build_neo4j(database, db_path)
    raise ValueError(f"unknown KG_ENGINE: {name!r} (expected 'auto', 'kuzu', or 'neo4j')")


class GraphIntegrator:
    def __init__(self, engine: KGEngine, flow_model: str | None = None,
                 dual_write: bool | None = None):
        self.engine = engine
        # Reversible switch: queries use `flow_model`; writes use both models by
        # default so flipping KG_FLOW_MODEL back to `node` needs no rebuild.
        self.flow_model = get_flow_model(flow_model)
        self.write_models = get_write_models(self.flow_model, dual_write)
        # Per-integrator monotonic sub-second counter; survives across ingest calls.
        self._ts2_next = 0

    def _next_ts2(self) -> int:
        """Next sub-second counter value: ``ts`` stays whole-seconds for the window
        query, while this strictly increasing value prevents same-second ties.
        """
        self._ts2_next += 1
        return self._ts2_next

    def _ts2_of(self, f: dict, ts: int) -> int:
        """Microsecond ordering value: caller-supplied ``ts2`` or ``ts * 1_000_000``
        plus a counter wrapped with ``% 1_000_000`` so it never collides with the
        next whole second.
        """
        ts2 = f.get("ts2")
        if ts2 is not None:
            return int(ts2)
        return ts * 1_000_000 + (self._next_ts2() % 1_000_000)

    def class_exists(self, label: str) -> dict | None:
        rows = self.engine.run(queries.CLASS_EXISTS, {"cls": resolve_class_key(label)})
        return rows[0] if rows else None

    def class_brief(self, label: str) -> dict:
        """Run every Feature-1 query for a class and return plain structures.

        A class absent from the graph yields ``found=False`` with empty lists so
        callers can fall back to the RAG path.
        """
        # Use resolve_class_key so aliased names hit the node that carries the content.
        key = resolve_class_key(label)
        exists = self.class_exists(label)
        brief = {
            "key": key, "found": exists is not None,
            "dataset": exists.get("dataset") if exists else None,
            "label": exists.get("label") if exists else None,
            "tactics": self.engine.run(queries.ACTIVE_TACTICS, {"cls": key}),
            "shared_classes": self.engine.run(queries.SHARED_CLASSES, {"cls": key}),
            "kev": self.engine.run(queries.KEV_RELATED, {"cls": key}),
            # Prefer profile mitigations (from the build-time analysis) over generic ATT&CK ones,
            # but keep both: the ATT&CK set is technique-linked and has summaries.
            "mitigations": self._safe_profile_mitigations(key),
            "attack_mitigations": self.engine.run(queries.CLASS_MITIGATIONS, {"cls": key}),
            "cves": self.engine.run(queries.CLASS_CVES, {"cls": key}),
            "weaknesses": self.engine.run(queries.CLASS_WEAKNESSES, {"cls": key}),
            "techniques": self.engine.run(queries.CLASS_TECHNIQUES, {"cls": key}),
        }
        # Kuzu can't slice in-Cypher, so trim the sample lists here (Python).
        for t in brief["tactics"]:
            if isinstance(t.get("techniques_sample"), list):
                t["techniques_sample"] = t["techniques_sample"][:5]
        for r in brief["kev"]:
            if isinstance(r.get("techniques_sample"), list):
                r["techniques_sample"] = r["techniques_sample"][:5]
        # has_value distinguishes "found" from "has content" for programmatic callers;
        # bool() keeps it a real boolean rather than the first truthy list.
        brief["has_value"] = bool(
            brief["tactics"] or brief["techniques"]
            or brief["kev"] or brief["cves"] or brief["weaknesses"]
            or brief["mitigations"] or brief["attack_mitigations"]
            or brief["shared_classes"]
        )
        return brief

    def _safe_profile_mitigations(self, key: str) -> list[dict]:
        """Never-raising wrapper around :meth:`_load_profile_mitigations`."""
        try:
            return self._load_profile_mitigations(key)
        except Exception:
            return []

    def _load_profile_mitigations(self, key: str) -> list[dict]:
        """Split the comma-separated mitigations on the AttackClass node into GUI-style dicts."""
        rows = self.engine.run(queries.CLASS_PROFILE_MITIGATIONS, {"cls": key})
        if not rows:
            return []
        row = rows[0]
        if row is None:
            return []
        raw = row.get("profile_mitigations") if isinstance(row, dict) else None
        if not raw:
            return []
        names = [m.strip() for m in raw.split(",") if m.strip()]
        return [{"mitigation": n, "collection": "aci-iot"} for n in names]

    def ingest_flows(self, flows: list[dict]) -> None:
        """Write flows, hosts and subnets into the flow graph; ``label`` resolves to a
        class node key so PREDICTED_IN lands correctly (no-op for unknown labels).
        """
        now = int(time.time())
        hosts, subnets, flows_out = {}, {}, []
        for f in flows:
            for ip_key in ("src_ip", "dst_ip"):
                ip = f.get(ip_key)
                if ip and ip not in hosts:
                    hosts[ip] = {"ip": ip}
            for ip in (f.get("src_ip"), f.get("dst_ip")):
                if ip and "/" not in ip:
                    sn = _subnet24(ip)
                    if sn and sn not in subnets:
                        subnets[sn] = {"name": sn}
            ts = int(f.get("ts", now) or now)
            # ts2: prefer the caller's monotonic sub-second value, else the local
            # counter, so same-second flows keep ingestion order while ts stays
            # whole-seconds for the window query.
            ts2 = self._ts2_of(f, ts)
            flows_out.append({
                "flow_id": f.get("flow_id") or f"{now}:{len(flows_out)}",
                "src_ip": f.get("src_ip", ""), "dst_ip": f.get("dst_ip", ""),
                "src_port": int(f.get("src_port") or 0) or 0,
                "dst_port": int(f.get("dst_port") or 0) or 0,
                "label": f.get("label", ""), "confidence": float(f.get("confidence", 0.0) or 0.0),
                "predicted": _norm_predicted(f.get("label", "")),
                # Resolved key for the relationship model's property join to the
                # AttackClass node that actually carries the ATT&CK content.
                "class": resolve_class_key(f.get("label", "")),
                "ts": ts,
                "ts2": ts2,
            })
        self._write_flow_graph(hosts, subnets, flows_out)

    def _write_flow_graph(self, hosts: dict, subnets: dict, flows: list[dict]) -> None:
        """Write flows in the selected model (and the legacy one during dual-write)."""
        eng = self.engine
        eng.upsert(FLOW_NODE_SPECS[0], list(hosts.values()))
        eng.upsert(FLOW_NODE_SPECS[1], list(subnets.values()))
        for model in self.write_models:
            if model == RELATIONSHIP:
                self._write_flows_as_relationships(flows)
            else:
                self._write_flows_as_nodes(flows)
        valid_hosts = [(ip, sn) for ip, info in hosts.items()
                       if (sn := _subnet24(ip)) is not None]
        if valid_hosts:
            belongs_to = next(r for r in FLOW_REL_SPECS if r.rel_type == "BELONGS_TO")
            eng.link(belongs_to,
                     [ip for ip, _ in valid_hosts],
                     [sn for _, sn in valid_hosts],
                     src_pk="ip", dst_pk="name")

    def _write_flows_as_nodes(self, flows: list[dict]) -> None:
        """Legacy (:Flow)-[:FROM]/[:TO]/[:PREDICTED_IN] representation."""
        eng = self.engine
        specs = {s.label: s for s in FLOW_NODE_SPECS}
        rels = {r.rel_type: r for r in FLOW_REL_SPECS}
        eng.upsert(specs["Flow"], flows)
        # Endpoint PKs differ (Flow.flow_id vs Host.ip / AttackClass.name), so name
        # them explicitly for the engine's MATCH.
        eng.link(rels["FROM"], [f["flow_id"] for f in flows], [f["src_ip"] for f in flows],
                 src_pk="flow_id", dst_pk="ip")
        eng.link(rels["TO"], [f["flow_id"] for f in flows], [f["dst_ip"] for f in flows],
                 src_pk="flow_id", dst_pk="ip")
        # Resolve aliases so aliased labels link to the node with ATT&CK content;
        # the Flow node keeps its raw label.
        eng.link(rels["PREDICTED_IN"], [f["flow_id"] for f in flows],
                 [resolve_class_key(f["label"]) for f in flows],
                 src_pk="flow_id", dst_pk="name")

    def _write_flows_as_relationships(self, flows: list[dict]) -> None:
        """New (:Host)-[:FLOWS_TO]->(:Host) representation with aggregate class edges."""
        eng = self.engine
        rels = {r.rel_type: r for r in FLOW_REL_SPECS_REL}
        flow_spec = rels["FLOWS_TO"]
        names = flow_spec.prop_names()
        eng.link(flow_spec,
                 [f["src_ip"] for f in flows], [f["dst_ip"] for f in flows],
                 rel_props=[{n: f.get(n) for n in names} for f in flows],
                 src_pk="ip", dst_pk="ip")
        # One edge per host/class, MERGEd so repeated ingests update counts rather
        # than adding parallel edges. AttackClass nodes that do not exist (benign,
        # unknown labels) make the MATCH a no-op, matching legacy PREDICTED_IN.
        for rel_type, ip_key in (("USED_CLASS", "src_ip"), ("TARGETED_BY", "dst_ip")):
            agg: dict[tuple[str, str], dict] = {}
            # Seed from existing edges so a later ingest increments the stored
            # count; MERGE + SET alone would overwrite it with this batch only.
            for row in eng.run(
                    f"MATCH (h:Host)-[r:{rel_type}]->(:AttackClass) "
                    f"RETURN h.ip AS host, r.class AS class, "
                    f"r.flows AS flows, r.last_ts AS last_ts"):
                host, cls = row.get("host"), row.get("class")
                if not host or not cls:
                    continue
                cur = agg.setdefault((host, cls), {"flows": 0, "last_ts": 0})
                cur["flows"] += int(row.get("flows") or 0)
                cur["last_ts"] = max(cur["last_ts"], int(row.get("last_ts") or 0))
            for f in flows:
                cls, ip = f.get("class") or "", f.get(ip_key) or ""
                if not cls or cls == "benign" or not ip:
                    continue
                ts = int(f.get("ts") or 0)
                cur = agg.setdefault((ip, cls), {"flows": 0, "last_ts": 0})
                cur["flows"] += 1
                cur["last_ts"] = max(cur["last_ts"], ts)
            if not agg:
                continue
            eng.link(rels[rel_type],
                     [ip for ip, _ in agg], [cls for _, cls in agg],
                     rel_props=[{"class": cls, "flows": v["flows"],
                                 "last_ts": v["last_ts"]}
                                for (_, cls), v in agg.items()],
                     src_pk="ip", dst_pk="name", merge_on=("class",))

    # Session grouping keys (--session-group): src_ip, src->dst, src->dst/24.
    # Free-form so new schemes need no schema change; _group_key wires these three.

    @staticmethod
    def _group_key(group_key: str, src: str, dst: str) -> str:
        """Compute the Feature-2 session key for one flow.
        ``src``/``dst`` are the flow's source/target IPs."""
        if group_key == "src->dst":
            return f"{src}->{dst}"
        if group_key == "src->dst/24":
            parts = (dst or "").split(".")
            subnet = ".".join(parts[:3]) + "/24" if len(parts) == 4 else (dst or "?")
            return f"{src}->{subnet}"
        return src  # 'src_ip' (default) and any unknown value fall back to source

    def ingest_sessions(self, flows: list[dict], confidence_floor: float = 0.5,
                        group_key: str = "src_ip", run_id: str | None = None) -> list[dict]:
        """Write :Session nodes and ordered :STEP edges for one run's attack flows.

        Flows are grouped/time-ordered; node counts retain the benign background,
        and ``run_id`` keeps a re-run from clobbering an earlier session.
        """
        run_id = run_id or str(int(time.time()))
        # Group flows by the chosen key (source IP by default).
        groups: dict[str, list[dict]] = {}
        for f in flows:
            src = str(f.get("src_ip") or "")
            dst = str(f.get("dst_ip") or "")
            if not src:
                continue
            key = self._group_key(group_key, src, dst)
            if not key:
                continue
            groups.setdefault(key, []).append(f)

        session_rows, step_src, step_dst, step_idx, step_ts = [], [], [], [], []
        for key, flows in groups.items():
            # Sort by ts2 so same-second flows keep deterministic ingestion order.
            for f in flows:
                f["_ts2"] = self._ts2_of(f, int(f.get("ts") or 0))
            flows.sort(key=lambda f: (f["_ts2"], int(f.get("ts") or 0)))
            n_flows = len(flows)
            # Derive attacks from the raw label (not a stored flag) so both record
            # shapes work; require a predictable attack class and enough confidence.
            attack = [f for f in flows
                      if _is_attack(f.get("label") or "")
                      and float(f.get("confidence") or 0.0) >= confidence_floor]
            if not attack:
                continue  # no attack steps -> no path to record
            src_ip = str(attack[0].get("src_ip") or "")
            session_id = f"sess:{run_id}:{key}"
            start = int(attack[0].get("ts") or 0)
            end = int(attack[-1].get("ts") or 0)
            # For src->dst/24 grouping, surface the target subnet on the node.
            dst_subnet = None
            if group_key == "src->dst/24":
                dst_subnet = key.split("->", 1)[1] if "->" in key else None
            session_rows.append({
                "id": session_id, "src_ip": src_ip, "dst_subnet": dst_subnet,
                "t_start": start, "t_end": end,
                "n_flows": n_flows, "n_attack": len(attack),
            })
            for idx, f in enumerate(attack):
                step_src.append(session_id)
                step_dst.append(resolve_class_key(f.get("label") or ""))
                step_idx.append(idx)
                step_ts.append(int(f.get("_ts2")))
        if not session_rows:
            return []
        specs = {s.label: s for s in SESSION_NODE_SPECS}
        # Neo4j cannot MERGE null properties (unlike Kuzu), so drop them.
        self.engine.upsert(specs["Session"],
                           [{k: v for k, v in row.items() if v is not None}
                            for row in session_rows])
        self.engine.link(STEP_REL_SPEC, step_src, step_dst,
                         rel_props=[{"step_idx": i, "step_ts": t}
                                    for i, t in zip(step_idx, step_ts)],
                         src_pk="id", dst_pk="name")
        return session_rows

    def _session_paths(self) -> list[dict]:
        """Return ``[{id, path:[class,...]}]`` using single-hop steps, which work on
        both backends (unlike variable-length paths)."""
        from collections import OrderedDict
        rows = self.engine.run(queries.SESSION_STEPS, {})
        paths: "OrderedDict[str, list]" = OrderedDict()
        for r in rows:
            paths.setdefault(str(r["sid"]), []).append(r["attack"])
        return [{"id": sid, "path": p} for sid, p in paths.items()]

    def clear_flow_artifacts(self) -> dict:
        """Delete per-run flow-graph nodes so stale flows don't render as active tactics.

        The static KG is untouched.
        """
        counts = {}
        # Remove both storage models' edges explicitly; the node DETACH DELETE
        # below would also catch them, but this keeps the two representations
        # symmetric and tolerates a partially written transition DB.
        for rel_type in ("FLOWS_TO", "USED_CLASS", "TARGETED_BY"):
            rows = self.engine.run(f"MATCH ()-[r:{rel_type}]->() RETURN count(r) AS n")
            n = rows[0]["n"] if rows else 0
            if n:
                self.engine.run(f"MATCH ()-[r:{rel_type}]->() DELETE r")
            counts[rel_type] = n
        for label in ("Flow", "Host", "Subnet", "Session"):
            rows = self.engine.run(f"MATCH (n:{label}) RETURN count(n) AS n")
            n = rows[0]["n"] if rows else 0
            if n:
                self.engine.run(f"MATCH (n:{label}) DETACH DELETE n")
            counts[label] = n
        return counts

    def recurring_playbooks(self, min_len: int = 3, max_len: int = 10,
                            limit: int = 10) -> list[dict]:
        """Return the most frequent ordered class sequences of length ``min_len..max_len``.

        Overlong paths are truncated to their last ``max_len`` steps so long sessions
        still contribute; counting happens in Python to stay backend-portable.
        """
        from collections import Counter
        # Path shapes must be hashable tuples (Kuzu returns lists, which break Counter).
        shapes: Counter = Counter()
        for sp in self._session_paths():
            path = tuple(sp["path"])
            if len(path) < min_len:
                continue
            # Truncate overlong paths to their most recent max_len steps.
            if len(path) > max_len:
                path = path[-max_len:]
            shapes[path] += 1
        out = [{"path": list(shape), "sessions": n}
               for shape, n in shapes.most_common(limit)]
        return out

    def novel_ttp(self, session_id: str) -> dict:
        """Return ``{found, novel, occurrences, path}``; novel means no other session
        shares this exact ordered class sequence."""
        from collections import Counter
        paths = {sp["id"]: tuple(sp["path"]) for sp in self._session_paths()}
        path = paths.get(session_id)
        if not path:
            return {"found": False, "novel": False, "occurrences": 0, "path": []}
        shapes: Counter = Counter(p for p in paths.values())
        occ = int(shapes.get(path, 0))
        return {"found": True, "novel": occ <= 1, "occurrences": occ, "path": list(path)}

    def tactic_report(self, since_ts: int, attack_only: bool = True,
                      min_conf: float = 0.0) -> list[dict]:
        """Return tactics active since ``since_ts``; ``min_conf`` filters by confidence."""
        qs = queries.flow_queries(self.flow_model)
        if attack_only:
            q = qs.ATTACK_TACTICS_IN_WINDOW
        else:
            q = qs.ACTIVE_TACTICS_IN_WINDOW
        rows = self.engine.run(q, {"since": since_ts, "min_conf": min_conf})
        for r in rows:  # Kuzu can't slice in-Cypher; trim sample lists in Python
            if isinstance(r.get("sample_hosts"), list):
                r["sample_hosts"] = r["sample_hosts"][:5]
        return rows

    def targeted_report(self, since_ts: int, limit: int = 10,
                        min_conf: float = 0.0) -> list[dict]:
        qs = queries.flow_queries(self.flow_model)
        return self.engine.run(
            qs.TOP_TARGETED_IN_WINDOW + " LIMIT " + str(int(limit)),
            {"since": since_ts, "min_conf": min_conf})

    def subnet_report(self, since_ts: int, limit: int = 10,
                      min_conf: float = 0.0) -> list[dict]:
        """Roll attacks up to the Subnet nodes, with victim and class counts."""
        qs = queries.flow_queries(self.flow_model)
        return self.engine.run(
            qs.TOP_SUBNETS_IN_WINDOW + " LIMIT " + str(int(limit)),
            {"since": since_ts, "min_conf": min_conf})

    def close(self) -> None:
        self.engine.close()


def _norm_predicted(label: str) -> str:
    """Return the norm_key so the query-side ``f.predicted <> 'benign'`` filter works."""
    return norm_key(label)


def _subnet24(ip: str) -> str | None:
    """Return the /24 subnet name for a valid IPv4 address, or None."""
    parts = ip.split(".")
    if len(parts) == 4 and all(p.isdigit() for p in parts):
        return f"{parts[0]}.{parts[1]}.{parts[2]}.0/24"
    return None



