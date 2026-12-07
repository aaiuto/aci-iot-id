"""Build the knowledge graph from RAG artifacts into the selected engine.

The build is idempotent by default: nodes and property-less edges are MERGEd
onto existing data; ``--reset`` drops and recreates the target so the graph
exactly reflects the current RAG artifacts.
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

from .builder import Build, build_into
from .store import get_engine


def _kuzu_path() -> str:
    import os
    p = os.environ.get("KG_PATH") or str(
        Path(__file__).resolve().parent.parent / "artifacts" / "knowledge" / "kg.kuzu")
    return p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", default=None, choices=["auto", "kuzu", "neo4j"],
                    help="Backend: auto (default) tries Neo4j then falls back to "
                         "Kuzu; or force one of kuzu / neo4j (else $KG_ENGINE).")
    ap.add_argument("--database", default="aci-iot-kg",
                    help="Neo4j database name (--engine neo4j / auto).")
    ap.add_argument("--path", default=None, help="Kuzu DB path (--engine kuzu / auto).")
    ap.add_argument("--reset", action="store_true",
                    help="Drop + recreate the target database before building, so the "
                         "result contains exactly the current RAG artifacts (no stale rows "
                         "from an earlier run). No-op for the Kuzu fallback, which is "
                         "already rebuilt from scratch each run.")
    ap.add_argument("--batch", type=int,
                    default=(int(os.environ["KG_BATCH"]) if os.environ.get("KG_BATCH") else None),
                    help="UNWIND chunk size for the bulk writes (default: engine default — "
                         "500 Neo4j / 2000 Kuzu). Larger = fewer round-trips = faster; "
                         "keep it well under ~100k to stay within the Neo4j driver's "
                         "packet limit.")
    ap.add_argument("--workers", type=int,
                    default=(int(os.environ["KG_WORKERS"]) if os.environ.get("KG_WORKERS") else 1),
                    help="Concurrent sessions/threads for the independent heavy "
                         "write sections (the generic work-queue writer). "
                         "Default 1 (sequential). 2-4 is a good start on Neo4j; "
                         "beyond that the server-side commit is the bottleneck.")
    ap.add_argument("--construct-workers", type=int,
                    default=(int(os.environ["KG_CONSTRUCT_WORKERS"])
                             if os.environ.get("KG_CONSTRUCT_WORKERS") else 1),
                    help="Process pool for the CPU-bound *construction* of sections "
                         "(currently the CVE x technique matching). Default 1 (sequential): "
                         "the pool is opt-in because spawned workers hang on this setup "
                         "(the pool is bounded and degrades to sequential anyway). "
                         "Sequential construction is only ~15s for the current artifacts. "
                         "This is separate from --workers (which scales the DB writes).")
    args = ap.parse_args()

    engine = get_engine(args.engine, args.path, database=args.database)
    if engine is None:
        print("  [kg] no backend available — nothing to build (see messages above).")
        print("  Hint: start Neo4j Desktop, or run 'pip install kuzu', then re-run.")
        return 1
    backend = type(engine).__name__

    if args.reset:
        # Reset gives a clean snapshot of the RAG; it is a no-op for Kuzu, whose
        # DB file is already removed in get_engine.
        print(f"Resetting {backend} target database ({getattr(engine, 'database', _kuzu_path())}) ...")
        engine.reset()

    print(f"Building knowledge graph from RAG artifacts "
          f"(batch={args.batch or 'default'}, write-workers={args.workers}, "
          f"construct-workers={args.construct_workers}) ...", flush=True)
    t0 = time.time()
    print("  [kg] constructing sections (sequential) ...", flush=True)
    build = Build(construct_workers=args.construct_workers)
    print(f"  [kg] construction done in {time.time() - t0:.1f}s "
          f"({build.counts['cve']} CVEs, {build.counts['technique']} techniques)", flush=True)
    # A fresh Kuzu DB already has its schema from get_engine; here we only populate
    # (Neo4j creates its tables on first write).
    from .builder import populate
    written = populate(engine, build, batch=args.batch, workers=args.workers)
    # Verify node and edge counts before closing; node counts alone can miss
    # edges lost to a write race. Neo4j counts need a live server, so failures
    # are noted rather than fatal.
    try:
        counts = {label: engine.count(label) for label in
                  ("Tactic", "Technique", "Mitigation", "CWE", "CVE", "AttackClass")}
        from .builder import SCHEMA
        rel_counts = {r.rel_type: engine.count_rel(r.rel_type, r.src_label, r.dst_label)
                      for r in SCHEMA["rels"]}
    except Exception as e:
        counts = {"note": f"could not verify counts ({e})"}
        rel_counts = {}
    engine.close()

    print(f"Done in {time.time() - t0:.1f}s  [backend: {backend}]")
    print("  extracted:", build.counts)
    print("  in_graph: ", counts)
    if rel_counts:
        print("  edges:    ", rel_counts)
        # A far-below-expected edge count signals missing endpoints or a write
        # race. Compare against the deduped write count, not the pre-dedup
        # extracted count: several records resolve to the same (src, dst) pair.
        for rel_name, n in rel_counts.items():
            expected = written.get(rel_name, 0)
            if expected and n < expected * 0.9:
                print(f"  WARNING: only {n}/{expected} {rel_name} edges in graph — "
                      f"build may be incomplete (check endpoint nodes / write race).")
    if "Kuzu" in backend:
        print(f"  KG stored at: {_kuzu_path()}")
    else:
        uri = getattr(engine, "uri", None)
        print(f"  KG stored in Neo4j: {uri} (database '{engine.database}')")
    print("\nNow run with --kg, e.g.:  python rag_system/run_inference_with_rag.py --kg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
