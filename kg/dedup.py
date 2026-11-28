"""One-time cleanup of property-less parallel edges accumulated by old builds.

Historical builders used ``CREATE`` for every relationship, so repeated builds
(and several STIX ids that collapse to one technique *name*) left multiple
indistinguishable edges between the same two nodes. The write path now MERGEs
property-less types; this script removes the duplicates already in a database.

Only types whose ``RelSpec`` declares no properties are touched. Edges that
carry data (FLOWS_TO, STEP, USED_CLASS, TARGETED_BY, ...) are never removed:
their rows represent distinct events or aggregates even when endpoints match.

Usage::

    python -m kg.dedup                 # dry run: report what would be deleted
    python -m kg.dedup --apply         # delete the redundant edges
    python -m kg.dedup --database aci-iot-kg --apply
"""

from __future__ import annotations

import argparse

from .builder import SCHEMA
from .neo4j_engine import Neo4jEngine
from .store import FLOW_REL_SPECS, FLOW_REL_SPECS_REL


def property_less_types() -> list[str]:
    """Relationship types where a second edge adds no information."""
    specs = list(SCHEMA["rels"]) + list(FLOW_REL_SPECS) + list(FLOW_REL_SPECS_REL)
    return sorted({s.rel_type for s in specs if not s.props})


def _count_query(rel_type: str) -> str:
    return (
        f"MATCH (a)-[r:`{rel_type}`]->(b) "
        "WITH a, b, count(r) AS n WHERE n > 1 "
        "RETURN count(*) AS pairs, sum(n - 1) AS redundant, max(n) AS maxn"
    )


def _delete_query(rel_type: str) -> str:
    return (
        f"MATCH (a)-[r:`{rel_type}`]->(b) "
        "WITH a, b, collect(r) AS rs WHERE size(rs) > 1 "
        "FOREACH (x IN tail(rs) | DELETE x)"
    )


def inspect(engine: Neo4jEngine, types: list[str] | None = None) -> dict[str, dict]:
    """Return ``{type: {pairs, redundant, maxn}}`` for types with duplicates."""
    found: dict[str, dict] = {}
    for rel_type in types or property_less_types():
        row = engine.run(_count_query(rel_type))
        if row and row[0]["pairs"]:
            found[rel_type] = dict(row[0])
    return found


def dedupe(engine: Neo4jEngine, types: list[str] | None = None) -> dict[str, dict]:
    """Delete all but one parallel edge per endpoint pair; return what was removed."""
    removed: dict[str, dict] = {}
    for rel_type in types or property_less_types():
        before = engine.run(_count_query(rel_type))
        if not before or not before[0]["pairs"]:
            continue
        engine.run(_delete_query(rel_type))
        after = engine.run(_count_query(rel_type))
        if after and after[0]["pairs"]:
            raise RuntimeError(f"duplicate {rel_type} edges remain after cleanup")
        removed[rel_type] = dict(before[0])
    return removed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--database", default="aci-iot-kg", help="Neo4j database name")
    ap.add_argument("--apply", action="store_true",
                    help="actually delete duplicates (default is a dry run)")
    args = ap.parse_args()

    engine = Neo4jEngine(database=args.database)
    try:
        types = property_less_types()
        print(f"checking {len(types)} property-less relationship types in "
              f"'{engine.database}' (engine {engine.uri})")
        if not args.apply:
            found = inspect(engine, types)
            for rel_type, info in found.items():
                print(f"  {rel_type:<16} {info['pairs']:>5} pairs, "
                      f"{info['redundant']:>5} redundant (max {info['maxn']} per pair)")
            total = sum(v["redundant"] for v in found.values())
            print(f"dry run: {total} redundant edges would be deleted; "
                  f"re-run with --apply")
            return 0
        removed = dedupe(engine, types)
        for rel_type, info in removed.items():
            print(f"  {rel_type:<16} deleted {info['redundant']:>5} redundant edges")
        total = sum(v["redundant"] for v in removed.values())
        print(f"done: removed {total} redundant edges")
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
