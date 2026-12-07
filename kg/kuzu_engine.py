"""Kuzu embedded-graph backend: serverless DB for running the same Cypher in the container.

Kuzu 0.11 needs explicit typed DDL, a positional named-parameter dict, and a lowercase
relationship variable; ``declare``/``upsert``/``link`` follow those constraints.
"""

from __future__ import annotations

import threading
from typing import Any, Iterable, Mapping

from .engine import KGEngine, NodeSpec, RelSpec, to_json_value


class KuzuEngine(KGEngine):
    def __init__(self, db_path: str, batch: int = 2000):
        import kuzu  # imported lazily so the module imports without it installed

        self._batch = batch
        self._db = kuzu.Database(db_path)
        self._con = kuzu.Connection(self._db)
        # A single kuzu.Connection is NOT thread-safe: concurrent execute() calls
        # corrupt Kuzu's internal state and segfault in its C++ layer (observed as
        # SIGSEGV in NodeTable::insert -> validatePkNotExists under the GUI's threaded
        # enrichment). Serialize every connection-touching call so upsert/link/run can
        # never overlap regardless of caller threads. RLock (not Lock) so a locked
        # method may safely call another locked one (declare -> _create_if_absent,
        # count -> run).
        self._lock = threading.RLock()

    def reset(self) -> None:
        """No-op: the builder removes the DB directory before opening; kept for interface uniformity."""
        return None

    def declare(self, nodes: Iterable[NodeSpec], rels: Iterable[RelSpec]) -> None:
        """Idempotently declare tables: Kuzu 0.11 has no IF NOT EXISTS, so 'already exists'
        is ignored. Multiple call sites (get_engine, build_into) can declare safely.
        """
        for spec in nodes:
            cols = ", ".join(f"{n} {t}" for n, t in spec.props)
            pk = spec.props[0][0]  # first column is always the primary key
            self._create_if_absent(
                f"CREATE NODE TABLE {spec.label}({cols}, PRIMARY KEY ({pk}))")
        for spec in rels:
            # Kuzu requires FROM/TO before property columns in a REL table
            # (the reverse is a parser error).
            cols = ", ".join(f"{n} {t}" for n, t in spec.props)
            tail = f", {cols}" if cols else ""
            self._create_if_absent(
                f"CREATE REL TABLE {spec.rel_type}(FROM {spec.src_label} TO {spec.dst_label}{tail})")

    def _create_if_absent(self, stmt: str) -> None:
        """Run a CREATE TABLE; ignore Kuzu's 'already exists' (no IF NOT EXISTS)."""
        with self._lock:
            try:
                self._con.execute(stmt)
            except Exception as e:  # noqa: BLE001 - 'already exists' is expected
                if "already exists" not in str(e):
                    raise

    def upsert(self, spec: NodeSpec, rows: list[dict], batch: int | None = None) -> int:
        batch = batch or self._batch
        names = spec.prop_names()
        with self._lock:
            for i in range(0, len(rows), batch):
                chunk = rows[i : i + batch]
                payload = [{n: to_json_value(r.get(n)) for n in names} for r in chunk]
                self._con.execute(
                    f"UNWIND $rows AS r "
                    f"MERGE (n:{spec.label} {{ {', '.join(f'{n}: r.{n}' for n in names)} }})",
                    {"rows": payload},
                )
        return len(rows)

    def link(self, spec: RelSpec, src_keys: list, dst_keys: list,
             rel_props: list[dict] | None = None,
             src_pk: str | None = None, dst_pk: str | None = None,
             batch: int | None = None,
             merge_on: tuple[str, ...] | None = None) -> int:
        """Match endpoints on ``src_pk``/``dst_pk`` (default: rel PK or ``name``) and create
        the edge. Pass both when endpoint PKs differ, e.g. Flow.flow_id -> Host.ip.
        ``merge_on`` switches CREATE to MERGE + SET for idempotent aggregate edges;
        property-less types MERGE on endpoints so rebuilds stay idempotent, while
        property-bearing types (e.g. FLOWS_TO, STEP) still CREATE one edge per row.
        """
        if len(src_keys) != len(dst_keys):
            raise ValueError("src_keys and dst_keys must be the same length")
        default_pk = spec.props[0][0] if spec.props else "name"
        src_pk = src_pk or default_pk
        dst_pk = dst_pk or default_pk
        rel_names = spec.prop_names()
        props_expr = (
            " { " + ", ".join(f"{nm}: r.{nm}" for nm in rel_names) + " }"
            if rel_names else ""
        )
        if merge_on:
            unknown = [nm for nm in merge_on if nm not in rel_names]
            if unknown or not rel_names:
                raise ValueError(f"merge_on {merge_on!r} must name declared rel properties")
            key_props = ", ".join(f"{nm}: r.{nm}" for nm in merge_on)
            sets = ", ".join(f"rel.{nm} = r.{nm}" for nm in rel_names)
            write_expr = f"MERGE (a)-[rel:{spec.rel_type} {{{key_props}}}]->(b) SET {sets}"
        elif not rel_names:
            # No per-edge data: MERGE on endpoints so rebuilds cannot pile up
            # indistinguishable parallel edges (USES, INSTANCE_OF, MITIGATES, ...).
            write_expr = f"MERGE (a)-[{spec.rel_type.lower()}: {spec.rel_type}]->(b)"
        else:
            write_expr = (f"CREATE (a)-[{spec.rel_type.lower()}: {spec.rel_type}"
                          f"{props_expr}]->(b)")
        batch = batch or self._batch
        n = len(src_keys)
        with self._lock:
            for i in range(0, n, batch):
                rp = (rel_props or [{}] * n)[i : i + batch]
                # Kuzu has no dynamic properties: fill every declared rel column, defaulting to None.
                payload = [
                    {"sk": to_json_value(src_keys[i + k]), "dk": to_json_value(dst_keys[i + k]),
                     **{nm: to_json_value(r.get(nm, None)) for nm in rel_names}}
                    for k, r in enumerate(rp)
                ]
                self._con.execute(
                    f"UNWIND $rows AS r "
                    f"MATCH (a:{spec.src_label} {{{src_pk}: r.sk}}), "
                    f"(b:{spec.dst_label} {{{dst_pk}: r.dk}}) "
                    f"{write_expr}",
                    {"rows": payload},
                )
        return n

    def run(self, query: str, params: Mapping[str, Any] | None = None) -> list[dict]:
        """Return rows keyed by aliased RETURN names; rebuild dicts from get_column_names()
        because Kuzu's rows_as_dict() can carry engine-qualified keys.
        """
        with self._lock:
            result = self._con.execute(query, dict(params or {}))
            cols = result.get_column_names()
            seen, out = set(), []
            for row in result.get_all():
                d = {c: self.to_py(v) for c, v in zip(cols, row)}
                key = repr(sorted((k, repr(v)) for k, v in d.items()))
                if key in seen:
                    continue  # Kuzu can return a duplicate row per matched path
                seen.add(key)
                out.append(d)
            return out

    def close(self) -> None:
        with self._lock:
            try:
                self._con.close()
            except Exception:
                pass
