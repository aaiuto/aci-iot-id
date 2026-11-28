"""Neo4j server backend implementing :class:`kg.engine.KGEngine` (not reachable from the container).

Unlike Kuzu it is schemaless (``declare`` adds only uniqueness constraints) and supports
multiple databases, so ``reset`` drops/recreates the target via the ``system`` DB.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Iterable, Mapping

from .engine import KGEngine, NodeSpec, RelSpec, to_json_value

try:  # the driver is optional: importing kg should not fail without it
    from neo4j import GraphDatabase
except Exception:  # pragma: no cover
    GraphDatabase = None

# Neo4j warns for property keys missing on any result node, spamming the GUI on
# every query; raise the logger level to ERROR. Avoid version-fragile neo4j._log imports.
_neo4j_log = logging.getLogger("neo4j")
_neo4j_log.setLevel(logging.ERROR)

class Neo4jEngine(KGEngine):
    def __init__(
        self,
        uri: str = None,
        user: str = None,
        password: str = None,
        database: str = "aci-iot-kg",
        batch: int = 500,
        query_timeout: int = 120,
    ):
        # Per-query transaction timeout in seconds. Bounded writes keep a wedged
        # server from hanging the build forever; the retry loop below still
        # recovers transient deadlocks/timeouts.
        self.query_timeout = query_timeout
        if GraphDatabase is None:
            raise ImportError("the `neo4j` python driver is not installed")
        # Load project .env for credentials (as run_model.py does); override=False
        # keeps real environment variables and explicit ctor args ahead of file values.
        try:
            from dotenv import load_dotenv
            _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            load_dotenv(os.path.join(_root, ".env"), override=False)
        except Exception:
            pass  # dotenv not installed / no .env — fall back to os.environ below
        self.uri = uri or os.environ.get("NEO4J_URI", "neo4j://127.0.0.1:7687")
        self.user = user or os.environ.get("NEO4J_USER", "neo4j")
        self.password = password or os.environ.get("NEO4J_PASSWORD", "")
        if not self.password:
            print("  [kg] note: NEO4J_PASSWORD is empty — set it in <project>/.env "
                  "(or the environment) before using Neo4j.")
        self.database = database
        self._batch = batch
        self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
        self._driver.verify_connectivity()

    @property
    def thread_safe(self) -> bool:
        # Each session() is fresh on its own pooled connection, so concurrent
        # upsert/link calls share no mutable state.
        return True

    def reset(self) -> None:
        """Drop + recreate the target database (Enterprise `system` db)."""
        with self._driver.session(database="system") as s:
            s.run(f"DROP DATABASE `{self.database}` IF EXISTS", timeout=self.query_timeout)
            s.run(f"CREATE DATABASE `{self.database}`", timeout=self.query_timeout)
            self._wait_online()

    def ensure_database(self) -> None:
        """Create the named database if absent, so the first session does not fail.

        Neo4j reports a missing database with the same generic error as an authorization
        denial. Multi-DB works in both editions since 4.3; the admin command runs on ``system``.
        """
        with self._driver.session(database="system") as s:
            s.run(f"CREATE DATABASE `{self.database}` IF NOT EXISTS", timeout=self.query_timeout)
        self._wait_online()

    def _wait_online(self, timeout: int = 30) -> None:
        start = time.time()
        with self._driver.session(database="system") as s:
            while time.time() - start < timeout:
                rec = s.run(f"SHOW DATABASE `{self.database}`", timeout=self.query_timeout).single()
                if rec and rec["currentStatus"] == "online":
                    return
                time.sleep(2)
        raise TimeoutError(f"database `{self.database}` did not come online")

    def declare(self, nodes: Iterable[NodeSpec], rels: Iterable[RelSpec]) -> None:
        # Schemaless: only a uniqueness constraint per primary key so MERGE upserts idempotently.
        with self._driver.session(database=self.database) as s:
            for spec in nodes:
                pk = spec.props[0][0]
                cname = f"uq_{spec.label}_{pk}"
                s.run(
                    f"CREATE CONSTRAINT {cname} IF NOT EXISTS "
                    f"FOR (n:{spec.label}) REQUIRE n.{pk} IS UNIQUE",
                    timeout=self.query_timeout,
                )

    def _run_batched(self, query: str, payload: list, _retry: int = 3) -> None:
        """Run a batched query, retrying transient deadlock/timeout errors with backoff
        so parallel writes are robust.
        """
        import time as _time
        last = None
        for attempt in range(_retry + 1):
            try:
                with self._driver.session(database=self.database) as s:
                    s.run(query, rows=payload, timeout=self.query_timeout)
                return
            except Exception as e:  # noqa: BLE001
                msg = str(e).lower()
                if ("deadlock" in msg or "timeout" in msg
                        or "transient" in msg or "service" in msg) and attempt < _retry:
                    _time.sleep(0.2 * (attempt + 1))
                    last = e
                    continue
                raise
        raise last  # unreachable; mypy appeasement

    def upsert(self, spec: NodeSpec, rows, batch: int | None = None) -> int:
        rows = list(rows)
        batch = batch or self._batch
        names = spec.prop_names()
        for i in range(0, len(rows), batch):
            payload = []
            for r in rows[i : i + batch]:
                vals = {n: to_json_value(r.get(n)) for n in names}
                # Neo4j cannot MERGE a null property (Kuzu can); drop nulls so
                # SET still applies the rest.
                payload.append({k: v for k, v in vals.items() if v is not None})
                if not payload[-1]:
                    raise ValueError(f"upsert({spec.label}): row has no non-null properties")
            # MERGE on the first row's identifiers, which are always present and stable.
            props = ", ".join(f"{n}: r.{n}" for n in payload[0])
            query = f"UNWIND $rows AS r MERGE (n:{spec.label} {{ {props} }})"
            self._run_batched(query, payload)
        return len(rows)

    def link(self, spec: RelSpec, src_keys: list, dst_keys: list,
             rel_props: list[dict] | None = None,
             src_pk: str | None = None, dst_pk: str | None = None,
             batch: int | None = None,
             merge_on: tuple[str, ...] | None = None) -> int:
        """Match endpoints on ``src_pk``/``dst_pk`` (default: rel PK) and create the
        relationship. Different endpoint PKs need them explicit, e.g. Flow.flow_id -> Host.ip;
        ``batch`` overrides the UNWIND chunk size. ``merge_on`` upserts aggregate edges;
        property-less types MERGE on endpoints so rebuilds stay idempotent, while
        property-bearing types (e.g. FLOWS_TO, STEP) still CREATE one edge per row.
        """
        if len(src_keys) != len(dst_keys):
            raise ValueError("src_keys and dst_keys must be the same length")
        batch = batch or self._batch
        default_pk = spec.props[0][0] if spec.props else "name"
        src_pk = src_pk or default_pk
        dst_pk = dst_pk or default_pk
        rel_names = spec.prop_names()
        props = (" { " + ", ".join(f"{nm}: r.{nm}" for nm in rel_names) + " }") if rel_names else ""
        if merge_on:
            unknown = [nm for nm in merge_on if nm not in rel_names]
            if unknown or not rel_names:
                raise ValueError(f"merge_on {merge_on!r} must name declared rel properties")
            key_props = ", ".join(f"{nm}: r.{nm}" for nm in merge_on)
            sets = ", ".join(f"rel.{nm} = r.{nm}" for nm in rel_names)
            write_expr = f"MERGE (a)-[rel:{spec.rel_type} {{{key_props}}}]->(b) SET {sets}"
        elif not rel_names:
            # No per-edge data: a second edge between the same endpoints carries
            # no information, so MERGE instead of accumulating parallel edges.
            write_expr = f"MERGE (a)-[:{spec.rel_type}]->(b)"
        else:
            write_expr = f"CREATE (a)-[:{spec.rel_type}{props}]->(b)"
        query = (
            f"UNWIND $rows AS r "
            f"MATCH (a:{spec.src_label} {{{src_pk}: r.sk}}), (b:{spec.dst_label} {{{dst_pk}: r.dk}}) "
            f"{write_expr}"
        )
        n = len(src_keys)
        for i in range(0, n, batch):
            rp = (rel_props or [{}] * n)[i : i + batch]
            payload = [
                {"sk": to_json_value(src_keys[i + k]), "dk": to_json_value(dst_keys[i + k]),
                 **{nm: to_json_value(r.get(nm, None)) for nm in rel_names}}
                for k, r in enumerate(rp)
            ]
            self._run_batched(query, payload)
        return n

    def run(self, query: str, params: Mapping[str, Any] | None = None) -> list[dict]:
        out = []
        params = dict(params or {})
        params.pop("timeout", None)  # reserved: sets the per-query transaction timeout
        with self._driver.session(database=self.database) as s:
            for rec in s.run(query, timeout=self.query_timeout, **params):
                out.append(dict(rec))
        return out

    def close(self) -> None:
        self._driver.close()
