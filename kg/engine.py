"""Engine-agnostic graph abstractions behind :class:`KGEngine`.

The schema is declarative (``NodeSpec``/``RelSpec``) because Kuzu needs explicit
typed DDL while Neo4j is schemaless; both backends normalize ``run`` rows to dicts.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping


#: Model-predictable class norm-keys (lowercased, spaces removed) — the only labels
#: on a flow's PREDICTED_IN edge. Shared here so builder.py and store.py use one source.
ACI_IOT_CLASSES = {
    "benign", "synflood", "dnsflood", "icmpflood", "osscan",
    "pingsweep", "portscan", "dictionaryattack",
    "slowloris", "vulnerabilityscan",
    # Scapy-only attack classes (the 13-class taxonomy's additions; the tshark
    # model never emits them, but they must count as attacks during flow ingest).
    "hostdiscovery", "arpspoofing", "udpflood",
}


@dataclass(frozen=True)
class NodeSpec:
    """A node label and its ordered ``(name, kuzu_type)`` properties.

    Ordering keeps both backends' column layouts in sync; ``kuzu_type`` is ignored by Neo4j.
    """

    label: str
    props: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    def prop_names(self) -> list[str]:
        return [n for n, _ in self.props]


@dataclass(frozen=True)
class RelSpec:
    """A relationship type and its endpoint labels + property schema."""

    rel_type: str
    src_label: str
    dst_label: str
    props: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    def prop_names(self) -> list[str]:
        return [n for n, _ in self.props]


def to_json_value(value: Any) -> Any:
    """Coerce to a backend-safe property: scalars pass through, sequences become lists, else str."""
    if value is None or isinstance(value, (str, int, bool, float)):
        return value
    if isinstance(value, (list, tuple, set)):
        return [to_json_value(v) for v in value]
    return str(value)


class KGEngine(abc.ABC):
    """Minimal graph engine the rest of the package programs against.

    ``run`` returns one dict per row keyed by aliased RETURN names, which is what
    makes the shared queries portable across backends.
    """

    @abc.abstractmethod
    def reset(self) -> None:
        """Drop and recreate the target database so a build starts clean."""

    @abc.abstractmethod
    def declare(self, nodes: Iterable[NodeSpec], rels: Iterable[RelSpec]) -> None:
        """Create the schema (Kuzu DDL / Neo4j constraints as needed)."""

    @abc.abstractmethod
    def upsert(self, spec: NodeSpec, rows: list[dict], batch: int | None = None) -> int:
        """Insert node rows; return the count written (``batch`` overrides the UNWIND chunk size)."""

    @abc.abstractmethod
    def link(self, spec: RelSpec, src_keys: list, dst_keys: list,
             rel_props: list[dict] | None = None,
             batch: int | None = None,
             merge_on: tuple[str, ...] | None = None) -> int:
        """Create (or, with ``merge_on``, upsert) edges between existing nodes.

        ``src_keys[i]``/``dst_keys[i]`` identify endpoints by primary key and
        ``rel_props[i]`` adds per-edge properties. ``merge_on`` names the property
        keys that identify an existing edge (used by the per-host/class aggregate
        edges so repeated ingests update counts instead of piling up duplicates).
        Returns the number of rows submitted.
        """

    @abc.abstractmethod
    def run(self, query: str, params: Mapping[str, Any] | None = None) -> list[dict]:
        """Return query rows as a list of dicts."""

    @abc.abstractmethod
    def close(self) -> None:
        """Release the connection / driver."""

    @property
    def thread_safe(self) -> bool:
        """Whether upsert/link may run concurrently (Neo4j: yes; Kuzu: no — its shared
        connection is not thread-safe). The builder checks this before fanning out writes.
        """
        return False

    def count(self, label: str) -> int:
        rows = self.run(f"MATCH (n:{label}) RETURN count(n) AS n")
        return int(rows[0]["n"]) if rows else 0

    def count_rel(self, rel_type: str, src_label: str, dst_label: str) -> int:
        """Count a relationship type (used for build verification)."""
        rows = self.run(
            f"MATCH (a:{src_label})-[:{rel_type}]->(b:{dst_label}) "
            f"RETURN count(*) AS n")
        return int(rows[0]["n"]) if rows else 0

    @staticmethod
    def to_py(value: Any) -> Any:
        """Convert a backend value to a plain Python scalar so ``run`` output is JSON-serializable."""
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, (list, tuple)):
            return [KGEngine.to_py(v) for v in value]
        if isinstance(value, dict):
            return {k: KGEngine.to_py(v) for k, v in value.items()}
        return str(value)
