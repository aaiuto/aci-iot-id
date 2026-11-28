"""Derived knowledge-graph layer built from RAG artifacts without modifying them.

Two interchangeable engines (Neo4j, embedded Kuzu) sit behind ``KGEngine``;
``GraphIntegrator`` is the query API and ``queries`` holds engine-agnostic Cypher.
"""

from .engine import KGEngine, NodeSpec, RelSpec
from .store import GraphIntegrator, get_engine

__all__ = ["KGEngine", "NodeSpec", "RelSpec", "GraphIntegrator", "get_engine"]
