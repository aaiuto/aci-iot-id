"""Reversible flow-storage model switch.

During validation the relationship model (:Host)-[:FLOWS_TO]->(:Host) is written
alongside the legacy (:Flow)-[:FROM]/[:TO]/[:PREDICTED_IN] model. ``KG_FLOW_MODEL``
selects which representation queries and generated browser Cypher use;
``KG_FLOW_DUAL_WRITE=0`` eventually stops writing the legacy one.
"""

from __future__ import annotations

import os

NODE = "node"
RELATIONSHIP = "relationship"
MODELS = (NODE, RELATIONSHIP)


def get_flow_model(value: str | None = None) -> str:
    """Return the selected query model, accepting a few obvious aliases."""
    raw = str(value if value is not None
              else os.environ.get("KG_FLOW_MODEL", RELATIONSHIP)).strip().lower()
    if raw in ("node", "nodes", "legacy", "old"):
        return NODE
    if raw in ("relationship", "rel", "edge", "relationship-property"):
        return RELATIONSHIP
    raise ValueError(f"unknown KG_FLOW_MODEL {raw!r} (expected 'node' or 'relationship')")


def get_write_models(selected: str | None = None,
                     dual_write: bool | None = None) -> tuple[str, ...]:
    """Models to write. Dual-write is the reversible default during validation."""
    model = get_flow_model(selected)
    if dual_write is None:
        dual_write = os.environ.get("KG_FLOW_DUAL_WRITE", "1").strip().lower() \
            not in ("0", "false", "no", "off")
    return MODELS if dual_write else (model,)
