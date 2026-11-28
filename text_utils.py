"""Shared text helpers for the KG, RAG and routing layers.

Dependency-free so every importer (kg, rag_system, data_prep, scripts) can use
it without pulling in heavy dependencies.
"""
from __future__ import annotations

import re


def norm_key(label: str) -> str:
    """Case/punctuation-insensitive lookup key: 'Vulnerability Scan' == 'VULNERABILITYSCAN'."""
    return re.sub(r"[^a-z0-9]", "", label.lower())
