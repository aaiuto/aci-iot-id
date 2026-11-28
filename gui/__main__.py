"""Console entry point: ``python -m gui`` (same as ``python -m gui.server``).

The KG backend auto-selects Neo4j when reachable, otherwise embedded Kuzu.
"""
from .server import main

if __name__ == "__main__":
    main()
