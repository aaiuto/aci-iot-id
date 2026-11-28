"""Real-time intrusion-detection web console.

The path setup lives here so every entry point (console script, ``python -m
gui``, ``python -m gui.server``, ``import gui.server``) gets the pipeline
modules importable before any submodule loads.
"""

import sys
from pathlib import Path

# Put the project root on sys.path so the pipeline modules import when run as a script.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "rag_system") not in sys.path:
    sys.path.insert(0, str(_ROOT / "rag_system"))
