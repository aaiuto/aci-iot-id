"""Entry point for ``python -m kg``; delegates to :mod:`kg.build_cli`."""
from .build_cli import main  # noqa: F401

if __name__ == "__main__":
    import sys
    raise SystemExit(main())
