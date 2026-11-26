#!/usr/bin/env python3
"""Entrypoint retrocompatibile per la pipeline GLemma (delega a ``glemma.cli``)."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from glemma.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
