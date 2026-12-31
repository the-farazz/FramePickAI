#!/usr/bin/env python3
"""Desktop launcher for FramePick AI."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from framepick.gui.main_window import FramePickApp


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    app = FramePickApp()
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
