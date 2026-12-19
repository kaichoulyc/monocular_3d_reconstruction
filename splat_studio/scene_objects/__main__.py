"""Allow invoking ``python -m splat_studio.scene_objects``."""

from __future__ import annotations

import sys

from splat_studio.scene_objects.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
