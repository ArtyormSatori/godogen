"""Shared test setup.

The generator's Python lives in two non-package directories (`scripts/` and
`asset-gen/tools/`, the latter with a hyphen that blocks normal imports), so
put both on ``sys.path`` to import the modules under test by name.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

for rel in ("scripts", "asset-gen/tools"):
    path = REPO_ROOT / rel
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
