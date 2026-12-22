#!/usr/bin/env python3
"""One-command AMD Radeon RX 9060 XT (gfx1200) smoke test for dynamic_attention.

Delegates to :mod:`scripts.check_780m` with ``--arch gfx1200`` by default so
users on RDNA 4 (Navi 44 / RX 9060 XT) have a dedicated verification entry point.

Usage:
    # On AMD Radeon RX 9060 XT (gfx1200) ROCm machine:
    python3 scripts/check_9060xt.py

    # On CPU-only CI/devbox:
    python3 scripts/check_9060xt.py --allow-cpu
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from scripts import check_780m as _check_780m  # noqa: E402
except ImportError:
    if str(_SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPT_DIR))
    import check_780m as _check_780m  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--arch" not in args and not any(a.startswith("--arch=") for a in args):
        args = ["--arch", "gfx1200", *args]
    return _check_780m.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
