"""Phase 5 tests run on the final simulator (sim_v2/hosim). Run with:  python -m pytest tests_phase5"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import controller  # noqa: E402,F401  (binds `hosim` to sim_v2 before any test module imports it)
