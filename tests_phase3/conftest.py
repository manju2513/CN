"""Phase 3 tests run on the final simulator (sim_v2/hosim), so they live outside `tests/` (which imports the
original v1 package in the same process). Run with:  python -m pytest tests_phase3"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import controller  # noqa: E402,F401  (binds `hosim` to sim_v2 before any test module imports it)
