"""Phase 4 tests run on the final simulator (sim_v2/hosim), like tests_phase3. Run with:  python -m pytest tests_phase4"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import controller  # noqa: E402,F401  (binds `hosim` to sim_v2 before any test module imports it)
