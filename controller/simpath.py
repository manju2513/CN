"""Make `import hosim` resolve to the final simulator, sim_v2/hosim.

The editable install of this repository exposes the original (v1) `hosim`. Phase 3 runs on the corrected
simulator (v2), which Phase 2's final results and predictor were built on, so sim_v2 is put first on sys.path.
Importing `hosim` before this module would bind v1; that is detected and refused.
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SIM_DIR = ROOT / "sim_v2"

if "hosim" in sys.modules and SIM_DIR not in pathlib.Path(sys.modules["hosim"].__file__).resolve().parents:
    raise ImportError("hosim (v1) was imported before controller; import controller first so Phase 3 uses sim_v2")
# always first: a spawned worker inherits sys.path and may then put the repository root (which holds the v1
# package directory) in front of it
while str(SIM_DIR) in sys.path:
    sys.path.remove(str(SIM_DIR))
sys.path.insert(0, str(SIM_DIR))

import hosim  # noqa: E402

assert SIM_DIR in pathlib.Path(hosim.__file__).resolve().parents, f"wrong hosim: {hosim.__file__}"
