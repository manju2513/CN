"""Phase 4 tests run on the final simulator (sim_v2/hosim), like tests_phase3. Run with:  python -m pytest tests_phase4"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import controller  # noqa: E402,F401  (binds `hosim` to sim_v2 before any test module imports it)


import importlib.util  # noqa: E402

import pytest  # noqa: E402


def load_train_joint():
    spec = importlib.util.spec_from_file_location("train_joint", ROOT / "scripts" / "train_joint.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def p3_mlp():
    """config/phase3.yaml with the milestone-1 MLP predictor (as the Phase 4 runs use it)."""
    from joint.config import load_phase4_config
    p4 = load_phase4_config()
    if not (ROOT / p4.predictor.controller_model).exists():
        pytest.skip("milestone-1 model not trained")
    return load_train_joint().phase3_config(p4)
