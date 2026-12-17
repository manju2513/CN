"""Evaluation matrix: every (speed, ISD, cell load, mobility model) scenario of config `matrix`, in a fixed order
(speed fastest, then ISD, load, mobility), so a scenario's index, and with it its seeds, never depends on which
design or subset is run.

A scenario dict carries what both evaluation harnesses need ("index", "name", "speed_kmh", "isd_m"; speed_kmh is
None for the mixed-speed scenario: controller.config.sim_config then keeps the sim_v2 speed mix) plus "sim_overrides"
for the remaining factors (cell load, mobility model), to be merged into the job's phase3 simulator.overrides.
"""

from __future__ import annotations

import itertools

from hosim.config import Cfg, deep_merge

MIXED = "mixed"
MOBILITY_MODELS = ("straight_line", "random_waypoint", "manhattan")
MOBILITY_SHORT = {"straight_line": "line", "random_waypoint": "rwp", "manhattan": "manh"}


def _speed_name(v) -> str:
    return MIXED if str(v) == MIXED else f"v{int(float(v))}"


def scenario_name(speed, isd, load, mobility) -> str:
    return f"{_speed_name(speed)}_isd{int(isd)}_load{float(load):g}_{MOBILITY_SHORT[mobility]}"


def sim_overrides(load: float, mobility: str) -> dict:
    if mobility not in MOBILITY_MODELS:
        raise ValueError(mobility)
    return {"deployment": {"cell_load": float(load)},
            "mobility": {"model_mix": {m: (1.0 if m == mobility else 0.0) for m in MOBILITY_MODELS}}}


def all_scenarios(p5: Cfg) -> list[dict]:
    m = p5.matrix
    out = []
    for mob, load, isd, v in itertools.product(m.mobility, m.cell_load, m.isd_m, m.speeds_kmh):
        mixed = str(v) == MIXED
        out.append({"index": len(out), "name": scenario_name(v, isd, load, mob),
                    "speed_kmh": None if mixed else float(v), "speed": MIXED if mixed else float(v),
                    "isd_m": float(isd), "cell_load": float(load), "mobility": str(mob),
                    "sim_overrides": sim_overrides(load, mob)})
    return out


def _match(sc: dict, rule: dict) -> bool:
    for k, vals in rule.items():
        key = "speed" if k == "speeds_kmh" else k
        want = [v if str(v) == MIXED else float(v) for v in vals] if key != "mobility" else list(vals)
        if sc[key] not in want:
            return False
    return True


def subset(p5: Cfg, name: str) -> list[dict]:
    """Scenarios of subset `name` (config matrix.subsets: union of rules; 'all' = full factorial)."""
    sc = all_scenarios(p5)
    if name == "all":
        return sc
    rules = [r.to_dict() if hasattr(r, "to_dict") else dict(r) for r in p5.matrix.subsets[name]]
    return [s for s in sc if any(_match(s, r) for r in rules)]


def design(p5: Cfg, name: str) -> dict[str, dict]:
    """-> {mech: {"scenarios": [...], "episodes": k}} for design `name`."""
    d = p5.matrix.designs[name]
    return {mech: {"scenarios": subset(p5, str(d[mech].subset)), "episodes": int(d[mech].episodes)}
            for mech in d.keys()}


def job_p3(p3_dict: dict, sc: dict) -> dict:
    """A phase3 config dict for one scenario: simulator.overrides + the scenario's factors and the matrix n_ues."""
    return deep_merge(p3_dict, {"simulator": {"overrides": sc["sim_overrides"]}})
