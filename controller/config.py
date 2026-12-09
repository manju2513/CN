"""config/phase3.yaml loader and the simulator config it implies."""

from __future__ import annotations

import pathlib

import yaml

from controller.simpath import ROOT
from hosim.config import Cfg, deep_merge, load_config

DEFAULT_PATH = ROOT / "config" / "phase3.yaml"


def load_phase3_config(path: str | pathlib.Path | None = None, overrides: dict | None = None) -> Cfg:
    d = yaml.safe_load(pathlib.Path(path or DEFAULT_PATH).read_text(encoding="utf-8"))
    if overrides:
        d = deep_merge(d, overrides)
    return Cfg(d)


def sim_config(p3: Cfg, speed_kmh: float | None = None, isd_m: float | None = None, extra: dict | None = None) -> Cfg:
    """Simulator config for one Phase 3 scenario: sim_v2 defaults + phase3 `simulator.overrides`
    (+ a single UE speed and/or an ISD, + extra overrides)."""
    ov = [p3.simulator.overrides.to_dict(), {"mobility": {"n_ues": int(p3.scenarios.n_ues)}}]
    if speed_kmh is not None:
        ov.append({"mobility": {"speed_kmh_choices": [float(speed_kmh)], "speed_kmh_probs": [1.0]}})
    if isd_m is not None:
        ov.append({"deployment": {"inter_site_distance_m": float(isd_m)}})
    if extra:
        ov.append(extra)
    return load_config(overrides=ov)
