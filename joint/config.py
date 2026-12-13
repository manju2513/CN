"""config/phase4.yaml loader."""

from __future__ import annotations

import pathlib

import yaml

import controller  # noqa: F401  (binds hosim to sim_v2 before anything imports it)
from controller.simpath import ROOT
from hosim.config import Cfg, deep_merge

DEFAULT_PATH = ROOT / "config" / "phase4.yaml"


def load_phase4_config(path: str | pathlib.Path | None = None, overrides: dict | None = None) -> Cfg:
    d = yaml.safe_load(pathlib.Path(path or DEFAULT_PATH).read_text(encoding="utf-8"))
    if overrides:
        d = deep_merge(d, overrides)
    return Cfg(d)
