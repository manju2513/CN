"""config/phase5.yaml loader."""

from __future__ import annotations

import pathlib

import yaml

from controller.simpath import ROOT
from hosim.config import Cfg, deep_merge

DEFAULT_PATH = ROOT / "config" / "phase5.yaml"


def load_phase5_config(path: str | pathlib.Path | None = None, overrides: dict | None = None) -> Cfg:
    d = yaml.safe_load(pathlib.Path(path or DEFAULT_PATH).read_text(encoding="utf-8"))
    if overrides:
        d = deep_merge(d, overrides)
    return Cfg(d)
