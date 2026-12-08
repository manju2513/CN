"""Configuration loading, merging and validation.

`load_config()` reads config/default.yaml, deep-merges any scenario files / dict
overrides on top, validates the result and returns a read-only `Cfg` view.
"""

from __future__ import annotations

import copy
import math
import pathlib
from typing import Any, Iterable

import yaml

from hosim import constants as C

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "config" / "default.yaml"


class Cfg:
    """Read-only attribute/item view of a nested dict."""

    __slots__ = ("_data",)

    def __init__(self, data: dict):
        object.__setattr__(self, "_data", data)

    def _wrap(self, v: Any) -> Any:
        return Cfg(v) if isinstance(v, dict) else v

    def __getattr__(self, key: str) -> Any:
        try:
            return self._wrap(self._data[key])
        except KeyError:
            raise AttributeError(f"config key '{key}' not found") from None

    def __getitem__(self, key: Any) -> Any:
        return self._wrap(self._data[key])

    def __contains__(self, key: Any) -> bool:
        return key in self._data

    def get(self, key: Any, default: Any = None) -> Any:
        return self._wrap(self._data.get(key, default))

    def keys(self):
        return self._data.keys()

    def items(self):
        return ((k, self._wrap(v)) for k, v in self._data.items())

    def __setattr__(self, key, value):
        raise AttributeError("Cfg is read-only; build a new config with load_config(overrides=...)")

    def to_dict(self) -> dict:
        return copy.deepcopy(self._data)

    def __repr__(self) -> str:
        return f"Cfg({self._data!r})"


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml(path: str | pathlib.Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(
    path: str | pathlib.Path | None = None,
    overrides: dict | str | pathlib.Path | Iterable[dict | str | pathlib.Path] | None = None,
) -> Cfg:
    data = _read_yaml(path or DEFAULT_CONFIG_PATH)
    if overrides is not None:
        if isinstance(overrides, (dict, str, pathlib.Path)):
            overrides = [overrides]
        for ov in overrides:
            data = deep_merge(data, ov if isinstance(ov, dict) else _read_yaml(ov))
    validate(data)
    return Cfg(data)


class ConfigError(ValueError):
    pass


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def _is_multiple(value: float, step: float) -> bool:
    return math.isclose(value / step, round(value / step), abs_tol=1e-9)


def validate(d: dict) -> None:
    sim, dep, ch, meas = d["sim"], d["deployment"], d["channel"], d["measurement"]
    dt = sim["time_step_ms"]
    _check(dt > 0, "sim.time_step_ms must be > 0")

    _check(dep["layout"] in ("hex", "ppp", "file"), "deployment.layout must be hex|ppp|file")
    _check(dep["edge_handling"] in ("wraparound", "guard_zone"), "deployment.edge_handling invalid")
    if dep["layout"] == "hex" and dep["edge_handling"] == "wraparound":
        _check(dep["hex_n_rows"] % 2 == 0, "hex wrap-around needs an even deployment.hex_n_rows")

    _check(ch["scenario"] in ("UMi_street_canyon", "UMa"), "channel.scenario must be UMi_street_canyon|UMa")
    _check(ch["los"]["mode"] in ("spatially_consistent", "all_los", "all_nlos"), "channel.los.mode invalid")

    _check(meas["l3"]["filter_coefficient_k"] in C.FILTER_COEFFICIENT_ALLOWED,
           f"measurement.l3.filter_coefficient_k must be one of {C.FILTER_COEFFICIENT_ALLOWED}")
    for key in ("l1_filter_window_ms",):
        _check(_is_multiple(meas[key], dt), f"measurement.{key} must be a multiple of sim.time_step_ms")
    _check(_is_multiple(meas["l3"]["input_period_ms"], dt), "measurement.l3.input_period_ms must be a multiple of dt")
    _check(meas["report_interval_ms"] in C.REPORT_INTERVAL_ALLOWED_MS, "measurement.report_interval_ms not a 3GPP value")

    rlf = d["rlf"]
    _check(rlf["t310_ms"] in C.T310_ALLOWED_MS, f"rlf.t310_ms must be one of {C.T310_ALLOWED_MS}")
    _check(rlf["n310"] in C.N310_ALLOWED, f"rlf.n310 must be one of {C.N310_ALLOWED}")
    _check(rlf["n311"] in C.N311_ALLOWED, f"rlf.n311 must be one of {C.N311_ALLOWED}")
    _check(rlf["sinr_qin_dB"] > rlf["sinr_qout_dB"], "rlf.sinr_qin_dB must exceed sinr_qout_dB")

    ho = d["handover"]
    _check(ho["mechanism"] in ("a3", "cho", "ltm"), "handover.mechanism must be a3|cho|ltm")
    _check(ho["command_delivery"] in ("per_transmission", "t310_not_running", "source_sinr_above_qout", "always", "bler_curve"),
           "handover.command_delivery invalid")
    _check(_is_multiple(ho["command_retx_period_ms"], dt), "handover.command_retx_period_ms must be a multiple of dt")
    for mech, keys in (("a3", ["time_to_trigger_ms"]),
                       ("cho", ["prep_time_to_trigger_ms", "exec_time_to_trigger_ms", "release_time_to_trigger_ms"]),
                       ("ltm", ["candidate_add_time_to_trigger_ms", "ltm_time_to_trigger_ms"])):
        for k in keys:
            _check(ho[mech][k] in C.TTT_ALLOWED_MS, f"handover.{mech}.{k} must be one of {C.TTT_ALLOWED_MS}")
    lo, hi = C.A3_OFFSET_RANGE_DB
    _check(lo <= ho["a3"]["a3_offset_dB"] <= hi and _is_multiple(ho["a3"]["a3_offset_dB"], C.OFFSET_STEP_DB),
           "handover.a3.a3_offset_dB out of 3GPP range/step")
    lo, hi = C.HYSTERESIS_RANGE_DB
    _check(lo <= ho["a3"]["hysteresis_dB"] <= hi and _is_multiple(ho["a3"]["hysteresis_dB"], C.OFFSET_STEP_DB),
           "handover.a3.hysteresis_dB out of 3GPP range/step")
    _check(ho["a3"]["interruption_ms"] >= ho["cho"]["interruption_ms"] >= min(
        ho["ltm"]["interruption_ms_rach_less"], ho["ltm"]["interruption_ms_with_rach"]),
        "interruption times must satisfy legacy >= CHO >= LTM")

    mob = d["mobility"]
    _check(abs(sum(mob["model_mix"].values()) - 1.0) < 1e-6, "mobility.model_mix must sum to 1")
    _check(set(mob["model_mix"]) <= {"straight_line", "random_waypoint", "manhattan"}, "unknown mobility model")
    _check(len(mob["speed_kmh_choices"]) == len(mob["speed_kmh_probs"]), "speed choices/probs length mismatch")
    _check(abs(sum(mob["speed_kmh_probs"]) - 1.0) < 1e-6, "mobility.speed_kmh_probs must sum to 1")
    man = mob["manhattan"]
    _check(abs(man["p_straight"] + man["p_left"] + man["p_right"] - 1.0) < 1e-6, "manhattan turn probs must sum to 1")
