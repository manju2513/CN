"""Static parameters: one fixed setting per scenario (no per-UE changes).

grid_search: every setting of baselines.static_grid.<mech> on the tuning seeds of every scenario; the oracle
static baseline uses each scenario's lowest mean total cost (selected on tuning seeds, evaluated on evaluation
seeds). bayes_opt: per scenario, a Gaussian process (Matern 2.5 + white noise, normalised inputs) on mean total
cost over the tuning seeds, expected improvement over the candidate grid; the result is the evaluated setting
with the lowest posterior mean. Its budget (n_init + n_iter settings) is reported next to the grid's.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from controller.evaluate import run_jobs, scenarios, tuning_seeds


class StaticPolicy:
    kind = "params"
    needs_state = False

    def __init__(self, params: dict):
        self.initial_params = {k: float(v) for k, v in params.items()}

    def act(self, states, reqs):
        return [None] * len(reqs)                 # keep: the cell values set before warm-up stay in force


class SteerPolicy:
    """Diagnostic (action-space reachability): the main RL action set (per-UE changes from the configured
    default, one step per decision), steered greedily toward a target setting. Compared with StaticPolicy on
    the same target, it shows how much is lost because the changes are per UE and gradual."""
    kind = "discrete"
    needs_state = False

    def __init__(self, actions, target: dict):
        self.actions, self.target = actions, {k: float(v) for k, v in target.items()}

    def _choice(self, d, cur: float):
        tgt = self.target.get(d.param)
        if tgt is None or d.kind == "choice":
            return tgt if d.kind == "choice" else 0
        if d.kind == "delta":
            return min(d.choices, key=lambda c: (abs(cur + c - tgt), abs(c)))
        i = int(np.argmin(np.abs(np.asarray(d.values) - cur)))
        j = int(np.argmin(np.abs(np.asarray(d.values) - tgt)))
        return int(np.sign(j - i))

    def act(self, states, reqs):
        out = []
        for r in reqs:
            mc = r.get("max_candidates", 0)
            want = tuple(self._choice(d, d.current(r["params"], mc)) for d in self.actions.dims)
            out.append(self.actions.table.index(want))
        return out


def _jobs(p3, mech, settings: list[dict], scen: list[dict], tag: str) -> list[dict]:
    return [{"mech": mech, "scenario": sc, "seed": s,
             "spec": {"name": f"{tag}{i}", "kind": "static", "params": {"all": prm}}}
            for i, prm in enumerate(settings) for sc in scen for s in tuning_seeds(p3, sc)]


def grid_search(p3, mech: str, workers=None) -> tuple[pd.DataFrame, dict]:
    g = p3.baselines.static_grid[mech]
    names = list(g.keys())
    settings = [dict(zip(names, map(float, v))) for v in itertools.product(*[g[n] for n in names])]
    scen = scenarios(p3)
    df = pd.DataFrame(run_jobs(_jobs(p3, mech, settings, scen, "grid"), workers, p3))
    df["setting"] = df.controller.str[4:].astype(int)
    m = df.groupby(["scenario", "setting"]).total_cost_per_ue_min.mean().reset_index()
    best = m.loc[m.groupby("scenario").total_cost_per_ue_min.idxmin()]
    chosen = {r.scenario: settings[int(r.setting)] for r in best.itertuples()}
    for i, prm in enumerate(settings):
        for k, v in prm.items():
            m.loc[m.setting == i, k] = v
    return m, chosen


def _candidates(spec) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Candidate settings and their normalised coordinates in [0, 1]^d."""
    names, axes = [], []
    for name in spec.keys():
        s = spec[name]
        if hasattr(s, "keys") and "step" in s:
            vals = np.arange(float(s["low"]), float(s["high"]) + 1e-9, float(s["step"]))
        else:
            vals = np.asarray([float(v) for v in s])
        names.append(name)
        axes.append(vals)
    grid = np.array(list(itertools.product(*axes)))
    unit = np.array(list(itertools.product(*[np.linspace(0, 1, len(a)) for a in axes])))
    return names, grid, unit


def bayes_opt(p3, mech: str, workers=None) -> tuple[pd.DataFrame, dict]:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    from scipy.stats import norm
    bo = p3.baselines.bayes_opt
    names, grid, unit = _candidates(bo[mech])
    scen = scenarios(p3)
    rng = np.random.default_rng(int(bo.seed))
    tried = {sc["name"]: [] for sc in scen}               # list of (candidate index, mean cost)
    hist = []
    n_total = int(bo.n_init) + int(bo.n_iter)
    for it in range(n_total):
        pick = {}
        for sc in scen:
            done_idx = [i for i, _ in tried[sc["name"]]]
            if it < int(bo.n_init):
                free = np.setdiff1d(np.arange(len(grid)), done_idx)
                pick[sc["name"]] = int(rng.choice(free))
                continue
            X = unit[done_idx]
            y = np.array([c for _, c in tried[sc["name"]]])
            mu_y, sd_y = y.mean(), y.std() + 1e-9
            gp = GaussianProcessRegressor(ConstantKernel(1.0) * Matern(length_scale=[0.3] * X.shape[1], nu=2.5)
                                          + WhiteKernel(0.1), normalize_y=False, random_state=0)
            gp.fit(X, (y - mu_y) / sd_y)
            m, s = gp.predict(unit, return_std=True)
            best = ((y - mu_y) / sd_y).min()
            z = (best - m) / np.maximum(s, 1e-9)
            ei = (best - m) * norm.cdf(z) + s * norm.pdf(z)
            ei[done_idx] = -np.inf
            pick[sc["name"]] = int(np.argmax(ei))
        jobs = []
        for sc in scen:
            prm = dict(zip(names, map(float, grid[pick[sc["name"]]])))
            jobs += [{"mech": mech, "scenario": sc, "seed": s,
                      "spec": {"name": f"bo{pick[sc['name']]}", "kind": "static", "params": {"all": prm}}}
                     for s in tuning_seeds(p3, sc)]
        res = pd.DataFrame(run_jobs(jobs, workers, p3))
        for sc in scen:
            c = float(res[res.scenario == sc["name"]].total_cost_per_ue_min.mean())
            tried[sc["name"]].append((pick[sc["name"]], c))
            hist.append({"scenario": sc["name"], "iteration": it, "candidate": pick[sc["name"]], "cost": c,
                         **dict(zip(names, map(float, grid[pick[sc["name"]]])))})
    # final choice: evaluated setting with the lowest GP posterior mean (robust to noise)
    chosen = {}
    for sc in scen:
        idx = [i for i, _ in tried[sc["name"]]]
        y = np.array([c for _, c in tried[sc["name"]]])
        gp = GaussianProcessRegressor(ConstantKernel(1.0) * Matern(length_scale=[0.3] * unit.shape[1], nu=2.5)
                                      + WhiteKernel(0.1), normalize_y=True, random_state=0).fit(unit[idx], y)
        k = idx[int(np.argmin(gp.predict(unit[idx])))]
        chosen[sc["name"]] = dict(zip(names, map(float, grid[k])))
    return pd.DataFrame(hist), chosen
