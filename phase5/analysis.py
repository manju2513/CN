"""Phase 5 statistics on final-test episode rows (one row per method x training seed x environment).

Unit of analysis = evaluation environment (scenario, final-test seed). A learned method's value in an environment
is the mean over its training seeds; a baseline has one episode per environment. Comparisons are paired on the
environments both methods ran.
  diff        mean over environments of (a - b)
  rel_pct     100 * (mean a - mean b) / mean b, bootstrap CI by resampling environments (ratio of means)
  wilcoxon    signed-rank over environments (two-sided; one-sided in a hypothesis' stated direction)
  holm        Holm-Bonferroni over a family of p-values
  seed level  per training seed: a_seed - b (b: same seed if b is learned, else the baseline) on the same
              environments; mean, t-test, and whether every / the mean seed difference has the stated sign
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

ENV = ["scenario", "seed"]


def env_values(df: pd.DataFrame, mech: str, method: str, metric: str, seeds=None) -> pd.Series:
    s = df[(df.mech == mech) & (df.method == method)]
    if seeds is not None:
        s = s[s.train_seed.isin(list(seeds))]
    return s.groupby(ENV)[metric].mean()


def seed_values(df: pd.DataFrame, mech: str, method: str, metric: str, envs) -> pd.Series:
    """-> per training seed: mean over the given environments (a baseline gives one value, seed -1)."""
    s = df[(df.mech == mech) & (df.method == method)].set_index(ENV)
    s = s[s.index.isin(envs)]
    return s.reset_index().groupby("train_seed")[metric].mean()


def bootstrap(a: np.ndarray, b: np.ndarray, n: int, seed: int, level: float) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    ma, mb = a[idx].mean(axis=1), b[idx].mean(axis=1)
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = 100 * (ma - mb) / mb
    return {"diff_lo": float(np.percentile(ma - mb, lo)), "diff_hi": float(np.percentile(ma - mb, hi)),
            "rel_lo": float(np.nanpercentile(rel, lo)) if np.isfinite(rel).any() else np.nan,
            "rel_hi": float(np.nanpercentile(rel, hi)) if np.isfinite(rel).any() else np.nan}


def wilcoxon(d: np.ndarray, alternative: str = "two-sided") -> float:
    d = np.asarray(d, float)
    if len(d) < 2 or np.allclose(d, 0):
        return 1.0
    try:
        return float(stats.wilcoxon(d, alternative=alternative).pvalue)
    except ValueError:
        return 1.0


def paired(df: pd.DataFrame, mech: str, a: str, b: str, metric: str, boot, direction: str | None = None) -> dict:
    va, vb = env_values(df, mech, a, metric), env_values(df, mech, b, metric)
    j = va.index.intersection(vb.index)
    x, y = va.loc[j].to_numpy(float), vb.loc[j].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    d = x - y
    out = {"mech": mech, "method": a, "vs": b, "metric": metric, "n_env": int(len(d)),
           "mean_method": float(x.mean()) if len(d) else np.nan, "mean_vs": float(y.mean()) if len(d) else np.nan,
           "diff": float(d.mean()) if len(d) else np.nan}
    out["rel_pct"] = 100 * out["diff"] / out["mean_vs"] if out["mean_vs"] else np.nan
    if len(d) >= 2:
        out.update(bootstrap(x, y, int(boot.n), int(boot.seed), float(boot.level)))
        out["dz"] = float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else 0.0
    out["wilcoxon_p"] = wilcoxon(d)
    if direction is not None:
        out["direction"] = direction
        out["wilcoxon_p_one_sided"] = wilcoxon(d, "less" if direction == "lower" else "greater")
    envs = list(j[ok])
    sa, sb = seed_values(df, mech, a, metric, envs), seed_values(df, mech, b, metric, envs)
    if len(sb) == 1 and -1 in sb.index:
        sd = sa - float(sb.iloc[0])
    elif len(sa) == 1 and -1 in sa.index:                # baseline vs a learned method: one value per seed of b
        sd = float(sa.iloc[0]) - sb
    else:
        sd = (sa - sb).dropna()
    out["seed_diffs"] = " ".join(f"{v:+.3f}" for v in sd.to_numpy())
    out["seed_mean_diff"] = float(sd.mean()) if len(sd) else np.nan
    out["seed_t_p"] = float(stats.ttest_1samp(sd, 0.0).pvalue) if len(sd) > 1 and sd.std() > 0 else np.nan
    if direction is not None and len(sd):
        sign = -1 if direction == "lower" else 1
        out["seed_mean_in_direction"] = bool(np.sign(sd.mean()) == sign)
        out["seeds_in_direction"] = int((np.sign(sd) == sign).sum())
        out["n_seeds"] = int(len(sd))
    return out


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


def env_summary(df: pd.DataFrame, mech: str, method: str, metric: str, boot) -> dict:
    v = env_values(df, mech, method, metric).dropna().to_numpy(float)
    if not len(v):
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "n_env": 0}
    rng = np.random.default_rng(int(boot.seed))
    m = v[rng.integers(0, len(v), size=(int(boot.n), len(v)))].mean(axis=1)
    lv = float(boot.level)
    return {"mean": float(v.mean()), "lo": float(np.percentile(m, (1 - lv) / 2 * 100)),
            "hi": float(np.percentile(m, (1 + lv) / 2 * 100)), "n_env": int(len(v))}


def hypotheses(df: pd.DataFrame, hyps: dict, boot, alpha: float) -> pd.DataFrame:
    rows = []
    for hid, h in hyps.items():
        for mech in h["mechs"]:
            r = paired(df, mech, h["method"], h["vs"], h["metric"], boot, h["direction"])
            rows.append({"hypothesis": hid, **r})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.wilcoxon_p_one_sided.to_numpy())
    t["env_significant"] = t.p_holm < alpha
    t["supported"] = t.env_significant & t.seed_mean_in_direction.fillna(False).astype(bool)
    return t
