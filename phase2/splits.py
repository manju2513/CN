"""Group splits (never by row) and generalisation splits.

A group is a simulated environment (`env_group` = simulator seed) by default: all UEs of an episode share
the deployment and the shadowing maps, and two datasets that reuse a seed contain the same UE paths.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from hosim.config import Cfg

def group_keys(samples: pd.DataFrame, group_by: str) -> pd.Series:
    if group_by == "seed":
        return samples.env_group.astype(str)
    if group_by == "episode":
        return samples.source + ":" + samples.episode_id.astype(str)
    if group_by == "trajectory":   # same seed + same UE = same path, whatever the source
        return samples.env_group.astype(str) + ":" + samples.ue.astype(str)
    raise ValueError(f"split.group_by must be seed|episode|trajectory, got {group_by}")


def _allocate(groups: list, fractions: dict[str, float], rng_test: np.random.Generator,
              rng_fit: np.random.Generator) -> dict:
    """Cut groups by the fractions; every split gets >= 1 group when there are >= 3.
    The test groups depend only on rng_test; rng_fit re-partitions the rest into train / val."""
    g = sorted(groups)
    n = len(g)
    n_val = int(round(fractions["val"] * n))
    n_test = int(round(fractions["test"] * n))
    if n >= 3:
        n_val, n_test = max(n_val, 1), max(n_test, 1)
    g = list(rng_test.permutation(np.array(g, dtype=object)))
    test, rest = g[:n_test], sorted(g[n_test:])
    rest = list(rng_fit.permutation(np.array(rest, dtype=object)))
    out = {k: "test" for k in test}
    out.update({k: ("val" if i < n_val else "train") for i, k in enumerate(rest)})
    return out


def main_split(samples: pd.DataFrame, cfg: Cfg, seed: int | None = None) -> pd.Series:
    """train / val / test per row, allocated by group inside each stratum.

    The test groups are fixed by `cfg.seed` (the test set is the same for every run); `seed` only
    re-partitions the remaining groups into train and val (the 5 repetitions of a model)."""
    sc = cfg.split
    rng_test = np.random.default_rng(int(cfg.seed))
    rng_fit = np.random.default_rng(int(cfg.seed if seed is None else seed))
    keys = group_keys(samples, sc.group_by)
    strat_cols = list(sc.stratify_by)
    # a group may span strata (e.g. one seed simulated with two mechanisms): stratify on its first stratum
    gs = pd.DataFrame({"g": keys, **{c: samples[c] for c in strat_cols}}).drop_duplicates("g")
    assign = {}
    for _, part in gs.groupby(strat_cols, sort=True):
        assign.update(_allocate(list(part.g), dict(sc.fractions), rng_test, rng_fit))
    return keys.map(assign).rename("split")


def generalization_splits(samples: pd.DataFrame, cfg: Cfg, base: pd.Series) -> dict[str, pd.Series]:
    """Train on one condition, test on another.

    Training rows: rows of the training condition in the main train / val groups. Test rows: rows of the
    held-out condition whose environment (simulator seed) supplies no train or val row, so no environment
    is on both sides. A held-out condition simulated with its own seeds (other mechanism, other ISD) is
    therefore used in full; a held-out speed shares episodes with the others and comes from the main
    test groups only. Remaining rows are 'unused'."""
    gc = cfg.split.generalization

    def make(train_mask: pd.Series, test_mask: pd.Series) -> pd.Series:
        s = pd.Series("unused", index=samples.index, name="split")
        s[train_mask & (base == "train")] = "train"
        s[train_mask & (base == "val")] = "val"
        fit_envs = samples.env_group[s.isin(["train", "val"])]
        s[test_mask & ~samples.env_group.isin(fit_envs)] = "test"
        return s

    return {
        "unseen_speed": make(samples.speed_kmh.isin(gc.unseen_speed.train_kmh),
                             samples.speed_kmh.isin(gc.unseen_speed.test_kmh)),
        "density": make(samples.isd_m.isin(gc.density.train_isd_m), samples.isd_m.isin(gc.density.test_isd_m)),
        "mechanism": make(samples.mechanism.isin(gc.mechanism.train), samples.mechanism.isin(gc.mechanism.test)),
    }


def window_hashes(W: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Hash of each sample's raw window + cell ids (float16 bytes, as stored)."""
    w16 = np.ascontiguousarray(W.astype(np.float16))
    c = np.ascontiguousarray(C)
    return np.array([hashlib.blake2b(w16[i].tobytes() + c[i].tobytes(), digest_size=12).hexdigest()
                     for i in range(len(W))])


def duplicate_report(samples: pd.DataFrame, split: pd.Series, hashes: np.ndarray) -> dict[str, int]:
    """Exact duplicates (identical window) and same-moment duplicates (same environment, UE and time)."""
    df = pd.DataFrame({"h": hashes, "split": split.values,
                       "moment": samples.env_group.astype(str) + ":" + samples.ue.astype(str) + ":"
                       + samples.t_s.round(3).astype(str)})
    df = df[df.split.isin(["train", "val", "test"])]

    def cross(col):
        n = df.groupby(col).split.nunique()
        return int(df[df[col].isin(n[n > 1].index)].shape[0])

    return {"rows": len(df),
            "exact_duplicate_rows_total": int(df.h.duplicated(keep=False).sum()),
            "exact_duplicate_rows_across_splits": cross("h"),
            "same_moment_rows_across_splits": cross("moment"),
            "groups_in_more_than_one_split": int(
                samples.loc[df.index].assign(s=df.split).groupby("env_group").s.nunique().gt(1).sum())}
