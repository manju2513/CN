"""Cell layouts: hexagonal grid, Poisson point process, or from file.

Edge handling
-------------
* ``wraparound``: the area is a torus. All UE-cell displacements use the minimum image,
  so every UE sees the same interference geometry wherever it is (no edge effects).
* ``guard_zone``: plain plane; UEs are confined to the area shrunk by ``guard_zone_m``;
  cells in the guard zone still serve and interfere.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hosim.config import Cfg
from hosim.rng import RngStreams

SQRT3_2 = np.sqrt(3.0) / 2.0


@dataclass(frozen=True)
class Deployment:
    cell_xy: np.ndarray          # (B, 2) metres
    width_m: float
    height_m: float
    wraparound: bool
    ue_region: tuple[float, float, float, float]  # xmin, xmax, ymin, ymax where UEs may move

    @property
    def n_cells(self) -> int:
        return int(self.cell_xy.shape[0])

    def displacement(self, ue_xy: np.ndarray) -> np.ndarray:
        """Vector from each UE to each cell, shape (U, B, 2); minimum image on a torus."""
        d = self.cell_xy[None, :, :] - np.asarray(ue_xy)[:, None, :]
        if self.wraparound:
            size = np.array([self.width_m, self.height_m])
            d = d - size * np.round(d / size)
        return d

    def distance_2d(self, ue_xy: np.ndarray) -> np.ndarray:
        """2-D UE-cell distance, shape (U, B)."""
        return np.linalg.norm(self.displacement(ue_xy), axis=-1)

    def wrap(self, xy: np.ndarray) -> np.ndarray:
        if not self.wraparound:
            return xy
        return np.mod(xy, [self.width_m, self.height_m])


def hex_grid(isd_m: float, n_cols: int, n_rows: int) -> tuple[np.ndarray, float, float]:
    """Hexagonal lattice with odd rows shifted by ISD/2. With an even number of rows the
    lattice tiles a torus of size (n_cols*ISD) x (n_rows*ISD*sqrt(3)/2)."""
    dy = isd_m * SQRT3_2
    cols, rows = np.meshgrid(np.arange(n_cols), np.arange(n_rows))
    x = (cols + 0.5 * (rows % 2) + 0.25) * isd_m
    y = (rows + 0.5) * dy
    return np.column_stack([x.ravel(), y.ravel()]), n_cols * isd_m, n_rows * dy


def build_deployment(cfg: Cfg, rng: RngStreams) -> Deployment:
    dep = cfg.deployment
    isd = float(dep.inter_site_distance_m)
    _, width, height = hex_grid(isd, dep.hex_n_cols, dep.hex_n_rows)  # default area for all layouts

    if dep.layout == "hex":
        cell_xy, width, height = hex_grid(isd, dep.hex_n_cols, dep.hex_n_rows)
    elif dep.layout == "ppp":
        g = rng.get("deployment")
        n = max(2, int(g.poisson(dep.ppp_density_per_km2 * width * height / 1e6)))
        cell_xy = g.uniform([0.0, 0.0], [width, height], size=(n, 2))
    elif dep.layout == "file":
        cell_xy = np.atleast_2d(np.loadtxt(dep.layout_file, delimiter=",", skiprows=1, usecols=(0, 1)))
        if dep.layout_file_area_m is not None:
            width, height = map(float, dep.layout_file_area_m)
        else:
            cell_xy = cell_xy - cell_xy.min(axis=0) + isd / 2
            width, height = (cell_xy.max(axis=0) + isd / 2).tolist()
    else:  # validated in config
        raise ValueError(dep.layout)

    wrap = dep.edge_handling == "wraparound"
    if wrap:
        region = (0.0, width, 0.0, height)
    else:
        g = float(dep.guard_zone_m)
        if 2 * g >= min(width, height):
            raise ValueError("guard_zone_m leaves no room for UEs; enlarge the layout")
        region = (g, width - g, g, height - g)
    return Deployment(cell_xy=np.asarray(cell_xy, float), width_m=float(width), height_m=float(height),
                      wraparound=wrap, ue_region=region)
