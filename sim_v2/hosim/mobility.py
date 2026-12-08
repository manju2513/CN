"""UE mobility: straight line, random waypoint and Manhattan grid.

Each UE has one model and one constant nominal speed (drawn from the speed classes).
Fixed per-UE speed avoids the well-known speed decay of random waypoint with random
speeds and gives clean per-speed-class KPIs. All UEs are advanced together; the
Manhattan model only loops over the few UEs that reach an intersection in a step.
"""

from __future__ import annotations

import numpy as np

from hosim.config import Cfg
from hosim.constants import KMH_TO_MPS
from hosim.deployment import Deployment
from hosim.rng import RngStreams

MODELS = ("straight_line", "random_waypoint", "manhattan")
STRAIGHT, RWP, MANHATTAN = 0, 1, 2


class Mobility:
    def __init__(self, cfg: Cfg, deployment: Deployment, rng: RngStreams):
        self.dep = deployment
        mob = cfg.mobility
        self.rng = rng.get("mobility")
        g = self.rng
        n = int(mob.n_ues)
        self.n_ues = n
        xmin, xmax, ymin, ymax = deployment.ue_region
        self._lo = np.array([xmin, ymin])
        self._hi = np.array([xmax, ymax])

        names = list(mob.model_mix.keys())
        probs = np.array([mob.model_mix[k] for k in names], float)
        self.model = np.array([MODELS.index(names[i]) for i in g.choice(len(names), size=n, p=probs)], int)
        self.speed_kmh = np.asarray(mob.speed_kmh_choices, float)[
            g.choice(len(mob.speed_kmh_choices), size=n, p=np.asarray(mob.speed_kmh_probs, float))]
        self.nominal_speed_mps = self.speed_kmh * KMH_TO_MPS

        self.pos = g.uniform(self._lo, self._hi, size=(n, 2))
        self.heading = g.uniform(-np.pi, np.pi, size=n)
        self.paused = np.zeros(n)  # remaining RWP pause time (s)

        rwp = mob.random_waypoint
        self._pause_range = (float(rwp.pause_s_min), float(rwp.pause_s_max))
        self.waypoint = g.uniform(self._lo, self._hi, size=(n, 2))
        m = self.model == RWP
        d = self.waypoint[m] - self.pos[m]
        self.heading[m] = np.arctan2(d[:, 1], d[:, 0])

        self._init_manhattan(mob.manhattan)

    # ------------------------------------------------------------------ Manhattan
    def _init_manhattan(self, man: Cfg) -> None:
        g = self.rng
        span = self._hi - self._lo
        nblk = np.maximum(1, np.round(span / float(man.block_size_m))).astype(int)
        self.street_spacing = span / nblk           # rounded so the grid tiles the area / torus
        self._turn_p = np.array([man.p_straight, man.p_left, man.p_right], float)
        idx = np.flatnonzero(self.model == MANHATTAN)
        for i in idx:
            axis = int(g.integers(2))                 # 0: moving along x on a horizontal street
            other = 1 - axis
            k = g.integers(nblk[other] + (0 if self.dep.wraparound else 1))
            self.pos[i, other] = self._lo[other] + k * self.street_spacing[other]
            u = np.zeros(2)
            u[axis] = 1.0 if g.random() < 0.5 else -1.0
            self.heading[i] = np.arctan2(u[1], u[0])

    def _inside(self, p: np.ndarray, u: np.ndarray) -> bool:
        if self.dep.wraparound:
            return True
        q = p + u * 1e-6
        return bool(np.all(q >= self._lo - 1e-9) and np.all(q <= self._hi + 1e-9))

    def _step_manhattan(self, idx: np.ndarray, dist: np.ndarray) -> None:
        g = self.rng
        for i, s in zip(idx, dist):
            u = np.round([np.cos(self.heading[i]), np.sin(self.heading[i])])
            axis = 0 if u[0] != 0 else 1
            sp, o = self.street_spacing[axis], self._lo[axis]
            p = self.pos[i, axis]
            rel = (p - o) / sp
            nxt = o + (np.floor(rel + 1e-9) + 1) * sp if u[axis] > 0 else o + (np.ceil(rel - 1e-9) - 1) * sp
            to_next = abs(nxt - p)
            if s < to_next:
                self.pos[i] += u * s
                continue
            self.pos[i, axis] = nxt
            # choose straight / left / right; fall back to other options (or U-turn) at a guard-zone edge
            choice = g.choice(3, p=self._turn_p)
            options = [u, np.array([-u[1], u[0]]), np.array([u[1], -u[0]])]
            order = [choice] + [c for c in range(3) if c != choice]
            new_u = -u
            for c in order:
                if self._inside(self.pos[i], options[c]):
                    new_u = options[c]
                    break
            self.heading[i] = np.arctan2(new_u[1], new_u[0])
            self.pos[i] += new_u * (s - to_next)  # remainder << block size

    # ------------------------------------------------------------------ step
    @property
    def speed_mps(self) -> np.ndarray:
        """Instantaneous speed (0 while an RWP UE is paused)."""
        return np.where(self.paused > 0, 0.0, self.nominal_speed_mps)

    @property
    def velocity(self) -> np.ndarray:
        v = self.speed_mps
        return np.column_stack([v * np.cos(self.heading), v * np.sin(self.heading)])

    def step(self, dt_s: float) -> None:
        g = self.rng
        dist = self.nominal_speed_mps * dt_s

        # straight line
        m = np.flatnonzero(self.model == STRAIGHT)
        if m.size:
            u = np.column_stack([np.cos(self.heading[m]), np.sin(self.heading[m])])
            p = self.pos[m] + u * dist[m, None]
            if not self.dep.wraparound:  # specular reflection at guard-zone boundary
                below, above = p < self._lo, p > self._hi
                p = np.where(below, 2 * self._lo - p, np.where(above, 2 * self._hi - p, p))
                u = np.where(below | above, -u, u)
                self.heading[m] = np.arctan2(u[:, 1], u[:, 0])
            self.pos[m] = p

        # random waypoint
        m = np.flatnonzero(self.model == RWP)
        if m.size:
            pausing = self.paused[m] > 0
            self.paused[m] = np.maximum(0.0, self.paused[m] - dt_s)
            mv = m[~pausing]
            d = self.waypoint[mv] - self.pos[mv]
            rem = np.linalg.norm(d, axis=1)
            arrive = rem <= dist[mv]
            step = np.where(arrive, rem, dist[mv])
            self.pos[mv] += d / np.maximum(rem, 1e-12)[:, None] * step[:, None]
            arr = mv[arrive]
            if arr.size:
                self.paused[arr] = g.uniform(*self._pause_range, size=arr.size)
                self.waypoint[arr] = g.uniform(self._lo, self._hi, size=(arr.size, 2))
            d = self.waypoint[mv] - self.pos[mv]
            self.heading[mv] = np.arctan2(d[:, 1], d[:, 0])

        # Manhattan
        m = np.flatnonzero(self.model == MANHATTAN)
        if m.size:
            self._step_manhattan(m, dist[m])

        self.pos = self.dep.wrap(self.pos)
