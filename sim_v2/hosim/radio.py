"""Radio front end: deployment + mobility + channel + measurements, stepped together.

The handover simulator (milestone 2) builds on this; it has no handover logic itself.
"""

from __future__ import annotations

import numpy as np

from hosim.channel import Channel, ChannelSample
from hosim.config import Cfg
from hosim.deployment import Deployment, build_deployment
from hosim.measurement import Measurements
from hosim.mobility import Mobility
from hosim.rng import RngStreams


class RadioScene:
    def __init__(self, cfg: Cfg, seed: int | None = None):
        self.cfg = cfg
        self.rng = RngStreams(cfg.sim.seed if seed is None else seed)
        self.dt_s = float(cfg.sim.time_step_ms) / 1000.0
        self.deployment: Deployment = build_deployment(cfg, self.rng)
        self.mobility = Mobility(cfg, self.deployment, self.rng)
        self.channel = Channel(cfg, self.deployment, self.mobility.n_ues, self.rng)
        self.meas = Measurements(cfg, self.mobility.n_ues, self.deployment.n_cells)
        self.t_s = 0.0
        self.last: ChannelSample | None = None

    def step(self) -> ChannelSample:
        """Advance one time step: move UEs, sample the channel, update measurements."""
        self.mobility.step(self.dt_s)
        self.t_s += self.dt_s
        self.last = self.channel.step(self.mobility.pos, self.mobility.speed_mps, self.dt_s)
        self.meas.update(self.last.rsrp_dBm)
        return self.last

    @property
    def n_steps(self) -> int:
        return int(round(float(self.cfg.sim.duration_s) / self.dt_s))

    def ue_positions(self) -> np.ndarray:
        return self.mobility.pos.copy()
