"""Seeded random streams.

All randomness flows from one root seed. Each component asks for a named stream; the
stream is derived from (seed, crc32(name)), so

* the same seed gives identical results, and
* switching one component on/off (e.g. shadowing) does not shift the random numbers
  seen by any other component (e.g. mobility). This is what makes A/B checks such as
  "shadowing on vs off along the *same* trajectories" possible.
"""

from __future__ import annotations

import zlib

import numpy as np


class RngStreams:
    def __init__(self, seed: int):
        self.seed = int(seed)
        self._issued: set[str] = set()

    def get(self, name: str) -> np.random.Generator:
        """Return the Generator for stream `name`. Each name may be requested once,
        so two components cannot silently share (and correlate) a stream."""
        if name in self._issued:
            raise ValueError(f"RNG stream '{name}' was already issued")
        self._issued.add(name)
        key = zlib.crc32(name.encode("utf-8"))
        return np.random.default_rng(np.random.SeedSequence(entropy=self.seed, spawn_key=(key,)))
