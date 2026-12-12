"""Replay buffer. Discrete actions are stored as INDICES (int64), never as parameter values (base-paper bug 1).

Optional raw predictor inputs (window float16 + context vector) are stored too, so that Phase 4 can recompute
the predictor's output with gradients from Phase 3 buffers. save()/load() use one .npz plus a JSON header
(FORMAT_VERSION) so a Phase 4 run can start from a Phase 3 checkpoint.
"""

from __future__ import annotations

import json
import numbers
import pathlib

import numpy as np

FORMAT_VERSION = 1


class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int, action_kind: str = "discrete", action_dim: int = 1,
                 raw_window_shape: tuple | None = None, raw_ctx_dim: int | None = None):
        if action_kind not in ("discrete", "continuous"):
            raise ValueError(action_kind)
        self.capacity, self.state_dim, self.kind, self.action_dim = int(capacity), int(state_dim), action_kind, int(action_dim)
        n = self.capacity
        self.s = np.zeros((n, state_dim), np.float32)
        self.s2 = np.zeros((n, state_dim), np.float32)
        self.a = np.zeros(n, np.int64) if action_kind == "discrete" else np.zeros((n, action_dim), np.float32)
        self.r = np.zeros(n, np.float32)
        self.done = np.zeros(n, bool)
        self.disc = np.zeros(n, np.float32)      # bootstrap discount of each transition (used if has_disc)
        self.has_disc = False
        self.raw_window_shape = tuple(raw_window_shape) if raw_window_shape else None
        self.raw_ctx_dim = raw_ctx_dim
        if self.raw_window_shape:
            self.w = np.zeros((n,) + self.raw_window_shape, np.float16)
            self.w2 = np.zeros((n,) + self.raw_window_shape, np.float16)
            self.c = np.zeros((n, raw_ctx_dim), np.float32)
            self.c2 = np.zeros((n, raw_ctx_dim), np.float32)
        self.i = 0
        self.size = 0

    def add(self, s, a, r, s2, done, raw=None, raw2=None, disc=None) -> None:
        if self.kind == "discrete":
            if isinstance(a, (bool, np.bool_)) or not isinstance(a, (numbers.Integral, np.integer)):
                raise TypeError(f"discrete actions must be integer indices, got {type(a).__name__} {a!r}")
            self.a[self.i] = int(a)
        else:
            self.a[self.i] = np.asarray(a, np.float32).reshape(self.action_dim)
        self.s[self.i] = s
        self.s2[self.i] = 0.0 if s2 is None else s2
        self.r[self.i] = r
        self.done[self.i] = bool(done) or s2 is None
        if disc is not None:
            self.disc[self.i], self.has_disc = disc, True
        if self.raw_window_shape and raw is not None:
            self.w[self.i], self.c[self.i] = raw
            if raw2 is not None:
                self.w2[self.i], self.c2[self.i] = raw2
        self.i = (self.i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        idx = rng.integers(0, self.size, size=batch)
        out = {"s": self.s[idx], "a": self.a[idx], "r": self.r[idx], "s2": self.s2[idx], "done": self.done[idx]}
        if self.has_disc:
            out["disc"] = self.disc[idx]
        if self.raw_window_shape:
            out.update(w=self.w[idx], c=self.c[idx], w2=self.w2[idx], c2=self.c2[idx])
        return out

    def __len__(self) -> int:
        return self.size

    def save(self, path: str | pathlib.Path) -> None:
        path = pathlib.Path(path)
        n = self.size
        arrays = {"s": self.s[:n], "a": self.a[:n], "r": self.r[:n], "s2": self.s2[:n], "done": self.done[:n]}
        if self.has_disc:
            arrays["disc"] = self.disc[:n]
        if self.raw_window_shape:
            arrays.update(w=self.w[:n], w2=self.w2[:n], c=self.c[:n], c2=self.c2[:n])
        np.savez_compressed(path.with_suffix(".npz"), **arrays)
        head = {"format_version": FORMAT_VERSION, "capacity": self.capacity, "state_dim": self.state_dim,
                "action_kind": self.kind, "action_dim": self.action_dim, "size": n, "next": self.i,
                "raw_window_shape": self.raw_window_shape, "raw_ctx_dim": self.raw_ctx_dim}
        path.with_suffix(".json").write_text(json.dumps(head, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "ReplayBuffer":
        path = pathlib.Path(path)
        h = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if h["format_version"] != FORMAT_VERSION:
            raise ValueError(f"replay format {h['format_version']} != {FORMAT_VERSION}")
        b = cls(h["capacity"], h["state_dim"], h["action_kind"], h["action_dim"], h["raw_window_shape"], h["raw_ctx_dim"])
        z = np.load(path.with_suffix(".npz"))
        n = h["size"]
        for k in z.files:
            getattr(b, k)[:n] = z[k]
        b.size, b.i = n, h["next"]
        b.has_disc = "disc" in z.files
        return b
