"""Value-based agents (torch). DQN with optional Double-DQN targets and a dueling head.

update(): one gradient step on a replay batch with a Huber loss on
    y = r + gamma * (1 - done) * Q_target(s', a*),   a* = argmax_a Q_target(s', a)          (DQN)
                                                     a* = argmax_a Q_online(s', a)          (Double DQN)
The target network is evaluated on the NEXT state s' (the base-paper code evaluated it on s: bug 8) and is a
hard copy of the online network every `target_update_steps` gradient steps. Actions in the batch are indices.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class QNet(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden: list[int], dueling: bool = False):
        super().__init__()
        layers, d = [], state_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.dueling = dueling
        if dueling:
            self.v = nn.Linear(d, 1)
            self.a = nn.Linear(d, n_actions)
        else:
            self.q = nn.Linear(d, n_actions)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        h = self.body(s)
        if self.dueling:
            a = self.a(h)
            return self.v(h) + a - a.mean(dim=1, keepdim=True)
        return self.q(h)


class DQNAgent:
    def __init__(self, state_dim: int, n_actions: int, hidden: list[int], gamma: float, lr: float,
                 double: bool = False, dueling: bool = False, huber_delta: float = 1.0, grad_clip: float = 10.0,
                 target_update_steps: int = 1000, seed: int = 0, device: str = "cpu"):
        torch.manual_seed(seed)
        self.device = torch.device(device)
        self.cfg = dict(state_dim=state_dim, n_actions=n_actions, hidden=list(hidden), gamma=gamma, lr=lr,
                        double=double, dueling=dueling, huber_delta=huber_delta, grad_clip=grad_clip,
                        target_update_steps=target_update_steps, seed=seed)
        self.net = QNet(state_dim, n_actions, hidden, dueling)
        self.target = QNet(state_dim, n_actions, hidden, dueling)
        self.target.load_state_dict(self.net.state_dict())
        self.target.requires_grad_(False)
        self.net.to(self.device)
        self.target.to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma, self.double = float(gamma), bool(double)
        self.loss_fn = nn.HuberLoss(delta=huber_delta)
        self.grad_clip = float(grad_clip)
        self.target_update_steps = int(target_update_steps)
        self.steps = 0

    @torch.no_grad()
    def q(self, S: np.ndarray) -> np.ndarray:
        return self.net(torch.as_tensor(np.asarray(S, np.float32), device=self.device)).cpu().numpy()

    def act(self, S: np.ndarray, eps: float, rng: np.random.Generator) -> list[int]:
        greedy = self.q(S).argmax(axis=1) if len(S) else np.zeros(0, int)
        explore = rng.random(len(S)) < eps
        rand = rng.integers(0, self.cfg["n_actions"], size=len(S))
        return [int(x) for x in np.where(explore, rand, greedy)]

    def update(self, b: dict) -> float:
        dev = self.device
        s = torch.as_tensor(b["s"], device=dev)
        a = torch.as_tensor(b["a"], dtype=torch.int64, device=dev)
        r = torch.as_tensor(b["r"], device=dev)
        s2 = torch.as_tensor(b["s2"], device=dev)
        nd = 1.0 - torch.as_tensor(b["done"], dtype=torch.float32, device=dev)
        q = self.net(s).gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            qt = self.target(s2)
            a2 = self.net(s2).argmax(dim=1) if self.double else qt.argmax(dim=1)
            g = torch.as_tensor(b["disc"], device=dev) if "disc" in b else self.gamma   # per-transition discount
            y = r + g * nd * qt.gather(1, a2[:, None]).squeeze(1)
        loss = self.loss_fn(q, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
        self.opt.step()
        self.steps += 1
        if self.steps % self.target_update_steps == 0:
            self.target.load_state_dict(self.net.state_dict())
        return float(loss)

    def state(self, cpu: bool = False) -> dict:
        f = (lambda sd: {k: v.cpu() for k, v in sd.items()}) if cpu else (lambda sd: sd)
        return {"cfg": self.cfg, "net": f(self.net.state_dict()), "target": f(self.target.state_dict()),
                "opt": self.opt.state_dict(), "steps": self.steps}

    @classmethod
    def from_state(cls, d: dict, device: str = "cpu") -> "DQNAgent":
        c = d["cfg"]
        ag = cls(c["state_dim"], c["n_actions"], c["hidden"], c["gamma"], c["lr"], c["double"], c["dueling"],
                 c["huber_delta"], c["grad_clip"], c["target_update_steps"], c["seed"], device)
        ag.net.load_state_dict(d["net"])
        ag.target.load_state_dict(d["target"])
        if "opt" in d:
            ag.opt.load_state_dict(d["opt"])
        ag.steps = int(d.get("steps", 0))
        return ag


class AgentPolicy:
    """Epsilon-greedy policy around a Q-network (inside rollout workers)."""
    kind = "discrete"

    def __init__(self, net: QNet, eps: float, seed: int):
        self.net, self.eps, self.rng = net, float(eps), np.random.default_rng(seed)
        self.n = net.a.out_features if net.dueling else net.q.out_features

    @torch.no_grad()
    def act(self, S, reqs):
        S = np.asarray(S, np.float32)
        greedy = self.net(torch.from_numpy(S)).argmax(dim=1).numpy() if len(S) else np.zeros(0, int)
        explore = self.rng.random(len(S)) < self.eps
        return [int(x) for x in np.where(explore, self.rng.integers(0, self.n, size=len(S)), greedy)]
