"""Training loop for value-based agents, with per-round checkpoints and resume.

An agent config (dict) names its components:
  state       "main" (controller.state.StateBuilder) | "base_paper" (baselines.base_paper.BasePaperStateBuilder)
  actions     "main" (changes, controller.actions.ActionSpace) | "base_paper" (absolute HOM x TTT)
  use_predictor, predictor ("xgb" | "torch"), algo ("dqn"), double, dueling, hidden, gamma
  train_scenarios (optional list of scenario names; default all)
  init_from (optional final.pt to start from, keeping its normaliser; see transfer_normalizer), eps_round_offset (epsilon schedule shift)

Loop (one round = `training.episodes_per_round` episodes run in parallel worker processes with the current
network and epsilon; each episode on a training scenario drawn with a seeded RNG):
  1. workers return the episode's finalised transitions (delayed credit) -> replay buffer (action indices)
  2. updates_per_transition x (new transitions) gradient steps, once the buffer holds learning_starts
  3. every validate_every rounds: greedy episodes on validation seeds -> learning curve
  4. checkpoint: agent (+ optimiser, target), replay buffer, curve, RNG state, round -> resumable
Gradient steps are interleaved with data collection round by round (not once per episode, base-paper bug 2);
within a round the actors run a fixed policy snapshot, which DQN's off-policy updates allow.

Seeds: training episode k of training seed j uses seeds.train_base + 50000 + 10000 * j + k (disjoint from the
tuning seeds train_base + 1000 * scenario + e < 50000 and from evaluation / validation / normaliser seeds).
"""

from __future__ import annotations

import json
import pathlib
import time

import numpy as np
import pandas as pd
import torch

from controller.actions import ActionSpace
from controller.agents import AgentPolicy, DQNAgent, QNet
from controller.config import load_phase3_config
from controller.evaluate import DeadlineReached, deadline_passed, run_jobs, scenarios
from controller.replay import ReplayBuffer
from controller.simpath import ROOT
from controller.state import Normalizer, StateBuilder
from hosim.config import Cfg

TRAIN_OFFSET, SEED_STRIDE = 50000, 10000


# ------------------------------------------------------------------ components
def make_components(acfg: dict, p3, mech: str, with_predictor: bool = True):
    """-> (actions, builder) for an agent config (builder without fitted normaliser)."""
    from controller.predictors import load_predictor
    from hosim.config import deep_merge
    pp3 = Cfg(deep_merge(p3.to_dict(), {"state": {"predictor": acfg.get("predictor", "xgb"),
                                                  "use_predictor": bool(acfg.get("use_predictor", True))}}))
    pred = load_predictor(pp3) if (with_predictor and acfg.get("use_predictor", True)) else None
    if acfg.get("actions", "main") == "base_paper":
        from baselines.base_paper import AbsoluteActions
        actions = AbsoluteActions(p3, mech)
    else:
        actions = ActionSpace(p3, mech)
    if acfg.get("state", "main") == "base_paper":
        from baselines.base_paper import BasePaperStateBuilder
        builder = BasePaperStateBuilder(pp3, pred, bool(acfg.get("use_predictor", True)))
    else:
        builder = StateBuilder(pp3, actions, pred, shape_only=not with_predictor)
    return actions, builder


def normalizer_scenarios(acfg: dict, p3) -> list[dict]:
    """The scenarios a run trains on (acfg train_scenarios; default all): the normaliser is fitted on these only."""
    allsc = scenarios(p3)
    keep = acfg.get("train_scenarios")
    return allsc if not keep else [s for s in allsc if s["name"] in keep]


def normalizer_key(acfg: dict, mech: str, p3=None) -> str:
    pred = acfg.get("predictor", "xgb") if acfg.get("use_predictor", True) else "nopred"
    key = f"{acfg.get('state', 'main')}_{acfg.get('actions', 'main')}_{mech}_{pred}"
    if p3 is not None:     # a training subset gets its own normaliser (all scenarios: the original key)
        sc = [s["name"] for s in normalizer_scenarios(acfg, p3)]
        if len(sc) < len(scenarios(p3)):
            key += "_sc-" + "-".join(sorted(sc))
    return key


def _norm_job(job: dict) -> np.ndarray:
    from controller.rollout import FixedPolicy, RandomPolicy, run_episode
    p3 = Cfg(job["p3"])
    torch.set_num_threads(int(p3.compute.torch_threads))
    actions, builder = make_components(job["acfg"], p3, job["mech"])
    pol = FixedPolicy(actions) if job["policy"] == "fixed" else RandomPolicy(actions, job["seed"] + 7)
    sc = job["scenario"]
    res = run_episode(p3, pol, builder, actions, job["seed"], job["mech"], job.get("mode", "per_ue_event"),
                      sc["speed_kmh"], sc["isd_m"], normalise=False)
    return np.stack([t.state for t in res["transitions"]]) if res["transitions"] else np.zeros((0, builder.dim))


def get_normalizer(acfg: dict, p3, mech: str, workers=None) -> dict:
    """Fit once on training-side episodes (seeds.normalizer_base + e; fixed / random policy alternating,
    the run's training scenarios in turn), cache in results/phase3/normalizers/<key>.json."""
    path = ROOT / p3.output_dir / "normalizers" / f"{normalizer_key(acfg, mech, p3)}.json"
    if path.exists():
        return json.loads(path.read_text())
    from concurrent.futures import ProcessPoolExecutor
    scen = normalizer_scenarios(acfg, p3)
    n = max(int(p3.state.normalizer.fit_episodes), len(scen))
    jobs = [{"acfg": acfg, "mech": mech, "policy": "fixed" if e % 2 == 0 else "random",
             "seed": int(p3.seeds.normalizer_base) + e, "scenario": scen[e % len(scen)], "p3": p3.to_dict(),
             "mode": acfg.get("mode", "per_ue_event")} for e in range(n)]
    with ProcessPoolExecutor(max_workers=workers or min(len(jobs), 11)) as ex:
        X = np.concatenate(list(ex.map(_norm_job, jobs)))
    d = {**Normalizer(float(p3.state.normalizer.std_floor)).fit(X).to_dict(), "n_states": int(len(X)),
         "seeds": [j["seed"] for j in jobs], "key": normalizer_key(acfg, mech, p3)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d))
    return d


def build_agent_policy(spec: dict, p3, mech: str):
    """Worker side: spec {"kind": "agent_weights", "acfg", "agent_cfg", "weights", "normalizer", "eps", "seed"}."""
    actions, builder = make_components(spec["acfg"], p3, mech)
    builder.norm = Normalizer.from_dict(spec["normalizer"])
    c = spec["agent_cfg"]
    net = QNet(c["state_dim"], c["n_actions"], c["hidden"], c["dueling"])
    net.load_state_dict({k: torch.as_tensor(v) for k, v in spec["weights"].items()})
    net.eval()
    return AgentPolicy(net, spec["eps"], spec["seed"]), builder, actions


def transfer_normalizer(acfg: dict, source_norm: dict, p3, mech: str, workers=None) -> dict:
    """Normaliser for a policy run on (or fine-tuned on) another mechanism than it was trained on.
    m4.transfer.normalizer 'target' (default): the target mechanism's training-side statistics, because the
    mechanism one-hot is constant within one mechanism (std floor), so the source statistics map the target's
    one-hot to about +-1/std_floor. 'source': keep the source statistics (the first M4 run)."""
    mode = str(p3.to_dict().get("m4", {}).get("transfer", {}).get("normalizer", "target"))
    return get_normalizer(acfg, p3, mech, workers) if mode == "target" else source_norm


def load_agent_policy(path, p3, mech: str | None = None):
    """mech: the mechanism to run on (default: the one trained on; another one = zero-shot transfer)."""
    d = torch.load(ROOT / path, map_location="cpu", weights_only=False)
    spec = {"acfg": d["acfg"], "agent_cfg": d["agent"]["cfg"], "normalizer": d["normalizer"], "eps": 0.0, "seed": 0,
            "weights": {k: v.numpy() for k, v in d["agent"]["net"].items()}}
    if mech and mech != d["mech"]:
        spec["normalizer"] = transfer_normalizer(d["acfg"], d["normalizer"], p3, mech)
    pol, builder, _ = build_agent_policy(spec, p3, mech or d["mech"])
    return pol, builder


# ------------------------------------------------------------------ training
def learner_device(p3) -> str:
    """compute.learner_device: cpu | cuda | auto (cuda if available). Rollout workers always use the CPU.
    Gradient steps on a GPU are not bit-identical to CPU ones (the networks are small; the GPU mainly helps
    when large batches / networks are used)."""
    d = str(p3.compute.get("learner_device", "cpu"))
    if d == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return d


def _weights(agent) -> dict:
    return {k: v.detach().cpu().numpy().copy() for k, v in agent.net.state_dict().items()}


def n_step_transitions(transitions, n: int, gamma: float) -> list[tuple]:
    """n-step returns over each agent's chain of decisions within ONE episode:
        R_i = sum_{k<n} gamma^k r_{i+k},  bootstrap state = next state of decision i+n-1 (discount gamma^n),
    truncated at the agent's last decision (done). n = 1 returns the transitions unchanged.
    -> [(state, action, R, next_state or None, done)]."""
    if n <= 1:
        return [(t.state, t.action, t.reward, t.next_state, t.done) for t in transitions]
    chains: dict = {}
    for t in transitions:
        chains.setdefault(t.agent, []).append(t)
    out = []
    for ch in chains.values():
        ch.sort(key=lambda t: t.t_s)
        for i, t in enumerate(ch):
            seg = ch[i:i + n]
            R = sum(gamma ** k * u.reward for k, u in enumerate(seg))
            last = seg[-1]
            done = last.done or len(seg) < n
            out.append((t.state, t.action, R, None if done else last.next_state, done))
    return out


def time_discounted_transitions(transitions, gamma: float, ref_s: float, cost: dict) -> list[tuple]:
    """Elapsed-time (semi-Markov) discounting: gamma is the discount per `ref_s` seconds, so the return does not
    depend on how many decisions a stretch of time is cut into. Each outcome cost is discounted to the time of
    the event that fixed it, the next value by the time to the UE's next decision; the (small) counter
    penalties are left at the decision time. One episode -> [(state, action, reward, next_state, done, discount)]."""
    chains: dict = {}
    for t in transitions:
        chains.setdefault(t.agent, []).append(t)
    out = []
    for ch in chains.values():
        ch.sort(key=lambda t: t.t_s)
        for i, t in enumerate(ch):
            r = t.reward + sum(cost.get(l, 0.0) * (1 - gamma ** (dt / ref_s))
                               for l, dt in zip(t.outcomes, t.outcome_dt_s))
            g = 0.0 if t.done else gamma ** ((ch[i + 1].t_s - t.t_s) / ref_s)
            out.append((t.state, t.action, r, t.next_state, t.done, g))
    return out


def _eps(p3, rnd: int) -> float:
    d = p3.dqn
    f = min(1.0, rnd / max(int(d.eps_decay_rounds), 1))
    return float(d.eps_start) + f * (float(d.eps_end) - float(d.eps_start))


class TrainRun:
    """One training run (agent config x mechanism x training seed): state, checkpoint and resume."""

    def __init__(self, acfg: dict, p3, mech: str, out_dir, train_seed: int, norm: dict, log=print):
        self.acfg, self.p3, self.mech, self.seed, self.norm, self.log = acfg, p3, mech, int(train_seed), norm, log
        self.out = pathlib.Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        actions, builder = make_components(acfg, p3, mech, with_predictor=False)
        d, tr = p3.dqn, p3.training
        algo = acfg.get("algo", "dqn")
        if algo not in ("dqn", "bandit"):
            raise ValueError(f"unknown algo {algo}")
        # contextual bandit (neural epsilon-greedy): Q(s, a) regresses the decision's own credited reward,
        # i.e. a one-step value (gamma = 0, no bootstrapping, so no target network / double / dueling needed)
        gamma = 0.0 if algo == "bandit" else float(acfg.get("gamma", p3.reward.gamma))
        self.gamma = gamma
        self.n_step = 1 if algo == "bandit" else int(acfg.get("n_step", d.get("n_step", 1)))
        self.lr = float(acfg.get("lr", d.lr))
        self.discount = "decision" if algo == "bandit" else acfg.get("discount", "decision")
        if self.discount not in ("decision", "time") or (self.discount == "time" and self.n_step != 1):
            raise ValueError("discount must be decision | time (time needs n_step 1)")
        self.scen = [s for s in scenarios(p3)
                     if s["name"] in acfg.get("train_scenarios", [s["name"] for s in scenarios(p3)])]
        self.n_rounds, self.n_ep = int(acfg.get("rounds", tr.rounds)), int(tr.episodes_per_round)
        self.ckpt = self.out / "ckpt.pt"
        if self.ckpt.exists():
            c = torch.load(self.ckpt, map_location="cpu", weights_only=False)
            self.agent = DQNAgent.from_state(c["agent"], device=learner_device(p3))
            self.replay = ReplayBuffer.load(self.out / "replay")
            self.curve, self.round = c["curve"], c["round"] + 1
            self.rng = np.random.default_rng()
            self.rng.bit_generator.state = c["rng"]
            log(f"resumed {self.name} at round {self.round}")
        else:
            # with n-step returns the bootstrap term is discounted by gamma^n
            self.agent = DQNAgent(builder.dim, actions.n, list(acfg.get("hidden", [128, 128])),
                                  gamma ** self.n_step, self.lr,
                                  bool(acfg.get("double", True)) and algo == "dqn",
                                  bool(acfg.get("dueling", True)) and algo == "dqn", float(acfg.get("huber_delta", d.huber_delta)),
                                  float(d.grad_clip), int(acfg.get("target_update_steps", d.target_update_steps)),
                                  seed=self.seed,
                                  device=learner_device(p3))
            if self.acfg.get("init_from"):       # fine-tuning: start from another run's final weights
                w = torch.load(ROOT / self.acfg["init_from"], map_location="cpu", weights_only=False)["agent"]
                self.agent.net.load_state_dict(w["net"])
                self.agent.target.load_state_dict(w["target"])
            self.replay = ReplayBuffer(int(d.replay_capacity), builder.dim)
            self.curve, self.round, self.rng = [], 0, np.random.default_rng(1000 + self.seed)
        self.start = self.round

    @property
    def name(self) -> str:
        return "/".join(self.out.parts[-3:])

    @property
    def finished(self) -> bool:
        return self.round >= self.n_rounds

    def _spec(self, eps: float, seed: int, name: str) -> dict:
        return {"name": name, "kind": "agent_weights", "acfg": self.acfg, "agent_cfg": self.agent.cfg,
                "weights": _weights(self.agent), "normalizer": self.norm, "eps": eps, "seed": seed,
                "mode": self.acfg.get("mode", "per_ue_event")}

    def train_jobs(self) -> list[dict]:
        rnd, p3 = self.round, self.p3
        self.t0, self.eps = time.time(), _eps(p3, rnd + int(self.acfg.get("eps_round_offset", 0)))
        jobs = []
        for e in range(self.n_ep):
            sc = self.scen[int(self.rng.integers(len(self.scen)))]
            seed = int(p3.seeds.train_base) + TRAIN_OFFSET + SEED_STRIDE * self.seed + rnd * self.n_ep + e
            jobs.append({"mech": self.mech, "scenario": sc, "seed": seed, "keep_transitions": True,
                         "spec": self._spec(self.eps, seed, "train")})
        return jobs

    def ingest(self, res: list[dict]) -> None:
        d = self.p3.dqn
        n_new = 0
        for r in res:
            if self.discount == "time":
                smp = time_discounted_transitions(r["transitions"], self.gamma, float(self.p3.reward.discount_ref_s),
                                                  self.p3.reward.outcome_cost.to_dict())
            else:
                smp = [x + (None,) for x in n_step_transitions(r["transitions"], self.n_step, self.gamma)]
            for s, a, rew, s2, done, g in smp:
                self.replay.add(s, int(a), rew, s2, done, disc=g)
                n_new += 1
        losses = []
        if len(self.replay) >= int(d.learning_starts):
            for _ in range(int(round(n_new * float(d.updates_per_transition)))):
                losses.append(self.agent.update(self.replay.sample(int(d.batch_size), self.rng)))
        self.row = {"round": self.round, "eps": self.eps, "transitions": len(self.replay),
                    "grad_steps": self.agent.steps,
                    "train_cost": float(np.mean([r["total_cost_per_ue_min"] for r in res])),
                    "train_reward_per_decision": float(np.mean([np.mean([t.reward for t in r["transitions"]])
                                                                for r in res if r["transitions"]])),
                    "loss": float(np.mean(losses)) if losses else np.nan, "val_cost": np.nan}

    def val_jobs(self) -> list[dict]:
        tr = self.p3.training
        if not ((self.round + 1) % int(tr.validate_every) == 0 or self.round == self.n_rounds - 1):
            return []
        return [{"mech": self.mech, "scenario": self.scen[k % len(self.scen)],
                 "seed": int(self.p3.seeds.validation_base) + 1000 * self.scen[k % len(self.scen)]["index"] + k,
                 "spec": self._spec(0.0, 0, "val")} for k in range(int(tr.validation_episodes))]

    def end_round(self, val_res: list[dict]) -> None:
        row = self.row
        if val_res:
            row["val_cost"] = float(np.mean([r["total_cost_per_ue_min"] for r in val_res]))
        row["wall_s"] = time.time() - self.t0
        self.curve.append(row)
        eta = np.mean([c["wall_s"] for c in self.curve[self.start:]]) * (self.n_rounds - self.round - 1) / 60
        self.log(f"{self.name} round {self.round + 1}/{self.n_rounds} (ETA {eta:.0f} min): "
                 + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
        self.replay.save(self.out / "replay")
        torch.save({"agent": self.agent.state(cpu=True), "round": self.round, "curve": self.curve,
                    "rng": self.rng.bit_generator.state, "acfg": self.acfg, "mech": self.mech,
                    "normalizer": self.norm}, self.ckpt)
        self.round += 1
        if self.finished:
            torch.save({"agent": {k: v for k, v in self.agent.state(cpu=True).items() if k != "opt"},
                        "acfg": self.acfg, "mech": self.mech, "normalizer": self.norm, "curve": self.curve},
                       self.out / "final.pt")
            pd.DataFrame(self.curve).to_csv(self.out / "curve.csv", index=False)


def train_many(runs: list[dict], p3, workers=None, log=print) -> None:
    """Train several runs side by side: each round, the episodes of every unfinished run go to ONE worker
    pool (all cores busy even when a single run's round has fewer episodes than workers). Each run's data,
    seeds, updates and checkpoints are exactly those it would have alone. runs: dicts with acfg, mech,
    out_dir, seed. Runs whose final.pt exists are skipped."""
    todo = [r for r in runs if not (pathlib.Path(r["out_dir"]) / "final.pt").exists()]
    def norm(r):    # fine-tuning keeps the normaliser of the run it starts from (target's if another mechanism)
        if r["acfg"].get("init_from"):
            src = torch.load(ROOT / r["acfg"]["init_from"], map_location="cpu", weights_only=False)
            if src["mech"] != r["mech"]:
                return transfer_normalizer(r["acfg"], src["normalizer"], p3, r["mech"], workers)
            return src["normalizer"]
        return get_normalizer(r["acfg"], p3, r["mech"], workers)
    active = [TrainRun(r["acfg"], p3, r["mech"], r["out_dir"], r["seed"], norm(r), log) for r in todo]
    active = [r for r in active if not r.finished]
    while active:
        if deadline_passed():
            raise DeadlineReached("train_many")
        jobs = [r.train_jobs() for r in active]
        res = run_jobs([j for js in jobs for j in js], workers, p3)
        k = 0
        for r, js in zip(active, jobs):
            r.ingest(res[k:k + len(js)])
            k += len(js)
        vjobs = [r.val_jobs() for r in active]
        vres = run_jobs([j for js in vjobs for j in js], workers, p3) if any(vjobs) else []
        k = 0
        for r, js in zip(active, vjobs):
            r.end_round(vres[k:k + len(js)])
            k += len(js)
        active = [r for r in active if not r.finished]


def train(acfg: dict, p3, mech: str, out_dir: pathlib.Path, train_seed: int, workers=None, log=print) -> pd.DataFrame:
    """Single run (see train_many)."""
    train_many([{"acfg": acfg, "mech": mech, "out_dir": out_dir, "seed": train_seed}], p3, workers, log)
    return pd.read_csv(pathlib.Path(out_dir) / "curve.csv")
