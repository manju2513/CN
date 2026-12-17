"""Joint training of the controller's last rounds (DW controller stage, E2E; ALT later) from the stage-A checkpoint.

A JointTrainRun is the Phase 3 TrainRun (same rounds, training episodes, validation, gradient steps per new
transition, checkpoint / resume) with three changes:
  1. rollouts use the run's CURRENT predictor (spec kind "joint_weights", joint.rollout);
  2. if the predictor trains (E2E), every new transition keeps its scaled predictor inputs for s and s', and each
     gradient step recomputes the predictor's probabilities of the replayed states with gradients, so
         loss = Huber TD loss (Q-network and predictor) + lambda * CE(predictor on labelled rows)
     with the predictor on its own Adam optimiser (lr = lr_ratio x controller lr). Transitions from the stage-A
     buffer have no stored inputs: they keep the probabilities stored at collection time (no gradient);
  3. a frozen predictor (DW controller stage, two-stage reference) runs the unchanged Phase 3 update.
ALT (mcfg method "alt"): one cycle per round. After the round's episodes (collected with the current predictor)
  a. predictor phase: M steps of the decision-weighted loss (joint.dw.weighted_loss: regret-weighted CE + teacher
     KL) on the labelled rows, regrets recomputed with the CURRENT Q-network at the start of the phase; then the
     bias + temperature calibration is refitted on the validation rows;
  b. the probabilities stored in the replay buffer are recomputed with the new predictor for every transition
     whose inputs are stored (rounds after the split; stage-A transitions keep theirs, as in E2E);
  c. controller phase: the reference's N = updates_per_transition x new transitions Phase 3 DQN steps, predictor
     fixed. M = N by default (config alt), so ALT takes as many predictor steps as E2E.
Shield (mcfg "shield"): rollouts run the shielded policy (joint.shield); a run without a stage-A checkpoint
  (norm given) trains from round 0, e.g. the two-stage reference trained with the shield on from the start.
Replay batches are drawn from the run's RNG exactly as in TrainRun; CE batches from a separate RNG.
"""

from __future__ import annotations

import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from controller.evaluate import DeadlineReached, deadline_passed
from controller.train import TrainRun
from joint.data import balanced_class_weights
from joint.features import P
from joint.rollout import predictor_from_spec, run_joint_jobs

RUNTIME_KEYS = ("columns", "classes", "hidden", "dropout", "scaler", "calibration")


def runtime_dict(base: dict, state_dict: dict) -> dict:
    """Predictor file content for joint.runtime.MlpTorchPredictor (and rollout specs)."""
    return {**{k: base[k] for k in RUNTIME_KEYS}, "state_dict": state_dict}


def time_discounted_with_inputs(transitions, gamma: float, ref_s: float, cost: dict) -> list[tuple]:
    """controller.train.time_discounted_transitions, plus each transition's predictor inputs for s and s'
    (Transition.raw of the decision and of the same UE's next decision). -> [(s, a, r, s2, done, disc, f, f2)]."""
    chains: dict = {}
    for t in transitions:
        chains.setdefault(t.agent, []).append(t)
    out = []
    for ch in chains.values():
        ch.sort(key=lambda t: t.t_s)
        for i, t in enumerate(ch):
            r = t.reward + sum(cost.get(l, 0.0) * (1 - gamma ** (dt / ref_s))
                               for l, dt in zip(t.outcomes, t.outcome_dt_s))
            if t.done:
                g, f2 = 0.0, None
            else:
                nxt = ch[i + 1]
                assert np.array_equal(t.next_state, nxt.state), "next state is not the UE's next decision"
                g, f2 = gamma ** ((nxt.t_s - t.t_s) / ref_s), nxt.raw
            out.append((t.state, t.action, r, t.next_state, t.done, g, t.raw, f2))
    return out


class JointTrainRun(TrainRun):
    def __init__(self, acfg: dict, p3, mech: str, out_dir, train_seed: int, base_pred: dict, mcfg: dict,
                 labels=None, log=print, norm: dict | None = None):
        ckf = pathlib.Path(out_dir) / "ckpt.pt"
        if ckf.exists():
            norm = torch.load(ckf, map_location="cpu", weights_only=False)["normalizer"]
        elif norm is None:
            raise FileNotFoundError(f"{ckf}: no stage-A checkpoint and no normaliser given")
        super().__init__(acfg, p3, mech, out_dir, train_seed, norm, log)
        if self.discount != "time":
            raise ValueError("joint training implements the time-discounted DQN (Phase 3 dqn_pred) only")
        self.mcfg, self.base = dict(mcfg), base_pred
        self.method = str(self.mcfg.get("method", ""))
        self.alt = self.method == "alt"
        self.trainable = bool(self.mcfg.get("trainable", False))
        self.keep_feat = self.trainable or self.alt
        self.cal_name = str(p3.predictors.mlp.calibration)
        self.cal = dict(base_pred["calibration"][self.cal_name])
        self.pred = predictor_from_spec(runtime_dict(base_pred, base_pred["state_dict"]), p3)
        self.pred.set_frozen(not self.trainable)
        if self.trainable and self.mcfg.get("unfreeze", "all") == "head":
            self.pred.model.body.requires_grad_(False)
        self.mu = torch.from_numpy(np.asarray(self.norm["mean"][:P], np.float32))
        self.sd = torch.from_numpy(np.asarray(self.norm["std"][:P], np.float32))
        self.pstate = self.out / "predictor_state.pt"
        self.rng_ce = np.random.default_rng(7000 + self.seed)
        if self.keep_feat:
            cap, nf = self.replay.capacity, len(self.pred.scaler.mean)
            dt = np.dtype(self.mcfg.get("feature_dtype", "float16"))
            self.F, self.F2 = np.zeros((cap, nf), dt), np.zeros((cap, nf), dt)
            self.hasf, self.hasf2 = np.zeros(cap, bool), np.zeros(cap, bool)
            lab = labels
            self.Xl = torch.from_numpy(lab.train.X)
            self.yl = torch.from_numpy(lab.train.y)
        if self.trainable:
            params = [p for p in self.pred.model.parameters() if p.requires_grad]
            self.pred_opt = torch.optim.Adam(params, lr=float(self.mcfg["lr_ratio"]) * self.lr)
            self.cw = (torch.from_numpy(balanced_class_weights(lab.train.y, P))
                       if self.mcfg.get("ce_class_weight", "balanced") == "balanced" else None)
        if self.alt:
            self._init_alt(labels)
        if self.pstate.exists():
            d = torch.load(self.pstate, map_location="cpu", weights_only=False)
            if d["round"] != self.round:
                raise RuntimeError(f"{self.name}: predictor state is for round {d['round']}, checkpoint resumes at "
                                   f"{self.round}")
            self.pred.model.load_state_dict(d["state_dict"])
            self.rng_ce.bit_generator.state = d["rng_ce"]
            if d.get("cal") is not None:
                self._set_cal(d["cal"])
            if self.trainable:
                self.pred_opt.load_state_dict(d["opt"])
            if self.alt:
                self.alt_opt.load_state_dict(d["alt_opt"])
            if self.keep_feat:
                z = np.load(self.out / "feat.npz")
                n = int(z["n"])
                self.F[:n], self.F2[:n], self.hasf[:n], self.hasf2[:n] = z["F"], z["F2"], z["hasf"], z["hasf2"]

    # ---------------------------------------------------------------- calibration (ALT refits it)
    def _set_cal(self, cal: dict) -> None:
        self.cal = {"T": float(cal["T"]), "b": None if cal.get("b") is None else [float(x) for x in cal["b"]],
                    **{k: v for k, v in cal.items() if k not in ("T", "b")}}
        self.pred.cal_T.fill_(float(self.cal["T"]))
        self.pred.cal_b.copy_(torch.tensor(self.cal["b"] if self.cal["b"] is not None else [0.0] * P))

    # ---------------------------------------------------------------- rollouts
    def _payload(self) -> dict:
        d = runtime_dict(self.base, {k: v.detach().cpu().numpy().copy()
                                     for k, v in self.pred.model.state_dict().items()})
        d["calibration"] = {**self.base["calibration"], self.cal_name: dict(self.cal)}
        return d

    def _spec(self, eps: float, seed: int, name: str) -> dict:
        s = super()._spec(eps, seed, name)
        s.update(kind="joint_weights", predictor=self._payload())
        if self.mcfg.get("shield"):
            s["shield"] = self.mcfg["shield"]
        return s

    # ---------------------------------------------------------------- ALT
    def _init_alt(self, labels) -> None:
        from joint import features as jf
        from controller.actions import ActionSpace
        from controller.state import Normalizer
        m = self.mcfg
        self.lab = labels
        self.normz = Normalizer.from_dict(self.norm)
        load_value = jf.load_column(self.norm)
        acts = ActionSpace(self.p3, self.mech)
        mc = int(m.get("rows_max_candidates", 0))
        self.other_tr = jf.other_from_rows(labels.train.F, acts, load_value, mc)
        self.other_va = jf.other_from_rows(labels.val.F, acts, load_value, mc)
        self.Xv = torch.from_numpy(labels.val.X)
        self.yv = torch.from_numpy(labels.val.y)
        self.teacher = torch.from_numpy(labels.teacher)
        self.alt_opt = torch.optim.Adam(self.pred.model.parameters(), lr=float(m["lr_ratio"]) * self.lr)

    def _cal_probs(self, X: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.pred(X).exp()

    def alt_predictor_phase(self, n_steps: int) -> dict:
        from joint import features as jf
        from joint.dw import weighted_loss
        from joint.regret import q_regret, regret_weights
        from phase2.calibration import fit
        m, net = self.mcfg, self.agent.net
        net.eval()
        onehot = lambda y: F.one_hot(y, P).float()   # noqa: E731
        s_p = jf.states_from_rows(self._cal_probs(self.Xl), self.other_tr, self.normz)
        reg = q_regret(net, s_p, jf.states_from_rows(onehot(self.yl), self.other_tr, self.normz))
        reg_v = q_regret(net, jf.states_from_rows(self._cal_probs(self.Xv), self.other_va, self.normz),
                         jf.states_from_rows(onehot(self.yv), self.other_va, self.normz))
        mean = float(reg.mean())
        w = torch.from_numpy(regret_weights(reg, float(m["weight_kappa"])).astype(np.float32))
        wv = torch.from_numpy(regret_weights(reg_v, float(m["weight_kappa"]), ref_mean=mean).astype(np.float32))
        model = self.pred.model
        model.requires_grad_(True)
        model.train(True)
        alpha, B = float(m["distill_alpha"]), int(m["batch"])
        losses = []
        for _ in range(int(n_steps)):
            j = torch.from_numpy(self.rng_ce.integers(0, len(self.yl), size=B))
            loss = weighted_loss(model(self.Xl[j]), self.yl[j], w[j], self.teacher[j], alpha)
            self.alt_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(m["grad_clip"]))
            self.alt_opt.step()
            losses.append(float(loss.detach()))
        model.train(False)
        model.requires_grad_(False)
        with torch.no_grad():
            zv = model(self.Xv).numpy()
            vw = float((wv * F.cross_entropy(torch.from_numpy(zv), self.yv, reduction="none")).sum() / wv.sum())
        self._set_cal(fit(str(m["calibration"]), zv, self.lab.val.y).to_dict())
        return {"alt_regret_mean": mean, "alt_regret_pos_frac": float((reg > 0).mean()),
                "alt_pred_steps": int(n_steps), "alt_pred_loss": float(np.mean(losses)) if losses else np.nan,
                "alt_val_wnll": vw, "alt_cal_T": float(self.cal["T"])}

    @torch.no_grad()
    def refresh_replay_probs(self, chunk: int = 20000) -> None:
        """Stored probabilities of transitions with stored inputs <- the current (calibrated) predictor."""
        rp, n = self.replay, self.replay.size
        mu, sd = self.mu.numpy(), self.sd.numpy()
        for S, Fs, has in ((rp.s, self.F, self.hasf[:n]), (rp.s2, self.F2, self.hasf2[:n] & ~rp.done[:n])):
            idx = np.flatnonzero(has)
            for i in range(0, len(idx), chunk):
                b = idx[i:i + chunk]
                p = self.pred(torch.from_numpy(Fs[b].astype(np.float32))).exp().numpy()
                S[b, :P] = (p - mu) / sd

    # ---------------------------------------------------------------- learning
    def _probs_state(self, s: np.ndarray, idx: np.ndarray, mask: np.ndarray, Fs: np.ndarray) -> torch.Tensor:
        st = torch.from_numpy(s)
        if mask.any():
            st = st.clone()
            x = torch.from_numpy(Fs[idx[mask]].astype(np.float32))
            st[torch.from_numpy(mask), :P] = (self.pred(x).exp() - self.mu) / self.sd
        return st

    def joint_update(self, B: int) -> tuple[float, float, float]:
        ag = self.agent
        idx = self.rng.integers(0, self.replay.size, size=B)          # as ReplayBuffer.sample
        rp = self.replay
        done = rp.done[idx]
        s = self._probs_state(rp.s[idx], idx, self.hasf[idx], self.F)
        with torch.no_grad():
            s2 = self._probs_state(rp.s2[idx], idx, self.hasf2[idx] & ~done, self.F2)
        a = torch.from_numpy(rp.a[idx])
        r = torch.from_numpy(rp.r[idx])
        nd = 1.0 - torch.from_numpy(done.astype(np.float32))
        q = ag.net(s).gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            qt = ag.target(s2)
            a2 = ag.net(s2).argmax(dim=1) if ag.double else qt.argmax(dim=1)
            y = r + torch.from_numpy(rp.disc[idx]) * nd * qt.gather(1, a2[:, None]).squeeze(1)
        td = ag.loss_fn(q, y)
        lam = float(self.mcfg.get("lam", 0.0))
        ce = torch.zeros(())
        if lam > 0:
            j = torch.from_numpy(self.rng_ce.integers(0, len(self.yl), size=int(self.mcfg["ce_batch"])))
            ce = F.nll_loss(self.pred(self.Xl[j]), self.yl[j], weight=self.cw)
        loss = td + lam * ce
        ag.opt.zero_grad()
        self.pred_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(ag.net.parameters(), ag.grad_clip)
        gn = float(nn.utils.clip_grad_norm_([p for p in self.pred.model.parameters() if p.requires_grad],
                                            float(self.mcfg["grad_clip"])))
        ag.opt.step()
        self.pred_opt.step()
        ag.steps += 1
        if ag.steps % ag.target_update_steps == 0:
            ag.target.load_state_dict(ag.net.state_dict())
        return float(td.detach()), float(ce.detach()), gn

    def ingest(self, res: list[dict]) -> None:
        if not self.keep_feat:                       # frozen predictor: the Phase 3 update, unchanged
            for r in res:
                for t in r["transitions"]:
                    t.raw = None
            return super().ingest(res)
        d = self.p3.dqn
        n_new = 0
        for r in res:
            for s, a, rew, s2, done, g, f, f2 in time_discounted_with_inputs(
                    r["transitions"], self.gamma, float(self.p3.reward.discount_ref_s),
                    self.p3.reward.outcome_cost.to_dict()):
                i = self.replay.i
                self.replay.add(s, int(a), rew, s2, done, disc=g)
                self.F[i], self.hasf[i] = f, True
                if f2 is None:
                    self.hasf2[i] = False
                else:
                    self.F2[i], self.hasf2[i] = f2, True
                n_new += 1
        if self.alt:
            return self._ingest_alt(res, n_new)
        out = []
        if len(self.replay) >= int(d.learning_starts):
            for _ in range(int(round(n_new * float(d.updates_per_transition)))):
                out.append(self.joint_update(int(d.batch_size)))
        o = np.asarray(out) if out else np.full((1, 3), np.nan)
        self.row = {"round": self.round, "eps": self.eps, "transitions": len(self.replay),
                    "grad_steps": self.agent.steps,
                    "train_cost": float(np.mean([r["total_cost_per_ue_min"] for r in res])),
                    "train_reward_per_decision": float(np.mean([np.mean([t.reward for t in r["transitions"]])
                                                                for r in res if r["transitions"]])),
                    "loss": float(np.nanmean(o[:, 0])), "ce_loss": float(np.nanmean(o[:, 1])),
                    "pred_grad_norm": float(np.nanmean(o[:, 2])),
                    "with_inputs_frac": float(self.hasf[: self.replay.size].mean()), "val_cost": np.nan}

    def _ingest_alt(self, res: list[dict], n_new: int) -> None:
        d = self.p3.dqn
        n_ctrl = int(round(n_new * float(d.updates_per_transition))) if len(self.replay) >= int(d.learning_starts) else 0
        ms = self.mcfg.get("predictor_steps", "match_controller")
        n_pred = n_ctrl if ms == "match_controller" else int(ms)
        info = self.alt_predictor_phase(n_pred) if n_pred > 0 else {}
        if n_pred > 0 and self.mcfg.get("refresh_replay", True):
            self.refresh_replay_probs()
        losses = [self.agent.update(self.replay.sample(int(d.batch_size), self.rng)) for _ in range(n_ctrl)]
        self.row = {"round": self.round, "eps": self.eps, "transitions": len(self.replay),
                    "grad_steps": self.agent.steps,
                    "train_cost": float(np.mean([r["total_cost_per_ue_min"] for r in res])),
                    "train_reward_per_decision": float(np.mean([np.mean([t.reward for t in r["transitions"]])
                                                                for r in res if r["transitions"]])),
                    "loss": float(np.mean(losses)) if losses else np.nan, **info,
                    "with_inputs_frac": float(self.hasf[: self.replay.size].mean()), "val_cost": np.nan}

    def end_round(self, val_res: list[dict]) -> None:
        lr = self._last_res
        self.row["train_rlf_per_ue_min"] = float(np.mean([r["rlf_per_ue_min"] for r in lr]))
        for k in ("too_late_per_ue_min", "wrong_cell_per_ue_min", "ping_pong_per_ue_min", "too_early_per_ue_min"):
            self.row["train_" + k] = float(np.mean([r[k] for r in lr]))
        if lr and "shield_intervention_rate" in lr[0]:
            for k in ("shield_intervention_rate", "shield_late_fired_rate", "shield_early_fired_rate",
                      "shield_fallback_rate"):
                self.row["train_" + k] = float(np.mean([r[k] for r in lr]))
        torch.save({"round": self.round + 1, "state_dict": self.pred.model.state_dict(), "rng_ce": self.rng_ce.bit_generator.state,
                    "opt": self.pred_opt.state_dict() if self.trainable else None,
                    "alt_opt": self.alt_opt.state_dict() if self.alt else None, "cal": dict(self.cal)}, self.pstate)
        if self.keep_feat:
            n = self.replay.size
            np.savez(self.out / "feat.npz", n=n, F=self.F[:n], F2=self.F2[:n], hasf=self.hasf[:n], hasf2=self.hasf2[:n])
        super().end_round(val_res)
        if self.finished:
            torch.save({**self._payload(), "state_dict": {k: v.detach().clone() for k, v in self.pred.model.state_dict().items()},
                        "method": self.mcfg, "base": {k: self.base.get(k) for k in ("method", "seed", "controller_seed")}},
                       self.out / "predictor.pt")


def joint_train_many(runs: list[dict], p3, workers=None, log=print) -> None:
    """controller.train.train_many for JointTrainRun (each run dict: acfg, mech, out_dir, seed, base_pred, mcfg,
    labels, optional norm for a run without stage-A checkpoint). Runs whose final.pt exists are skipped."""
    todo = [r for r in runs if not (pathlib.Path(r["out_dir"]) / "final.pt").exists()]
    active = [JointTrainRun(r["acfg"], r.get("p3") or p3, r["mech"], r["out_dir"], r["seed"], r["base_pred"],
                            r["mcfg"], r.get("labels"), log, r.get("norm")) for r in todo]
    own = {id(r): r.p3.to_dict() for r in active}            # each run's episodes use its own config (M4 cost runs)
    active = [r for r in active if not r.finished]
    while active:
        if deadline_passed():
            raise DeadlineReached("joint_train_many")
        jobs = [[{**j, "p3": own[id(r)]} for j in r.train_jobs()] for r in active]
        res = run_joint_jobs([j for js in jobs for j in js], workers, p3)
        k = 0
        for r, js in zip(active, jobs):
            r._last_res = res[k:k + len(js)]
            r.ingest(r._last_res)
            k += len(js)
        vjobs = [[{**j, "p3": own[id(r)]} for j in r.val_jobs()] for r in active]
        vres = run_joint_jobs([j for js in vjobs for j in js], workers, p3) if any(vjobs) else []
        k = 0
        for r, js in zip(active, vjobs):
            r.end_round(vres[k:k + len(js)])
            k += len(js)
        active = [r for r in active if not r.finished]
