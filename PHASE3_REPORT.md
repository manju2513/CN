# Phase 3 report: an RL handover controller with the frozen Phase 2 predictor

**Question.** Can a learned controller that tunes handover parameters per UE, at each handover-relevant event,
beat the standard and adaptive baselines on A3, LTM and CHO? Does it help to give it the Phase 2 failure-type
probabilities as part of its state?

**Setup.** Final simulator `sim_v2` (30 small cells, hex torus, ISD 100/150 m, 3/30/60/120 km/h: 8 scenarios).
The controller makes a decision for a UE at each decision event, and again every 0.5 s while the event is active.
- **A3 / LTM action:** a step of the offset {−2..+2} dB × a TTT step {−1, 0, +1} (15 actions).
- **CHO action:** execution offset × preparation offset × maximum candidates.

**Reward.** The negative Phase 2 outcome cost of the handovers that the decision caused. The cost is credited when
the outcome is known, and the DQN discounts it by elapsed time (γ = 0.9 per 2 s).

**Agents.**
- Double DQN with a dueling head (128-128).
- A neural ε-greedy contextual bandit.

Each agent was trained with and without the predictor probabilities in its state, with 5 training seeds, for 20
rounds of 10 episodes. Every choice is in `config/phase3.yaml` and `ASSUMPTIONS.md`.

**Protocol.** Seed ranges are disjoint: tuning 100000+, training 150000+, normaliser 300000+, validation 400000+,
evaluation 200000+. The evaluation seeds were used only for the final tables.
- **Main tables (M4 full evaluation):** every controller on the same 5 evaluation episodes per scenario. These
  are 40 episodes per mechanism; each agent row averages its 5 training seeds.
- **CI:** 95 % t-interval. Paired comparisons use the per-episode difference.

Deliverables are in `results/phase3/`:
- `m2/`: the baselines;
- `m3/`: training and the 2-seed evaluation;
- `m3_diag/`: why the first DQN stalled;
- `m4/full_eval/`, `m4/studies/`, `m4/runs/`;
- `plots/`.

## Headline numbers (cost per UE-min, lower is better; 40 evaluation episodes)

| Controller | A3 | LTM | CHO |
|---|---|---|---|
| Default 3GPP parameters | 25.73 ± 0.61 | 27.44 ± 0.70 | 20.33 ± 0.66 |
| MRO (rule-based) | 25.00 ± 0.65 | 28.02 ± 0.64 | 21.32 ± 0.68 |
| Predictor + hand rule | 24.62 ± 0.60 | 28.95 ± 0.59 | 21.55 ± 0.67 |
| Huang et al. 2023 (idea; CHO) | | | 20.34 ± 0.65 |
| Base paper, Sun et al. (M2 / retrained with our fixes) | 27.15 / 25.67 | | |
| **DQN + predictor (ours)** | **23.37 ± 0.27** | **22.87 ± 0.26** | **14.60 ± 0.23** |
| DQN, no predictor | 24.09 ± 0.35 | 23.02 ± 0.26 | 14.51 ± 0.28 |
| Oracle static grid, per scenario | 22.80 ± 0.68 | 22.43 ± 0.55 | 15.06 ± 0.51 |
| Bayesian-opt. static, per scenario | 22.78 ± 0.62 | 22.38 ± 0.56 | **12.71 ± 0.52** |

Bandits were evaluated on 2 seeds per scenario in M3. On those seeds they were the worst controllers on every
mechanism (A3 35.9–36.6, LTM 32.9–34.2, CHO 22.3–22.5), so they are left out of the 40-episode tables.

Paired DQN + predictor minus the other controller (negative means the DQN is better), on 40 episodes:

| vs | A3 | LTM | CHO |
|---|---|---|---|
| default | −2.36 ± 0.61 | −4.57 ± 1.05 | −5.73 ± 1.53 |
| MRO | −1.63 ± 0.55 | −5.15 ± 1.16 | −6.72 ± 1.84 |
| predictor rule | −1.25 ± 0.51 | −6.08 ± 1.26 | −6.95 ± 1.68 |
| Huang (CHO) | | | −5.75 ± 1.53 |
| base paper, M2 / fixed | −3.78 ± 1.10 / −2.30 ± 0.77 | | |
| DQN, no predictor | −0.72 ± 0.46 | −0.15 ± 0.11 | +0.09 ± 0.13 |
| oracle static grid | +0.56 ± 0.23 | +0.44 ± 0.19 | −0.46 ± 0.32 |
| Bayesian-opt. static | +0.59 ± 0.23 | +0.50 ± 0.17 | +1.89 ± 0.43 |

![full evaluation](results/phase3/plots/m4_full_eval.png)

### What this says
1. **The DQN beats every adaptive baseline on all three mechanisms**: default, MRO, the predictor rule, Huang
   and the base paper. The margin is 1.3–7 cost/UE-min and every CI excludes 0. The cost drop comes from fewer
   radio link failures, while ping-pongs rise from the default's level (A3: RLF 4.20 → 3.78 /UE-min, ping-pong
   0.44 → 0.70).
2. **It does not beat the best static setting tuned per scenario.** It is 0.4–0.6 worse than the oracle grid
   and Bayesian optimisation on A3 and LTM, and 1.9 worse than Bayesian optimisation on CHO. On CHO it beats the coarser oracle grid
   (−0.46 ± 0.32). This is an unfair-looking comparison in
   the baselines' favour: they know the scenario (speed and ISD) and were tuned on it, while the DQN runs one
   policy for all scenarios. The RL result is not "too good", so leakage was not a concern; the evaluation
   seeds were still checked to be disjoint.
3. **The predictor helps a little on A3 and LTM, not on CHO.**
   - A3: −0.72 ± 0.46 (significant on the full 40 episodes; on 16 episodes in M3 it was not).
   - LTM: −0.15 ± 0.11.
   - CHO: +0.09 ± 0.13.

   The gain is small: the state already has the serving and neighbour RSRP/SINR, their slopes and the speed,
   which the predictor also uses.
4. **One-step credit does not work.** The bandits (γ = 0) and the DQN with γ = 0 are the worst controllers.
   Handover outcomes (ping-pong, too-late) resolve seconds after the decision, often after later decisions.
5. **Speed is where the policy pays off.** On A3 at 30/60/120 km/h, the DQN is 11.7 / 28.6 / 52.9 against the
   default's 14.3 / 31.0 / 57.4. At 3 km/h it is slightly worse (0.34 vs 0.13). Evaluation is greedy, so this is the learned
   policy moving away from settings that are already near-optimal at low speed.

Per-speed tables: `results/phase3/m4/full_eval/summary.md`.

## How the learned controller got here (M3 diagnosis)

The first DQN stopped near default cost (25.0 vs 25.9). `results/phase3/m3_diag/DIAGNOSIS.md` traces why, in
three findings:

- **The action set and state are not the limit.** A scripted policy using the same per-UE action set to steer
  toward the oracle setting reaches 21.8 against the oracle's 21.4.
- **Huber loss with δ = 1 under-weighted failures.** Rewards reach −11.6, the mean reward is −1.43, but the
  Huber-1 estimate is −0.42.
- **Per-decision discounting rewarded delay.** It encouraged postponing handovers so that the failure cost
  fell further into the future.

The fixes adopted for all M3/M4 agents are Huber δ = 10 and elapsed-time discounting (γ per 2 s), with lr 1e-4
for our agents. For a fair comparison, the base-paper agent was retrained with the same loss and discount
fixes and 20 rounds (`base_paper_fix`). It keeps its M2 learning rate of 1e-3. Its cost improved from
27.2 to 25.7, which is about default. Its absolute per-event HOM action and state remain those of the paper's
code.

![learning curves](results/phase3/plots/m3_learning_curves.png)

The learning curves show validation cost on 4 validation episodes, every second round, as the mean over 5
training seeds with 95 % CI bands. The 4 episodes are one per speed at ISD 150 m only
(`training.validation_episodes: 4` takes the first 4 scenarios), so the curves do not cover ISD 100 m. Validation
only draws the curves: the final agent is the one after the last round, not the best-validation one. The DQNs converge in about 6 rounds on A3 and are near final level from the
start on LTM and CHO. The bandits never get below default.

## Studies (M4)

The studies use 3 training seeds each, against 5 for the main agents. Their evaluation uses the first 2
evaluation seeds per scenario (16 episodes) unless stated otherwise. Full tables: `results/phase3/m4/studies/summary.md`.

![study learning curves](results/phase3/plots/m4_study_curves.png)

### Discount factor (A3)
| γ per 2 s | cost | paired: γ = 0.9 minus this |
|---|---|---|
| 0 | 40.77 ± 0.70 | −17.85 ± 5.24 |
| 0.5 | 23.14 ± 0.39 | −0.22 ± 0.28 |
| **0.9 (chosen)** | **22.92 ± 0.42** | |
| 0.99 | 26.32 ± 1.74 | −3.40 ± 3.46 |

- **γ = 0** learns to stop handing over. Its HO rate is 0.025/UE-s against 0.157, and RLFs double, because a
  failure caused by not handing over is never charged to the decision that skipped it.
- **γ = 0.99** (about a 200 s horizon) is unstable. At 120 km/h it averages 67.2 against 53.5, with seeds at
  81.3, 63.5 and 56.7, and its loss is about 10 against 1–3 for the others.
- **γ = 0.5 and 0.9** are not distinguishable. A horizon of a few seconds is what matters.

### Predictor variant (A3): XGBoost vs the differentiable GRU
| predictor in the state | cost | inference, state build per decision |
|---|---|---|
| XGBoost (shipped) | 22.92 ± 0.42 | 13.7 ms |
| GRU, frozen (`models/phase3_torch_predictor`) | 23.08 ± 0.43 | 4.7 ms |

- **Cost:** paired difference −0.16 ± 0.56, so the two predictors are interchangeable for control. The GRU is
  about 3× faster and differentiable, which Phase 4 needs.
- **Inference timing:** measured in M1, single process on the CPU, including the window statistics.
- **Policy time per decision in the evaluation runs** (median, including the state build):
  - DQN with predictor: 6.0–6.7 ms (XGBoost, called in batches);
  - DQN without predictor: 0.8–1.1 ms;
  - static policies: < 0.05 ms.

### Generalisation (A3, all 5 evaluation seeds of the held-out scenarios)
| trained on | tested on | this agent | DQN trained on all | default | Bayesian-opt. |
|---|---|---|---|---|---|
| 3/30/60 km/h | 120 km/h | 63.82 ± 4.36 | 52.86 ± 0.64 | 57.44 ± 1.44 | 52.33 ± 1.25 |
| ISD 150 m | ISD 100 m | 25.12 ± 0.56 | 23.18 ± 0.44 | 25.93 ± 1.00 | 22.41 ± 1.02 |

Each agent's state normaliser is fitted on its training scenarios only; see the note below.

- **Unseen speed: the policy fails.** The agent that never saw 120 km/h is worse than default there
  (+6.38 ± 1.56) and 11.0 worse than the agent trained on all speeds.
  - Two seeds are close to default (56.4 and 55.8). The third collapses (79.3).
  - It hands over too rarely: 0.126 /UE-s against 0.224, with RLFs rising to 11.7 /UE-min.
  - A likely reason, not tested: at 120 km/h the speed input lies far outside the range the network was trained
    on.
- **Unseen density: it degrades gracefully.** It still beats default (−0.81 ± 0.57) but loses 1.9 ± 1.0 against
  the full agent.

**Error found after M4 and fixed.** The first run of this study scaled each feature with a mean and std fitted on
all 8 scenarios, held-out ones included (the normaliser cache key ignored `train_scenarios`). That leak helped:
- unseen speed: 56.7 then, 63.8 now;
- unseen density: 24.7 then, 25.1 now.

The old run is kept in `results/phase3/m4/bug_gen_normalizer/`. A second safeguard was added: evaluation cache
keys now include a hash of the agent's weights, so a retrained agent can never reuse cached episodes.

Both splits say that the training set has to cover the deployment's speed and density range.

### Transfer A3 → LTM
Both transfer agents are on LTM, using the first 2 evaluation seeds per scenario. Their states are normalised
with LTM statistics; see the note below the table.

| controller | cost | RLF /UE-min | ping-pong /UE-min | paired: LTM-trained DQN minus this |
|---|---|---|---|---|
| DQN trained on LTM, 20 rounds (5 seeds) | 22.60 ± 0.24 | 3.90 | 0.74 | |
| A3 DQN, zero-shot (5 seeds) | 30.16 ± 1.23 | 3.75 | 4.30 | −7.56 ± 1.78 |
| A3 DQN + 5 rounds on LTM (3 seeds) | 23.14 ± 0.69 | 4.05 | 0.72 | −0.53 ± 0.64 |
| default | 27.16 ± 0.90 | 4.70 | 0.77 | −4.56 ± 1.77 |
| Bayesian-opt. static | 21.96 ± 0.53 | 3.80 | 0.72 | +0.64 ± 0.37 |

- **Zero-shot does not transfer.** The A3 policy on LTM has fewer RLFs than default, but its ping-pongs rise
  sixfold (4.30 against 0.77 /UE-min). Even at 3 km/h its cost is 11.1 against default's 0.14. A likely reason, not tested: the same offset and TTT steps act
  differently under LTM's L1-measurement-based switching, so settings that suit A3 oscillate on LTM.
- **Fine-tuning recovers almost everything with a quarter of the budget.** Five rounds give 23.1, against 22.6
  for 20 rounds from scratch; the paired difference is within noise. But the from-scratch LTM agent's
  validation cost was already 23–24 by round 2–6 (see the M3 learning curves), so the A3 weights give no clear
  head start: LTM is simply quick to learn.

**Bug found and fixed in M4.** The first transfer run kept the A3 normaliser. The mechanism one-hot features are
constant within A3, so their std is the floor value of 1e-3, and on LTM they became inputs of ±1000. Both transfer
agents failed (zero-shot 33.8, fine-tuned 31.1, starting loss 225). The fix is the setting
`m4.transfer.normalizer: target`: use the target mechanism's statistics. The failed run is kept in
`results/phase3/m4/bug_source_normalizer/`; only the transfer study was rerun.

## Huang et al. 2023 baseline (CHO): why it is almost inactive

We reproduced it from the idea only (TODO-VERIFY against the paper). A recurrent predictor of link failure,
here the frozen Phase 2 GRU's P(TOO_LATE), lowers the CHO execution offset when the failure probability is high.
It steps back toward the configured value otherwise, and never goes above it.

**Measured on tuning seeds, 30 and 120 km/h:**
- P(TOO_LATE) ≥ 0.7 on 2–10 % of CHO decisions.
- The policy changes the offset on 3–15 % of decisions.
- On evaluation it is identical to default on 30 of 40 episodes; its cost is 20.34 against 20.33.

**Why:** it can only *lower* the offset below the default of 2 dB (bounds 0–8 dB). The best static CHO settings
use 4.5–8 dB, so the lever it has points the wrong way for most of the cost. A fairer variant would anchor at the
tuned static setting and adapt around it. It is not run here, because changing a baseline needs the user's OK.
The DQN beats Huang and default by the same margin, 5.7.

## Phase 4 readiness: gradient path check
`tests_phase3/test_phase4_gradients.py` (3 tests, passing) runs the full differentiable path: raw window →
`TorchPredictor.prepare` → GRU → calibrated probabilities → concatenated with the other state features → Q-network
→ TD loss + the predictor's NLL loss.

| Predictor state | What the test checks |
|---|---|
| Frozen (Phase 3) | No gradient reaches it. |
| Unfrozen (`freeze_predictor: false`) | Gradients reach every GRU parameter and are finite and non-zero. Dropout stays off. |
| Either | The predictions are identical. |

So Phase 4 can train the predictor jointly by flipping one config flag.

## Surprises
- **The loss and discounting fixes made the difference, not the architecture.** With per-decision
  discounting, delaying a handover also delayed, and so discounted, the cost of its failure.
- **Per-scenario static tuning is a very strong baseline in this simulator.** The learned policy gets within
  0.5 of it on A3 and LTM without knowing the scenario, but does not pass it.
- **Bayesian optimisation beats the CHO oracle grid by 2.3**, because it searches prep offsets down to −4 dB.
- **The predictor's value in the state is small.** In Phase 2 it beat the snapshot model; here the DQN sees the
  same raw measurements and their trends.

## Limitations
- **PPO / SAC not run.** The continuous action space is built (`actions.continuous`), but the time went to fixing
  the DQN's loss and discounting. A policy-gradient comparison is open.
- **Study seeds.** The studies use 3 training seeds and 16 evaluation episodes, so the γ = 0.5 vs 0.9 and
  XGBoost vs GRU differences are within noise.
- **One policy for all scenarios against per-scenario tuned baselines.** A scenario-conditioned static lookup
  (oracle per speed/ISD) is the realistic upper bound to beat, and the DQN does not.
- **Huang et al.** is reproduced from the idea only (TODO-VERIFY), and its default anchoring limits it, as above.
- **Single simulator.** It has one layout (30 cells, torus) and one channel model (TR 38.901 UMi). No real-network
  traces.
- **Evaluation counts.** Agents are averaged over 5 training seeds × 5 evaluation seeds. The baselines' CIs come
  from 5 episodes per scenario only, so they are wider.

## Reproduce
- **Phase 3 steps:**
  - M2: `python scripts/run_baselines.py`
  - M3: `python scripts/run_phase3.py`
  - M4: `python scripts/run_phase3_m4.py --workers 11`
  - Plots: `python scripts/plot_phase3.py`
- **Machine and time:** a single 12-thread laptop CPU, no GPU. M3 ran from 9 to 12 Dec 2026 with interruptions,
  M4 about 14 h.
  Finished episodes are cached by content hash and training checkpoints every round, so every step resumes after
  an interruption.
- **Tests:** `pytest tests_phase3`.
