# hosim — 3GPP handover simulator (Phase 1)

Time-stepped Python simulator for legacy A3 handover, Conditional Handover (CHO, Rel-16)
and L1/L2-Triggered Mobility (LTM, Rel-18) in an ultra-dense small-cell network. It produces
3GPP MRO-labelled handover datasets and a Gymnasium environment for parameter tuning.
The environment API is kept agent-free so it can be re-implemented on ns-3 / 5G-LENA (ns3-ai).

Status: **milestone 4 (Phase 1 complete)** — radio front end, radio link monitoring (RLF), legacy A3,
CHO and LTM behind one interface, 3GPP MRO labels, KPIs, sanity sweeps (`results/sanity/`),
decision-window dataset generator (`results/m4/` class balance) and the Gymnasium env `hosim/Handover-v0`.

## Setup
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .[dev]
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\plot_m1_radio.py
```

## Layout
```
config/default.yaml   every modelling constant (units in key names; sources inline)
hosim/config.py       YAML load + deep-merge of scenario overrides + validation
hosim/constants.py    physical constants and 3GPP enumerated value sets
hosim/rng.py          named, independent random streams from one seed
hosim/deployment.py   hex / PPP / file layouts, wrap-around distances
hosim/mobility.py     straight line, random waypoint, Manhattan grid
hosim/channel.py      TR 38.901 pathloss + LOS, per-BS shadowing maps, fast fading, SINR
hosim/measurement.py  L1 averaging, TS 38.331 L3 filter
hosim/radio.py        steps mobility + channel + measurements together
hosim/rlf.py          RLM: Qout/Qin, N310/N311, T310
hosim/procedures/     base.py (shared interface, set_params, RRC delivery), a3.py (legacy A3),
                      candidates.py (CHO/LTM candidate prep/release), cho.py, ltm.py
hosim/simulator.py    main loop: execution / HOF, re-establishment, RLM, mechanism, KPIs
hosim/logger.py       event log, measurement history, decision-window recorder
hosim/tuning.py       tunable parameters and ranges (env actions, dataset randomisation)
hosim/dataset.py      one episode -> npz shard + index rows
hosim/env.py          Gymnasium env (registered as hosim/Handover-v0)
hosim/labeling.py     MRO labels per attempt + RLF classification (pure functions)
hosim/metrics.py      KPIs overall and per speed class
hosim/experiment.py   parallel runs for sweeps
scripts/plot_m1_radio.py   milestone-1 figures (results/m1/)
scripts/sweep_params.py    A3 TTT / offset sweep at 3/30/60/120 km/h (results/sanity/)
scripts/shadowing_check.py shadowing off vs common map (old bug) vs per-BS maps
scripts/ablation_m2.py     which factor drives RLFs (results/m2/)
scripts/compare_mechanisms.py  A3 vs CHO vs LTM per speed (results/sanity/mechanisms.png)
scripts/generate_dataset.py    labelled dataset + class-balance report
examples/random_agent.py       random actions, env API only
examples/fixed_baseline.py     fixed parameters, env API only
ASSUMPTIONS.md        every modelling choice with its source
```

## Using it
```python
from hosim.config import load_config
from hosim.radio import RadioScene

cfg = load_config(overrides={"mobility": {"n_ues": 10}, "channel": {"fast_fading": {"enabled": False}}})
scene = RadioScene(cfg)
for _ in range(scene.n_steps):
    sample = scene.step()               # sample.rsrp_dBm, sample.sinr_dB: (UEs, cells)
    l3 = scene.meas.l3_dBm              # L3-filtered RSRP (UEs, cells)

from hosim.simulator import Simulator
sim = Simulator(load_config())
sim.mechanism.set_params(a3_offset_dB=3.0, time_to_trigger_ms=256)   # global; cells=[...] for per-cell
sim.run(60.0)
events, attempts, rlfs, kpis = sim.results()   # attempts.label: SUCCESS / TOO_LATE / TOO_EARLY / ...
```

### Dataset
```powershell
.\.venv\Scripts\python.exe scripts\generate_dataset.py                 # config `dataset`: 4 episodes x 3 mechanisms x 60 s
.\.venv\Scripts\python.exe scripts\generate_dataset.py --randomize --out results\dataset_randomized
```
```python
import pandas as pd
from hosim.dataset import load_shard
idx = pd.read_csv("results/dataset/index.csv")          # one row per decision point; label, trajectory_id, params
z = load_shard("results/dataset", idx.shard[0])          # windows (N, 200, 5, 3): [L1 RSRP, L3 RSRP, SINR]
w = z["windows"][idx.row_in_shard[0]]                    # cells: z["cells"], column 0 = serving
```

### Environment
```python
import gymnasium as gym, hosim.env
env = gym.make("hosim/Handover-v0", mechanism="cho",
               overrides={"env": {"action_type": "continuous"}, "handover": {"parameter_scope": "per_cell"}})
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
info["attempt_outcomes"]    # attempts whose MRO label became known in this interval
```
