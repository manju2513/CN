# hosim — 3GPP handover simulator (Phases 1–2)

Time-stepped Python simulator for legacy A3 handover, Conditional Handover (CHO, Rel-16)
and L1/L2-Triggered Mobility (LTM, Rel-18) in an ultra-dense small-cell network. It produces
3GPP MRO-labelled handover datasets and a Gymnasium environment for parameter tuning.
The environment API is kept agent-free so it can be re-implemented on ns-3 / 5G-LENA (ns3-ai).

Status: **milestone 4 (Phase 1 complete)** — radio front end, radio link monitoring (RLF), legacy A3,
CHO and LTM behind one interface, 3GPP MRO labels, KPIs, sanity sweeps (`results/sanity/`),
decision-window dataset generator (`results/m4/` class balance) and the Gymnasium env `hosim/Handover-v0`.

**Phase 2 (complete): handover failure-type predictor.** Results in [PHASE2_REPORT.md](PHASE2_REPORT.md).
The final run is **v2**, on the corrected simulator in `sim_v2/` (`config/phase2_v2.yaml`,
`results/phase2_v2/`); v1 (`config/phase2.yaml`, `results/phase2/`) is kept as a robustness check. The
shipped predictor is `models/phase2_predictor` (v2; `models/phase2_predictor_v1` is the v1 model):
```python
from predictor import load
p = load("models/phase2_predictor")
proba = p.predict_proba(windows, context)   # calibrated class probabilities
label = p.decide(proba)                     # cost-optimal class; do not use proba.argmax()
```

## Setup
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt   # pinned versions (pip freeze), includes -e .
# or, unpinned: .\.venv\Scripts\python.exe -m pip install -e .[dev,ml]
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
phase2/               Phase 2 data loading, features, splits, metrics, calibration, models
predictor/            stand-alone Phase 2 predictor (load / predict_proba / decide)
scripts/phase2_*.py   Phase 2 pipeline (M1 inspect … M4 report, export, env bootstrap)
sim_v2/               corrected Phase 1 simulator used for the final Phase 2 data (SIM_V2_CHANGES.md)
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

## Reproducing the paper

The journal results are Phase 5 (`PHASE5_REPORT.md`, `results/phase5/`, `paper/`). Everything runs on one CPU-only
PC; the numbers in the paper came from an AMD Ryzen 5 5625U (6 cores, 12 threads), Windows 11, Python 3.12.10.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt     # pinned (pip freeze); torch CPU build
```
Then, in Git Bash (or any POSIX shell) from this folder:
```bash
./reproduce.sh quick   # ~13 min: tests, an M1 smoke run on non-test seeds, all paper numbers, tables and figures
                       #   regenerated from the committed result files (PDFs built if latexmk is installed),
                       #   and 24 sampled final-test episodes re-simulated
                       #   from scratch and compared KPI by KPI with results/phase5/m1/episodes.csv
./reproduce.sh full    # ~50 h (+ ~1 h M3): every Phase 5 step from the frozen models (see the script)
```
`WORKERS=<n>` sets the process count (default 11). Results are bit-identical across runs on the same machine:
every episode is seeded (`config/phase5.yaml` seed blocks; final-test seeds are disjoint from every development
seed, `results/phase5/m0/seed_check.md`), and each result file records the git commit, config and seeds.

| Paper item | Script | Inputs |
|---|---|---|
| Table main, Figs. main cost / heat map / cost breakdown / hypotheses | `paper/tables/make_tables.py`, `paper/figures/fig_{main_cost,gain_heatmap,cost_breakdown,hypotheses}.py` | `results/phase5/m1/` |
| Table sensitivity, legacy; Fig. sensitivity | `make_tables.py`, `fig_sensitivity.py` | `results/phase5/m2/` |
| Table real data; Fig. real transfer | `make_tables.py`, `fig_real_transfer.py` | `results/phase5/m3/` |
| Table complexity; Fig. failure cases | `make_tables.py`, `fig_failure_cases.py` | `results/phase5/m4/` |
| Table joint-training variants; Fig. learning curves | `paper/tables/make_paper_tables.py`, `fig_learning_curves.py` | `results/phase4/` (development data) |
| Table base-paper reproduction | `make_paper_tables.py` | `results/phase2/reference_sun2025/` |
| Tables parameters and calibration | `paper/tables/make_param_table.py` | `config/`, `sim_v2/results_v2/VALIDATION_REPORT.md` |
| Every number in the text | `paper/make_numbers.py` -> `paper/numbers.tex` | the result files above |
| Paper and supplementary PDFs, checks | `paper/tools/check_all.sh` (latexmk, e.g. MiKTeX) | `paper/main.tex`, `paper/supplementary.tex` |

The hypotheses, sensitivity, real-data and complexity tables are printed in the supplementary material
(`paper/supplementary.pdf`, Tables S1-S4); the paper refers to them there.

Re-training the frozen models (Phase 2 predictor, Phase 3 DQN agents and BO/MRO baselines, Phase 4 joint DW
agents) is not part of `reproduce.sh`: it took hundreds of hours of computing on this PC (training column of the complexity table) and is described in `PHASE2_REPORT.md` to
`PHASE4_REPORT.md`. `results/phase5/manifest.json` lists every frozen file with its SHA-256 and the commit that
produced it; `scripts/phase5_freeze.py` checks them.

### Data availability

- **Simulated data.** All simulated data are generated by the code in this repository from the seeds in
  `config/phase5.yaml` and `results/phase5/manifest.json`. Per-episode results of every final-test, sensitivity and
  legacy episode are in `results/phase5/m1/episodes.csv` and `results/phase5/m2/*_episodes.csv`.
- **Real data.** M3 uses the public NUWiNS handover dataset (Zenodo, DOI 10.5281/zenodo.23677824, CC BY 4.0),
  file `trip2_2023_all_df.tar.gz`. `scripts/fetch_nuwins.py` downloads it, checks the pinned SHA-256 and extracts it
  safely. The pickle inside is read only through the restricted unpickler `phase5/safe_pickle.py`. The raw and
  extracted data are not redistributed here. The derived per-handover labels and features
  (`results/phase5/m3/real_*`) are, under the same licence, with attribution.
- **Base-paper data.** Sun et al. released only part of their simulated data (`THA.csv` in their code
  repository); the reproduction in the paper's appendix uses that partial release. Their full dataset was not
  public when this work was done. The IIT Madras real-network dataset (arXiv 2605.12453) was not public either
  (`results/phase5/m3/AVAILABILITY.md`).

### Archive layout (Zenodo)

One versioned archive, tagged with the commit of the paper's results:

```
hosim-<tag>.zip              source tree at the tag (git archive): code, config/, tests, paper/, reproduce.sh,
                             requirements.txt, README, reports, ASSUMPTIONS.md
hosim-frozen-models-<tag>.zip    the 81 frozen files of results/phase5/manifest.json (~18 MB: agents, predictors,
                             BO/MRO choices, shield thresholds), same relative paths, plus manifest.json
hosim-results-phase5-<tag>.zip   results/phase5/ without caches (~180 MB): per-episode CSVs, statistics, M3 derived
                             tables, M4 traces
SHA256SUMS.txt               SHA-256 of the three zips
```
Unzipping all three into one folder gives a tree on which `./reproduce.sh quick` and `full` run as described.
Training curves and checkpoints of Phases 3 and 4 (about 13 GB with replay buffers) are not archived; the frozen
final models are.
