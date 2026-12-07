# hosim — 3GPP handover simulator (Phase 1)

Time-stepped Python simulator for legacy A3 handover, Conditional Handover (CHO, Rel-16)
and L1/L2-Triggered Mobility (LTM, Rel-18) in an ultra-dense small-cell network. It produces
3GPP MRO-labelled handover datasets and a Gymnasium environment for parameter tuning.
The environment API is kept agent-free so it can be re-implemented on ns-3 / 5G-LENA (ns3-ai).

Status: **milestone 1** — deployment, mobility, channel (TR 38.901) and measurements (L1 / L3).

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
scripts/plot_m1_radio.py  milestone-1 figures (results/m1/)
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
```
