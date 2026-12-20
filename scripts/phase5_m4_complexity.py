"""Phase 5 M4: complexity of the frozen methods.

Per method and mechanism:
  params / FLOPs per decision  from the frozen state dicts (Q-network + predictor; FLOPs = 2 * in * out per Linear,
                               feature building excluded)
  model size                   float32 bytes of the parameters, and the on-disk size of the inference files
  latency                      (a) network forward, batch 1, microbenchmark: mean and p99 over N calls
                               (b) end-to-end policy time per decision from the M1 final-test episodes (feature
                                   building + networks + shield): mean, and p99 over episodes of the episode mean
  memory                       peak working set of this process while running the microbenchmark (Windows API)
  training time                sum of the per-round wall times in the training curves (5 seeds: mean, min, max);
                               BO: tuning episodes per scenario x the mean M1 BO episode time
Output: results/phase5/m4/complexity.csv and complexity.md (machine, versions, commit).
"""

from __future__ import annotations

import ctypes
import json
import pathlib
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from controller.agents import QNet  # noqa: E402
from joint.predictor import MLPPredictor  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "config/phase5_m4.yaml"))["complexity"]


def peak_working_set_mb() -> float:
    if platform.system() != "Windows":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return float("nan")
    return c.PeakWorkingSetSize / 2**20


def linear_flops(sd: dict) -> int:
    return int(sum(2 * v.shape[0] * v.shape[1] for k, v in sd.items() if k.endswith("weight") and v.ndim == 2))


def n_params(sd: dict) -> int:
    return int(sum(v.numel() for v in sd.values() if hasattr(v, "numel")))


def load_agent(path):
    d = torch.load(ROOT / path, map_location="cpu", weights_only=False)
    c = d["agent"]["cfg"]
    net = QNet(c["state_dim"], c["n_actions"], c["hidden"], c["dueling"])
    net.load_state_dict(d["agent"]["net"])
    return net.eval(), d["agent"]["net"], c["state_dim"]


def load_pred(path):
    d = torch.load(ROOT / path, map_location="cpu", weights_only=False)
    m = MLPPredictor(len(d["columns"]), list(d["hidden"]), len(d["classes"]), float(d["dropout"]))
    m.load_state_dict(d["state_dict"])
    return m.eval(), d["state_dict"], len(d["columns"])


def bench(fns, n, warm):
    for _ in range(warm):
        for f in fns:
            f()
    t = np.empty(n)
    for i in range(n):
        a = time.perf_counter()
        for f in fns:
            f()
        t[i] = time.perf_counter() - a
    return 1000 * t.mean(), 1000 * np.quantile(t, 0.99)


def train_time(curves: list[pathlib.Path]) -> list[float]:
    return [float(pd.read_csv(c).wall_s.sum()) / 3600 for c in curves]


def main():
    torch.set_num_threads(int(CFG["threads"]))
    out = ROOT / "results/phase5/m4"
    out.mkdir(parents=True, exist_ok=True)
    ep = pd.read_csv(ROOT / "results/phase5/m1/episodes.csv")
    rows = []
    n, warm = int(CFG["n_calls"]), int(CFG["warmup_calls"])
    for mech in ["ltm", "cho", "a3"]:
        for method, spec in CFG["methods"].items():
            if mech not in spec.get("mechs", ["ltm", "cho", "a3"]):
                continue
            r = {"method": method, "mech": mech}
            fns, params, flops, files = [], 0, 0, []
            if "agent" in spec:
                path = spec["agent"].format(mech=mech, seed=0)
                net, sd, dim = load_agent(path)
                x = torch.zeros(1, dim)
                fns.append(lambda net=net, x=x: net(x))
                params += n_params(sd)
                flops += linear_flops(sd)
                files.append(path)
                r["state_dim"], r["q_hidden"] = dim, str([v.shape[0] for k, v in sd.items() if k.startswith("body") and k.endswith("weight")])
            if "predictor" in spec:
                path = spec["predictor"].format(mech=mech, seed=0)
                pm, sd, dim = load_pred(path)
                x = torch.zeros(1, dim)
                fns.append(lambda pm=pm, x=x: pm(x))
                params += n_params(sd)
                flops += linear_flops(sd)
                files.append(path)
                r["predictor_inputs"] = dim
            with torch.no_grad():
                r["net_ms_mean"], r["net_ms_p99"] = bench(fns, n, warm) if fns else (0.0, 0.0)
            r["params"], r["flops_per_decision"] = params, flops
            r["model_kb_fp32"] = params * 4 / 1024
            r["inference_files_kb"] = sum((ROOT / f).stat().st_size for f in files) / 1024 if files else 0.0
            e = ep[(ep.method == method) & (ep.mech == mech)]
            if len(e):
                r["e2e_ms_mean"] = float(e.policy_ms_per_decision.mean())
                r["e2e_ms_median_episode"] = float(e.policy_ms_per_decision.median())
                r["e2e_ms_p99_episode"] = float(e.policy_ms_per_decision.quantile(0.99))
                r["episode_wall_s_mean"] = float(e.episode_wall_s.mean())
            if "curves" in spec:
                tt = train_time([ROOT / spec["curves"].format(mech=mech, seed=s) for s in range(5)])
                if "predictor_train_from" in spec:            # predictor pretraining (M1 MLP), shared by DW
                    d = torch.load(ROOT / spec["predictor_train_from"], map_location="cpu", weights_only=False)
                    r["predictor_train_h"] = float(d["train_s"]) / 3600
                    tt = [t + r["predictor_train_h"] for t in tt]
                r["train_h_mean"], r["train_h_min"], r["train_h_max"] = float(np.mean(tt)), min(tt), max(tt)
            if method == "bayes_opt":
                h = pd.read_csv(ROOT / f"results/phase5/m1/tuning/bo_{mech}_history.csv")
                per_scen = h.groupby("scenario").size().mean() * int(CFG["bo_episodes_per_candidate"])
                r["tuning_episodes_per_scenario"] = float(per_scen)
                r["train_h_mean"] = float(per_scen * e.episode_wall_s.mean() / 3600) if len(e) else np.nan
            r["peak_working_set_mb_process"] = peak_working_set_mb()
            rows.append(r)
            print(r, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "complexity.csv", index=False)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    meta = {"git": head, "cpu": CFG.get("cpu_label", platform.processor()), "python": platform.python_version(),
            "torch": torch.__version__, "threads": torch.get_num_threads(), "n_calls": n}
    json.dump(meta, open(out / "complexity_meta.json", "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    main()
