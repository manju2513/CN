"""Every number in the paper comes from here.

  python paper/make_numbers.py

Reads the frozen result files (results/phase5/, and earlier phases where the paper reports them) and writes
  paper/numbers.tex   one \\newcommand per number; the text uses only these macros
  paper/numbers.csv   macro, value, source file (and column / row) -- the trace from the PDF to the data

Conventions
  ...Pct        a percentage, 1 decimal, unsigned magnitude (the text says "lower" / "higher")
  ...PctSigned  the same with its sign ($-$ for negative), for tables and ranges
  ...           costs per UE-minute with 2 decimals unless the name says otherwise
Learned methods are averaged over their 5 training seeds per environment (as in Phase 5).
"""

from __future__ import annotations

import json
import pathlib
import re

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
P5 = ROOT / "results/phase5"
OUT = pathlib.Path(__file__).resolve().parent

MECH = {"ltm": "Ltm", "cho": "Cho", "a3": "Athree"}
METHOD = {"dw": "Dw", "dw_shield": "Dws", "two_stage": "Ts", "dqn_nopred": "Nopred", "base_paper_fix": "Bpf",
          "bayes_opt": "Bo", "default": "Def", "mro": "Mro", "predictor_rule": "Prule", "huang": "Huang"}
DIGITS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
          "8": "Eight", "9": "Nine"}

ROWS: list[tuple[str, str, str]] = []


def name_ok(n: str) -> str:
    n = "".join(DIGITS.get(c, c) for c in n)
    assert re.fullmatch(r"[A-Za-z]+", n), n
    return n


def put(name: str, value: str, source: str) -> None:
    name = name_ok(name)
    assert name not in {r[0] for r in ROWS}, f"duplicate macro {name}"
    ROWS.append((name, str(value), source))


def signed(x: float, d: int = 1) -> str:
    s = f"{x:.{d}f}"
    return ("$-$" + s[1:]) if s.startswith("-") else ("$+$" + s if x > 0 else s)


def mag(x: float, d: int = 1) -> str:
    return f"{abs(x):.{d}f}"


def pexp(p: float) -> str:
    """p-value for text: '0.003', or 10^{-k} bound for tiny values."""
    if p >= 1e-3:
        return f"{p:.3f}"
    k = min(int(np.floor(-np.log10(p))), 10)          # display cap: p < 1e-10
    return f"$<10^{{-{k}}}$"


def pct(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}"


# ------------------------------------------------------------------ base paper reproduction (Phase 2)
def base_paper():
    ext = yaml.safe_load(open(OUT / "external_numbers.yaml"))
    put("SunReportedAcc", pct(ext["sun2025_reported_accuracy_pct"]["value"], 2), "paper/external_numbers.yaml")
    f = "results/phase2/reference_sun2025/summary.csv"
    s = pd.read_csv(ROOT / f).set_index(["split", "model"])
    for split, tag in [("random", "Random"), ("contiguous", "Contig")]:
        r = s.loc[(split, "sun2025_xgb")]
        put(f"SunRepro{tag}Acc", pct(100 * r.accuracy), f"{f} [{split}, sun2025_xgb, accuracy]")
        put(f"SunRepro{tag}MacroF", f"{r.macro_f1:.3f}", f"{f} [{split}, sun2025_xgb, macro_f1]")
        a = s.loc[(split, "always_success")]
        put(f"SunRepro{tag}AlwaysAcc", pct(100 * a.accuracy), f"{f} [{split}, always_success, accuracy]")
        put(f"SunRepro{tag}AlwaysMacroF", f"{a.macro_f1:.3f}", f"{f} [{split}, always_success, macro_f1]")
    info = json.load(open(ROOT / "results/phase2/reference_sun2025/info.json"))
    fi = info["feature_importance_random"]
    put("SunDistImportancePct", pct(100 * fi["HO_start_distance"] / sum(fi.values()), 0),
        "results/phase2/reference_sun2025/info.json [feature_importance_random HO_start_distance / sum]")
    put("SunFeatures", str(len(info["features"])), "results/phase2/reference_sun2025/info.json [features]")
    put("SunReproSeeds", str(int(s.n_seeds.iloc[0])), f"{f} [n_seeds]")
    info = json.load(open(ROOT / "results/phase2/reference_sun2025/info.json"))
    put("SunReproRows", f"{info['rows']:,}".replace(",", "{,}"), "results/phase2/reference_sun2025/info.json [rows]")


# ------------------------------------------------------------------ simulator calibration (TR 36.839)
def calibration():
    f = "sim_v2/results_v2/VALIDATION_REPORT.md"
    txt = (ROOT / f).read_text(encoding="utf-8")
    speeds = ["Three", "Thirty", "Sixty", "OneTwenty"]

    def row(label):
        line = next(l for l in txt.splitlines() if l.startswith("|") and label in l)
        return [float(v) for v in re.findall(r"([\d.]+) ?%", line)]
    for tag, label in [("Ours", "**corrected**"), ("Orig", "| original"), ("Tr", "TR 36.839 Set 2")]:
        for sp, v in zip(speeds, row(label)):
            put(f"Calib{tag}{sp}", pct(v), f"{f} [A3 failure-rate table, row '{label.strip('|* ')}']")
    sh = re.search(r"per-BS shadowing\s+leaves \d+ of \d+ attempts identical to \"no shadowing\" \(([\d.]+) %\); "
                   r"the reference-code bug \(common shadowing\) ([\d.]+) %", txt)
    put("ShadowPerBsSamePct", sh.group(1), f + " [section 7, per-BS shadowing]")
    put("ShadowCommonSamePct", sh.group(2), f + " [section 7, common shadowing]")
    head = next(l for l in txt.splitlines() if l.startswith("| A3, all failures"))
    for tag, v in zip("ABCD", re.findall(r"(\d+) km/h", head)):
        put(f"CfgCalibSpeed{tag}", v, f"{f} [A3 failure-rate table, header]")


# ------------------------------------------------------------------ Phase 5 M1 (final test)
def m1():
    ep = pd.read_csv(P5 / "m1/episodes.csv")
    put("FinalEpisodes", f"{len(ep):,}".replace(",", "{,}"), "results/phase5/m1/episodes.csv [rows]")
    envs = ep[["mech", "scenario", "seed"]].drop_duplicates()
    put("FinalEnvs", f"{len(envs):,}".replace(",", "{,}"), "results/phase5/m1/episodes.csv [unique mech/scenario/seed]")
    for mech, M in MECH.items():
        e = envs[envs.mech == mech]
        put(f"{M}Envs", str(len(e)), "results/phase5/m1/episodes.csv [environments]")
        put(f"{M}Scen", str(e.scenario.nunique()), "results/phase5/m1/episodes.csv [scenarios]")
        t = pd.read_csv(P5 / f"m1/main_table_{mech}.csv").set_index("method")
        f = f"results/phase5/m1/main_table_{mech}.csv"
        for m, Mm in METHOD.items():
            if m not in t.index:
                continue
            r = t.loc[m]
            put(f"{M}{Mm}Cost", f"{r.total_cost_per_ue_min:.2f}", f"{f} [{m}, total_cost_per_ue_min]")
            put(f"{M}{Mm}AvRlf", f"{r.rlf_av_avoidable_per_ue_min:.2f}", f"{f} [{m}, rlf_av_avoidable_per_ue_min]")
            put(f"{M}{Mm}Pp", f"{r.ping_pong_per_ue_min:.2f}", f"{f} [{m}, ping_pong_per_ue_min]")
            put(f"{M}{Mm}Tl", f"{r.too_late_per_ue_min:.2f}", f"{f} [{m}, too_late_per_ue_min]")
            put(f"{M}{Mm}Thr", f"{r.throughput_p5_Mbps:.1f}", f"{f} [{m}, throughput_p5_Mbps]")
    c = pd.read_csv(P5 / "m1/comparisons.csv")
    f = "results/phase5/m1/comparisons.csv"
    met = {"total_cost_per_ue_min": "Cost", "rlf_av_avoidable_per_ue_min": "AvRlf", "ping_pong_per_ue_min": "Pp"}
    for _, r in c[c.metric.isin(met)].iterrows():
        if r.method not in METHOD:
            continue
        n = f"{MECH[r.mech]}{METHOD[r.method]}VsTs{met[r.metric]}"
        src = f"{f} [{r.mech}, {r.method} vs {r.vs}, {r.metric}]"
        put(n + "Pct", mag(r.rel_pct), src)
        put(n + "PctSigned", signed(r.rel_pct), src)
        put(n + "Lo", signed(r.rel_lo), src + " rel_lo")
        put(n + "Hi", signed(r.rel_hi), src + " rel_hi")
        put(n + "P", pexp(r.p_holm), src + " p_holm")
    # DW vs every other baseline (same environments), cost: phase5.analysis.paired (the frozen Phase 5 statistics),
    # Holm over the baselines of one mechanism
    import sys
    sys.path.insert(0, str(ROOT))
    from phase5 import analysis as A
    from phase5.config import load_phase5_config
    boot = load_phase5_config().stats.bootstrap
    for mech, M in MECH.items():
        refs = [r for r in ["default", "bayes_opt", "mro", "predictor_rule", "dqn_nopred", "huang", "base_paper_fix"]
                if r in set(ep[ep.mech == mech].method)]
        res = [A.paired(ep, mech, "dw", r, "total_cost_per_ue_min", boot) for r in refs]
        ph = A.holm([r["wilcoxon_p"] for r in res])
        for ref, r, q in zip(refs, res, ph):
            src = f"results/phase5/m1/episodes.csv [{mech}: dw vs {ref}, cost; phase5.analysis.paired, Holm over {len(refs)}]"
            put(f"{M}DwVs{METHOD[ref]}CostPct", mag(r["rel_pct"]), src)
            put(f"{M}DwVs{METHOD[ref]}CostP", pexp(q), src + " p_holm")
    h = pd.read_csv(P5 / "m1/hypotheses.csv")
    f = "results/phase5/m1/hypotheses.csv"
    for _, r in h.iterrows():
        n = f"Hyp{r.hypothesis.upper()}{MECH[r.mech]}"
        n = n.replace("HypH", "Hyp")
        src = f"{f} [{r.hypothesis}, {r.mech}]"
        put(n + "Pct", mag(r.rel_pct), src)
        put(n + "PctSigned", signed(r.rel_pct), src)
        put(n + "Seeds", str(int(r.seeds_in_direction)), src + " seeds_in_direction")
        put(n + "P", pexp(r.p_holm), src + " p_holm")
        put(n + "SeedP", "$<$0.01" if r.seed_t_p < 0.005 else f"{r.seed_t_p:.2f}", src + " seed_t_p")
        put(n + "Supported", "supported" if r.supported else "not supported", src + " supported")
    put("NSeeds", str(int(h.n_seeds.max())), f"{f} [n_seeds]")
    # shield intervention rates
    for mech, M in MECH.items():
        v = ep[(ep.mech == mech) & (ep.method == "dw_shield")].shield_intervention_rate.mean()
        put(f"{M}ShieldRatePct", pct(100 * v), f"results/phase5/m1/episodes.csv [{mech}, dw_shield, shield_intervention_rate]")
    # 3 km/h: DW worse than two-stage in k of n heat-map cells
    hc = pd.read_csv(P5 / "m1/heatmap_cells.csv")
    x = hc[(hc.method == "dw") & (hc.speed.astype(str) == "3.0")]
    put("SlowDwWorseCells", str(int((x.gain_pct < 0).sum())), "results/phase5/m1/heatmap_cells.csv [dw, 3 km/h, gain<0]")
    put("SlowCells", str(len(x)), "results/phase5/m1/heatmap_cells.csv [dw, 3 km/h]")
    cb = pd.read_csv(P5 / "m1/cost_breakdown.csv")
    share = 100 * cb.TOO_LATE / cb.total_cost_per_ue_min
    put("TlShareMin", pct(share.min(), 0), "results/phase5/m1/cost_breakdown.csv [TOO_LATE / total]")
    put("TlShareMax", pct(share.max(), 0), "results/phase5/m1/cost_breakdown.csv [TOO_LATE / total]")


# ------------------------------------------------------------------ Phase 5 M2 (sensitivity, legacy)
def m2():
    p = pd.read_csv(P5 / "m2/sens_pairs.csv")
    f = "results/phase5/m2/sens_pairs.csv"
    x = p[(p.vs == "two_stage") & (p.metric == "total_cost_per_ue_min") & (p.method == "dw_shield")]
    for mech in ["ltm", "cho"]:
        y = x[(x.mech == mech) & (x.setting != "nominal")]
        put(f"Sens{MECH[mech]}DwsMinPct", mag(y.rel_pct.max()), f"{f} [{mech}, dw_shield vs two_stage, cost; smallest gain]")
        put(f"Sens{MECH[mech]}DwsMaxPct", mag(y.rel_pct.min()), f"{f} [{mech}, dw_shield vs two_stage, cost; largest gain]")
        put(f"Sens{MECH[mech]}DwsSig", str(int((y.p_holm < 0.05).sum())), f"{f} [{mech}, Holm p<0.05 count]")
        put(f"Sens{MECH[mech]}Settings", str(len(y)), f"{f} [{mech}, perturbed settings]")
        b = p[(p.vs == "two_stage") & (p.metric == "total_cost_per_ue_min") & (p.method == "bayes_opt") & (p.mech == mech)]
        put(f"Sens{MECH[mech]}BoMinPct", mag(b.rel_pct.max()), f"{f} [{mech}, bayes_opt vs two_stage, cost]")
        put(f"Sens{MECH[mech]}BoMaxPct", mag(b.rel_pct.min()), f"{f} [{mech}, bayes_opt vs two_stage, cost]")
        a = p[(p.vs == "two_stage") & (p.metric == "rlf_av_avoidable_per_ue_min") & (p.method == "dw_shield")
              & (p.mech == mech) & (p.setting != "nominal")]
        put(f"Sens{MECH[mech]}AvRlfMin", signed(a.rel_pct.min()), f"{f} [{mech}, dw_shield vs two_stage, avoidable RLF]")
        put(f"Sens{MECH[mech]}AvRlfMax", signed(a.rel_pct.max()), f"{f} [{mech}, dw_shield vs two_stage, avoidable RLF]")
    rk = pd.read_csv(P5 / "m2/sens_ranking.csv")
    put("RankUnchanged", str(int((~rk.changed_vs_nominal).sum())), "results/phase5/m2/sens_ranking.csv [changed_vs_nominal]")
    put("RankCells", str(len(rk)), "results/phase5/m2/sens_ranking.csv [rows]")
    e = pd.read_csv(P5 / "m2/sensitivity_episodes.csv")
    put("SensEpisodes", f"{len(e):,}".replace(",", "{,}"), "results/phase5/m2/sensitivity_episodes.csv [rows]")
    lg = pd.read_csv(P5 / "m2/legacy_table.csv")
    f = "results/phase5/m2/legacy_table.csv"
    for m in ["base_paper_fix", "dw", "dw_shield", "two_stage", "default"]:
        r = lg[(lg.method == m) & (lg.scenario == "all")].iloc[0]
        put(f"Legacy{METHOD[m]}Cost", f"{r.total_cost_per_ue_min:.2f}", f"{f} [{m}, all]")
        if m != "base_paper_fix":
            put(f"Legacy{METHOD[m]}VsBpfPct", mag(r.rel_pct), f"{f} [{m}, all, rel_pct]")
            put(f"Legacy{METHOD[m]}VsBpfP", pexp(r.p_holm), f"{f} [{m}, all, p_holm]")
    le = pd.read_csv(P5 / "m2/legacy_episodes.csv")
    put("LegacyEnvsPerSpeed", str(le.seed.nunique()), "results/phase5/m2/legacy_episodes.csv [seeds]")


# ------------------------------------------------------------------ Phase 5 M3 (real data)
def m3():
    s = json.load(open(P5 / "m3/real_labels_summary.json"))
    lab = s["labels"]
    keep = ["SUCCESS", "PING_PONG", "TOO_LATE", "TOO_EARLY", "WRONG_CELL"]
    f = "results/phase5/m3/real_labels_summary.json"
    put("RealHandovers", f"{s['handovers']:,}".replace(",", "{,}"), f + " [handovers]")
    put("RealLabelled", f"{sum(lab.get(k, 0) for k in keep):,}".replace(",", "{,}"), f + " [labels in 5 classes]")
    put("RealExcluded", str(sum(v for k, v in lab.items() if k not in keep)), f + " [excluded labels]")
    for k, n in [("SUCCESS", "Success"), ("PING_PONG", "Pp"), ("TOO_LATE", "Tl"), ("TOO_EARLY", "Te"), ("WRONG_CELL", "Wc")]:
        put(f"Real{n}", f"{lab.get(k, 0):,}".replace(",", "{,}"), f + f" [{k}]")
    z = pd.read_csv(P5 / "m3/zeroshot.csv")
    f = "results/phase5/m3/zeroshot.csv"
    for pred, n in [("always_success", "Always"), ("two_stage", "Ts"), ("dw_a3", "Dw")]:
        g = z[z.predictor == pred]
        put(f"Zs{n}MacroF", f"{g.macro_f1.mean():.3f}", f + f" [{pred}, macro_f1 mean]")
        put(f"Zs{n}Cost", f"{g.mean_cost.mean():.3f}", f + f" [{pred}, mean_cost mean]")
        if pred != "always_success":
            put(f"Zs{n}AucPp", f"{g.auroc_ping_pong.mean():.2f}", f + f" [{pred}, auroc_ping_pong mean]")
    ft = pd.read_csv(P5 / "m3/finetune.csv")
    f = "results/phase5/m3/finetune.csv"
    for arm, n in [("two_stage", "Ts"), ("dw_a3", "Dw"), ("scratch", "Scratch")]:
        for fr, fn in [(0.10, "Ten"), (0.25, "TwentyFive")]:
            g = ft[(ft.arm == arm) & (ft.train_frac.round(2) == fr)]
            put(f"Ft{n}{fn}MacroF", f"{g.macro_f1.mean():.3f}", f + f" [{arm}, {fr}, macro_f1 mean]")
    rp = pd.read_csv(P5 / "m3/replay.csv").set_index("policy")
    f = "results/phase5/m3/replay.csv"
    put("ReplayHoPerH", f"{rp.loc['a3_replay'].ho_per_h:.1f}", f + " [a3_replay, ho_per_h]")
    put("ReplayHours", f"{rp.loc['a3_replay'].hours:.1f}", f + " [a3_replay, hours]")
    v = rp.loc["a3_replay+veto_two_stage_s0"]
    put("ReplayVetoHoPerH", f"{v.ho_per_h:.1f}", f + " [veto two_stage, ho_per_h]")
    put("ReplayVetoCutPct", pct(100 * (1 - v.handovers / rp.loc['a3_replay'].handovers), 0), f + " [veto two_stage]")


# ------------------------------------------------------------------ Phase 5 M4 (complexity)
def m4():
    c = pd.read_csv(P5 / "m4/complexity.csv")
    f = "results/phase5/m4/complexity.csv"
    r = c[(c.mech == "ltm") & (c.method == "dw")].iloc[0]
    put("DwParams", f"{int(r.params):,}".replace(",", "{,}"), f + " [ltm, dw, params]")
    put("DwKflops", f"{r.flops_per_decision / 1e3:.0f}", f + " [ltm, dw, flops_per_decision / 1e3]")
    put("DwNetMs", f"{r.net_ms_mean:.2f}", f + " [ltm, dw, net_ms_mean]")
    put("DwNetPninetyNineMs", f"{r.net_ms_p99:.2f}", f + " [ltm, dw, net_ms_p99]")
    put("DwPolicyMs", f"{r.e2e_ms_median_episode:.1f}", f + " [ltm, dw, e2e_ms_median_episode]")
    s = c[(c.mech == "ltm") & (c.method == "dw_shield")].iloc[0]
    put("DwsPolicyMs", f"{s.e2e_ms_median_episode:.1f}", f + " [ltm, dw_shield, e2e_ms_median_episode]")
    d = c[c.method.isin(["dw", "two_stage"])]
    put("TrainHoursMin", f"{d.train_h_mean.min():.0f}", f + " [dw/two_stage, train_h_mean min]")
    put("TrainHoursMax", f"{d.train_h_mean.max():.0f}", f + " [dw/two_stage, train_h_mean max]")
    put("DwModelKb", f"{r.model_kb_fp32:.0f}", f + " [ltm, dw, model_kb_fp32]")


# ------------------------------------------------------------------ configuration values used in the text
def num(x) -> str:
    """Config value for text: integers without decimals, thousands with {,}, negatives with $-$."""
    x = float(x)
    v = f"{int(round(x)):,}".replace(",", "{,}") if x == round(x) else f"{x:g}"
    return ("$-$" + v[1:]) if v.startswith("-") else v


def config():
    def y(path):
        return yaml.safe_load(open(ROOT / path, encoding="utf-8"))
    sim, fs = y("sim_v2/config/default.yaml"), "sim_v2/config/default.yaml"
    p3, f3 = y("config/phase3.yaml"), "config/phase3.yaml"
    p4, f4 = y("config/phase4.yaml"), "config/phase4.yaml"
    p5, f5 = y("config/phase5.yaml"), "config/phase5.yaml"
    pj = json.load(open(ROOT / "models/phase2_predictor/predictor.json"))
    fp = "models/phase2_predictor/predictor.json"

    def c(name, val, src):
        put(name, num(val), src)
    d, ch, ms, rl, ho = sim["deployment"], sim["channel"], sim["measurement"], sim["rlf"], sim["handover"]
    c("CfgStepMs", sim["sim"]["time_step_ms"], fs + " sim.time_step_ms")
    c("CfgWarmupS", sim["sim"]["warmup_s"], fs + " sim.warmup_s")
    c("CfgCells", d["hex_n_cols"] * d["hex_n_rows"], fs + " deployment.hex_n_cols * hex_n_rows")
    c("CfgCarrierGHz", d["carrier_frequency_GHz"], fs + " deployment.carrier_frequency_GHz")
    c("CfgBandwidthMHz", d["bandwidth_MHz"], fs + " deployment.bandwidth_MHz")
    c("CfgLosCorrM", ch["los"]["correlation_distance_m"], fs + " channel.los.correlation_distance_m")
    c("CfgLOneWindowMs", ms["l1_filter_window_ms"], fs + " measurement.l1_filter_window_ms")
    c("CfgLThreeK", ms["l3"]["filter_coefficient_k"], fs + " measurement.l3.filter_coefficient_k")
    c("CfgQout", rl["sinr_qout_dB"], fs + " rlf.sinr_qout_dB")
    c("CfgQin", rl["sinr_qin_dB"], fs + " rlf.sinr_qin_dB")
    c("CfgQoutBlerPct", 100 * rl["command_bler"]["qout_bler"] if "command_bler" in rl else 100 * ho["command_bler"]["qout_bler"], fs + " command_bler.qout_bler")
    c("CfgQinBlerPct", 100 * (rl.get("command_bler") or ho["command_bler"])["qin_bler"], fs + " command_bler.qin_bler")
    c("CfgTEvalOutMs", rl["t_evaluate_out_ms"], fs + " rlf.t_evaluate_out_ms")
    c("CfgTEvalInMs", rl["t_evaluate_in_ms"], fs + " rlf.t_evaluate_in_ms")
    c("CfgNThreeOneZero", rl["n310"], fs + " rlf.n310")
    c("CfgTThreeOneZeroMs", rl["t310_ms"], fs + " rlf.t310_ms")
    c("CfgReestMs", rl["reestablishment"]["outage_ms"], fs + " rlf.reestablishment.outage_ms")
    c("CfgRetxMs", ho["command_retx_period_ms"], fs + " handover.command_retx_period_ms")
    c("CfgLtmReportMs", ho["ltm"]["l1_report_period_ms"], fs + " handover.ltm.l1_report_period_ms")
    c("CfgMaxCand", ho["cho"]["max_candidates"], fs + " handover.cho.max_candidates")
    c("CfgTStoreS", sim["labeling"]["t_store_s"], fs + " labeling.t_store_s")
    c("CfgTPpS", sim["labeling"]["t_pingpong_s"], fs + " labeling.t_pingpong_s")
    c("CfgUes", sim["mobility"]["n_ues"], fs + " mobility.n_ues")
    av = sim["labeling"].get("avoidability") or sim.get("avoidability") or {}
    # controller
    c("CfgRedecideS", p3["control"]["per_ue_event"]["redecide_period_s"], f3 + " control.per_ue_event.redecide_period_s")
    c("CfgEpisodeS", p3["control"]["episode"]["duration_s"], f3 + " control.episode.duration_s")
    oc = p3["reward"]["outcome_cost"]
    for k, n in [("PING_PONG", "Pp"), ("TOO_LATE", "Tl"), ("TOO_EARLY", "Te"), ("WRONG_CELL", "Wc")]:
        c(f"CfgCost{n}", oc[k], f3 + f" reward.outcome_cost.{k}")
    c("CfgPenInterrupt", p3["reward"]["penalties"]["interruption_per_s"], f3 + " reward.penalties.interruption_per_s")
    c("CfgGamma", p3["reward"]["gamma"], f3 + " reward.gamma")
    c("CfgDiscountRefS", p3["reward"]["discount_ref_s"], f3 + " reward.discount_ref_s")
    c("CfgHorizonS", p3["reward"]["discount_ref_s"] / (1 - p3["reward"]["gamma"]), f3 + " discount_ref_s / (1 - gamma)")
    a = p3["actions"]
    na = len(a["ltm"]["offset"]["deltas_dB"]) * len(a["ltm"]["ttt"]["steps"])
    nc = len(a["cho"]["exec_offset"]["deltas_dB"]) * len(a["cho"]["prep_offset"]["deltas_dB"]) * len(a["cho"]["max_candidates"]["values"])
    c("CfgActions", na, f3 + " actions.ltm (offset deltas x TTT steps)")
    c("CfgActionsCho", nc, f3 + " actions.cho (exec x prep x max candidates)")
    c("CfgOffsetMax", a["ltm"]["offset"]["high"], f3 + " actions.ltm.offset.high")
    c("CfgOffsetStepMax", max(a["ltm"]["offset"]["deltas_dB"]), f3 + " actions.ltm.offset.deltas_dB max")
    ag = p3["m3"]["agents"]["dqn_pred"]
    c("CfgQHidden", ag["hidden"][0], f3 + " m3.agents.dqn_pred.hidden")
    c("CfgLrExp", -np.log10(ag["lr"]), f3 + " m3.agents.dqn_pred.lr (exponent)")
    c("CfgRounds", ag["rounds"], f3 + " m3.agents.dqn_pred.rounds")
    c("CfgEpisodesPerRound", p3["training"]["episodes_per_round"], f3 + " training.episodes_per_round")
    c("CfgBatch", p3["dqn"]["batch_size"], f3 + " dqn.batch_size")
    c("CfgTargetUpdate", p3["dqn"]["target_update_steps"], f3 + " dqn.target_update_steps")
    c("CfgEpsEnd", p3["dqn"]["eps_end"], f3 + " dqn.eps_end")
    c("CfgSeeds", p3["seeds"]["n_training_seeds"], f3 + " seeds.n_training_seeds")
    c("CfgTrainScen", len(p3["scenarios"]["speeds_kmh"]) * len(p3["scenarios"]["isd_m"]), f3 + " scenarios (speeds x ISDs)")
    # predictor
    c("CfgFeatures", len(pj["feature_columns"]), fp + " feature_columns")
    c("CfgWindowS", pj["features"]["window_steps"] * pj["features"]["dt_s"], fp + " features.window_steps * dt_s")
    c("CfgPredHidden", p4["predictor"]["mlp"]["hidden"][0], f4 + " predictor.mlp.hidden")
    c("CfgDistillAlpha", p4["predictor"]["distill"]["alpha"], f4 + " predictor.distill.alpha")
    c("CfgOofFolds", p4["predictor"]["teacher"]["oof_folds"], f4 + " predictor.teacher.oof_folds")
    c("CfgSplitRound", p4["two_stage"]["split_round"], f4 + " two_stage.split_round")
    c("CfgJointRounds", ag["rounds"] - p4["two_stage"]["split_round"], f4 + " rounds - split_round")
    c("CfgKappa", p4["dw"]["weight_kappa"], f4 + " dw.weight_kappa")
    c("CfgDwEpochs", p4["dw"]["max_epochs"], f4 + " dw.max_epochs")
    c("CfgDwPatience", p4["dw"]["patience"], f4 + " dw.patience")
    lam = pd.read_csv(ROOT / "results/phase4/m2/lambda_selection_ltm.csv").groupby("lam").val_cost_last.mean().idxmin()
    c("CfgEtoeLambda", lam, "results/phase4/m2/lambda_selection_ltm.csv [argmin mean val_cost_last]")
    c("CfgEtoeLrRatio", p4["e2e"]["lr_ratio"], f4 + " e2e.lr_ratio")
    c("CfgShieldRatePct", 100 * p5["freeze"]["shield_false_block_rate"], f5 + " freeze.shield_false_block_rate")
    # Phase 5 protocol
    mx = p5["matrix"]
    c("CfgSpeeds", len(mx["speeds_kmh"]), f5 + " matrix.speeds_kmh")
    c("CfgScenFull", len(mx["speeds_kmh"]) * len(mx["isd_m"]) * len(mx["cell_load"]) * len(mx["mobility"]), f5 + " matrix (full factorial)")
    c("CfgFinalBase", p5["seeds"]["final_test_base"], f5 + " seeds.final_test_base")
    c("CfgDevMax", p5["seeds"]["development_max"], f5 + " seeds.development_max")
    des = p5["matrix"]["designs"][p5["matrix"]["selected_design"]]
    c("CfgLtmEpisodes", des["ltm"]["episodes"], f5 + " designs.reduced.ltm.episodes")
    c("CfgChoEpisodes", des["cho"]["episodes"], f5 + " designs.reduced.cho.episodes")
    bo = p3["baselines"]["bayes_opt"]
    c("CfgBoInit", bo["n_init"], f3 + " baselines.bayes_opt.n_init")
    c("CfgBoEvals", bo["n_init"] + bo["n_iter"], f3 + " baselines.bayes_opt.n_init + n_iter")
    c("CfgTuneEpisodes", p5["seeds"]["tuning_episodes"], f5 + " seeds.tuning_episodes")
    c("CfgBoot", p5["stats"]["bootstrap"]["n"], f5 + " stats.bootstrap.n")
    c("CfgCiPct", 100 * p5["stats"]["bootstrap"]["level"], f5 + " stats.bootstrap.level")
    c("CfgAlphaPct", 100 * p5["stats"]["alpha"], f5 + " stats.alpha")
    p2, f2 = y("config/phase2_v2.yaml"), "config/phase2_v2.yaml"
    c("CfgNbCells", pj["features"]["n_cells"] - 1, fp + " features.n_cells - 1 (neighbours besides the serving cell)")
    c("CfgTrendS", min(p2["history_features"]["slope_windows_s"]), f2 + " history_features.slope_windows_s (short)")
    c("CfgHoCountS", pj["features"]["ho_count_window_s"], fp + " features.ho_count_window_s")
    c("CfgDropout", p4["predictor"]["mlp"]["dropout"], f4 + " predictor.mlp.dropout")
    cx = pd.read_csv(P5 / "m4/complexity.csv")
    for mech, M in MECH.items():
        r = cx[(cx.mech == mech) & (cx.method == "dw")]
        if len(r):
            c(f"StateDim{M}", r.iloc[0].state_dim, f"results/phase5/m4/complexity.csv [{mech}, dw, state_dim]")
    c("DwParamsCho", cx[(cx.mech == "cho") & (cx.method == "dw")].iloc[0].params, "results/phase5/m4/complexity.csv [cho, dw, params]")
    fr = p2["split"]["fractions"]
    for k, n in [("train", "Train"), ("val", "Val"), ("test", "Test")]:
        c(f"CfgSplit{n}Pct", 100 * fr[k], f2 + f" split.fractions.{k}")
    c("CfgPredSources", len(p2["data"]["sources"]), f2 + " data.sources")
    c("CfgHypRows", sum(len(h["mechs"]) for h in p5["stats"]["hypotheses"].values()), f5 + " stats.hypotheses (rows)")


# ------------------------------------------------------------------ Phase 4 (development-set ablation)
def phase4():
    t = pd.read_csv(ROOT / "results/phase4/m4/main_comparisons.csv")
    f = "results/phase4/m4/main_comparisons.csv"
    t = t[t.metric == "total_cost_per_ue_min"]
    for _, r in t.iterrows():
        tag = {"dw": "Dw", "e2e_lam0.1": "Etoe", "alt": "Alt"}.get(r.method)
        if tag is None or r.vs != "two_stage_mlp":
            continue
        n = f"Dev{MECH[r.mech]}{tag}"
        put(n + "Diff", signed(r["diff"], 2), f + f" [{r.mech}, {r.method}, diff]")
        put(n + "Pct", mag(100 * r["diff"] / r.mean_ref), f + f" [{r.mech}, {r.method}, 100 diff / mean_ref]")
        put(n + "SeedP", f"{r.seed_t_p:.2f}", f + f" [{r.mech}, {r.method}, seed_t_p]")
    put("DevEnvs", str(int(t.n_env.iloc[0])), f + " [n_env]")
    g = pd.read_csv(ROOT / "results/phase4/m4/generalization.csv")
    f = "results/phase4/m4/generalization.csv"
    for split, n in [("unseen_speed", "Speed"), ("density", "Density")]:
        r = g[(g.split == split) & (g.scenarios == "unseen") & g.method.str.endswith("_dw") & g.vs.str.endswith("_ref")]
        assert len(r) == 1, (split, len(r))
        put(f"DevGen{n}Diff", signed(r.iloc[0]["diff"], 1), f + f" [{split}, unseen, dw vs ref, diff]")
    tr = pd.read_csv(ROOT / "results/phase4/m4/transfer.csv").set_index(["method", "vs"])
    f = "results/phase4/m4/transfer.csv"
    put("DevTransferZsDiff", signed(tr.loc[("zs_dw", "zs_ref")]["diff"], 1), f + " [zs_dw vs zs_ref, diff]")
    put("DevTransferFtDiff", signed(tr.loc[("dw_ft", "ref_ft")]["diff"], 1), f + " [dw_ft vs ref_ft, diff]")
    # seed-level p of the four out-of-distribution comparisons (lower part of tab_ablation)
    ps = [g[(g.split == sp) & (g.scenarios == "unseen") & g.method.str.endswith("_dw") & g.vs.str.endswith("_ref")]
          .iloc[0].seed_t_p for sp in ("unseen_speed", "density")]
    ps += [tr.loc[("zs_dw", "zs_ref")].seed_t_p, tr.loc[("dw_ft", "ref_ft")].seed_t_p]
    put("DevOodSeedPMin", f"{min(ps):.2f}", "results/phase4/m4/{generalization,transfer}.csv [min seed_t_p, dw vs ref]")


def main():
    for fn in (base_paper, calibration, m1, m2, m3, m4, phase4, config):
        fn()
    lines = ["% generated by paper/make_numbers.py from the result files -- do not edit by hand",
             "% trace: paper/numbers.csv (macro, value, source)"]
    lines += [f"\\newcommand{{\\{n}}}{{{v}}}" for n, v, _ in ROWS]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(ROWS, columns=["macro", "value", "source"]).to_csv(OUT / "numbers.csv", index=False)
    print(f"{len(ROWS)} macros -> paper/numbers.tex, paper/numbers.csv")


if __name__ == "__main__":
    main()
