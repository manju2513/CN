"""Simulation and training parameter table, generated from the configuration files (no hand-typed values).

  python paper/tables/make_param_table.py      -> paper/tables/tab_params.tex
"""

from __future__ import annotations

import json
import math
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).resolve().parent / "tab_params.tex"


def y(p):
    return yaml.safe_load(open(ROOT / p, encoding="utf-8"))


def n(x) -> str:
    x = float(x)
    v = f"{int(round(x)):,}".replace(",", "{,}") if x == round(x) else f"{x:g}"
    return ("$-$" + v[1:]) if v.startswith("-") else v


def lst(xs, unit=""):
    return ", ".join(n(x) for x in xs) + (f"~{unit}" if unit else "")


def main():
    s = y("sim_v2/config/default.yaml")
    p3, p4, p5 = y("config/phase3.yaml"), y("config/phase4.yaml"), y("config/phase5.yaml")
    pj = json.load(open(ROOT / "models/phase2_predictor/predictor.json"))
    d, ch, m, rl, ho, lab = s["deployment"], s["channel"], s["measurement"], s["rlf"], s["handover"], s["labeling"]
    sh = ch["shadowing"]
    mx = p5["matrix"]
    ag = p3["m3"]["agents"]["dqn_pred"]
    oc = p3["reward"]["outcome_cost"]
    rows = [
        ("Deployment and channel", None),
        ("Layout", f"hexagonal, {n(d['hex_n_cols'] * d['hex_n_rows'])} cells, wrap-around"),
        ("Inter-site distance", lst(mx["isd_m"], "m")),
        ("Carrier, bandwidth, SCS", f"{n(d['carrier_frequency_GHz'])}~GHz, {n(d['bandwidth_MHz'])}~MHz, "
                                    f"{n(d['subcarrier_spacing_kHz'])}~kHz"),
        ("Tx power, base-station / UE height", f"{n(d['tx_power_dBm'])}~dBm, {n(d['bs_height_m'])} / {n(d['ue_height_m'])}~m"),
        ("Antenna gain, UE noise figure", f"{n(d['bs_antenna_gain_dBi'])}~dBi, {n(d['ue_noise_figure_dB'])}~dB"),
        ("Interfering-cell load", lst(mx["cell_load"])),
        ("Path loss, LOS", "TR 38.901 UMi street canyon, spatially consistent LOS"),
        ("Shadowing std.\\ (LOS / NLOS)", f"{n(sh['std_dB']['UMi_street_canyon']['LOS'])} / "
                                          f"{n(sh['std_dB']['UMi_street_canyon']['NLOS'])}~dB, independent per base station"),
        ("Decorrelation (LOS / NLOS)", f"{n(sh['decorrelation_distance_m']['UMi_street_canyon']['LOS'])} / "
                                       f"{n(sh['decorrelation_distance_m']['UMi_street_canyon']['NLOS'])}~m"),
        ("Fast fading", f"AR(1) Jakes, Rician $K={n(ch['fast_fading']['rician_k_dB_los']['UMi_street_canyon'])}$~dB in LOS"),
        ("Mobility and time", None),
        ("UEs, speeds", f"{n(s['mobility']['n_ues'])}, {lst(mx['speeds_kmh'][:-1], 'km/h')} or mixed"),
        ("Mobility models", "random waypoint, Manhattan grid"),
        ("Time step, episode", f"{n(s['sim']['time_step_ms'])}~ms, {n(p3['control']['episode']['duration_s'])}~s "
                               f"(+{n(s['sim']['warmup_s'])}~s warm-up)"),
        ("Measurements and RLF", None),
        ("L1 average, L3 filter", f"{n(m['l1_filter_window_ms'])}~ms, $k={n(m['l3']['filter_coefficient_k'])}$"),
        ("$Q_\\mathrm{out}$ / $Q_\\mathrm{in}$ (SINR)", f"{n(rl['sinr_qout_dB'])} / {n(rl['sinr_qin_dB'])}~dB"),
        ("N310, N311, T310", f"{n(rl['n310'])}, {n(rl['n311'])}, {n(rl['t310_ms'])}~ms"),
        ("Re-establishment outage", f"{n(rl['reestablishment']['outage_ms'])}~ms"),
        ("$T_\\mathrm{store}$, $T_\\mathrm{pp}$", f"{n(lab['t_store_s'])}~s, {n(lab['t_pingpong_s'])}~s"),
        ("Handover defaults (3GPP baseline)", None),
        ("A3 offset, hyst., TTT", f"{n(ho['a3']['a3_offset_dB'])}~dB, {n(ho['a3']['hysteresis_dB'])}~dB, "
                                  f"{n(ho['a3']['time_to_trigger_ms'])}~ms"),
        ("CHO prep.\\ / exec.\\ offset", f"{n(ho['cho']['prep_offset_dB'])} / {n(ho['cho']['exec_offset_dB'])}~dB, "
                                         f"{n(ho['cho']['max_candidates'])} candidates"),
        ("LTM offset, TTT, L1 report", f"{n(ho['ltm']['ltm_offset_dB'])}~dB, {n(ho['ltm']['ltm_time_to_trigger_ms'])}~ms, "
                                       f"{n(ho['ltm']['l1_report_period_ms'])}~ms"),
        ("Interruption A3 / CHO / LTM", f"{n(ho['a3']['interruption_ms'])} / {n(ho['cho']['interruption_ms'])} / "
                                        f"{n(ho['ltm']['interruption_ms_rach_less'])}~ms"),
        ("Controller and predictor", None),
        ("Outcome cost PP / TL / TE / WC", f"{n(oc['PING_PONG'])} / {n(oc['TOO_LATE'])} / {n(oc['TOO_EARLY'])} / "
                                           f"{n(oc['WRONG_CELL'])}"),
        ("Q-network", f"dueling double DQN, {n(ag['hidden'][0])}--{n(ag['hidden'][1])}, lr $10^{{-{int(round(-math.log10(ag['lr'])))}}}$"),
        ("Discount", f"$\\gamma={n(p3['reward']['gamma'])}$ per {n(p3['reward']['discount_ref_s'])}~s"),
        ("Training", f"{n(ag['rounds'])} rounds $\\times$ {n(p3['training']['episodes_per_round'])} episodes, "
                     f"{n(p3['seeds']['n_training_seeds'])} seeds"),
        ("Predictor", f"MLP {n(p4['predictor']['mlp']['hidden'][0])}--{n(p4['predictor']['mlp']['hidden'][1])}, "
                      f"{n(len(pj['feature_columns']))} inputs, "
                      f"{n(pj['features']['window_steps'] * pj['features']['dt_s'])}~s window"),
        ("DW / shield", f"$\\kappa={n(p4['dw']['weight_kappa'])}$, false-block rate "
                        f"{n(100 * p5['freeze']['shield_false_block_rate'])}\\%"),
    ]
    out = ["% generated by paper/tables/make_param_table.py from the configuration files; do not edit by hand",
           "\\begin{table}[t]", "\\centering",
           "\\caption{Simulation and training parameters. The final test varies speed, ISD, load and mobility "
           "model; every other value is fixed.}",
           "\\label{tab:params}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
           "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{0.40\\columnwidth}>{\\raggedright\\arraybackslash}p{0.56\\columnwidth}@{}}", "\\toprule"]
    first = True
    for k, v in rows:
        if v is None:
            if not first:
                out.append("\\midrule")
            out.append(f"\\multicolumn{{2}}{{@{{}}l}}{{\\textit{{{k}}}}} \\\\")
            first = False
        else:
            out.append(f"{k} & {v} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"-> {OUT.relative_to(ROOT)}")


def calib():
    """TR 36.839 comparison table: values as macros (numbers.tex), speed headers from the validation report."""
    import re
    rep = (ROOT / "sim_v2/results_v2/VALIDATION_REPORT.md").read_text(encoding="utf-8")
    head = next(l for l in rep.splitlines() if l.startswith("| A3, all failures"))
    speeds = re.findall(r"(\d+) km/h", head)
    word = {"3": "Three", "30": "Thirty", "60": "Sixty", "120": "OneTwenty"}
    rows = [("Original simulator (hard decoding threshold)", "Orig"), ("Corrected simulator (this work)", "Ours"),
            ("TR 36.839 Set 2, mean over companies", "Tr")]
    out = ["% generated by paper/tables/make_param_table.py; values are numbers.tex macros (make_numbers.py)",
           "\\begin{table}[t]", "\\centering",
           "\\caption{A3 handover failure rate (\\%) of the simulator and the 3GPP calibration of TR 36.839. The "
           "corrected simulator is close to the 3GPP values at the two highest speeds.}",
           "\\label{tab:calib}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
           "\\begin{tabular}{@{}l" + "r" * len(speeds) + "@{}}", "\\toprule",
           "Speed (km/h) & " + " & ".join(speeds) + " \\\\", "\\midrule"]
    for label, tag in rows:
        out.append(label + " & " + " & ".join(f"\\Calib{tag}{word[v]}" for v in speeds) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    f = OUT.parent / "tab_calib.tex"
    f.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"-> {f.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
    calib()
