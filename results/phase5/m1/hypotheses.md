# Pre-registered hypotheses (config/phase5.yaml stats.hypotheses)

One-sided Wilcoxon over environments in the stated direction, Holm over all rows; supported = Holm p < 0.05 AND the mean training-seed difference in the same direction.

| H | Mech | Method vs | Metric | Diff | Rel % [CI] | Holm p | Seeds in direction | Supported |
|---|---|---|---|---|---|---|---|---|
| H1 | ltm | dw vs two_stage | total_cost_per_ue_min | -0.310 | -1.7 [-2.1, -1.3] | <1e-4 | 2/5 | **yes** |
| H1 | cho | dw vs two_stage | total_cost_per_ue_min | -0.536 | -4.4 [-4.8, -4.0] | <1e-4 | 4/5 | **yes** |
| H2 | ltm | dw vs two_stage | rlf_av_avoidable_per_ue_min | +0.051 | +1.8 [+1.5, +2.1] | 1 | 2/5 | no |
| H2 | cho | dw vs two_stage | rlf_av_avoidable_per_ue_min | -0.078 | -4.3 [-4.8, -3.8] | <1e-4 | 4/5 | **yes** |
| H3a | ltm | dw_shield vs dw | rlf_av_avoidable_per_ue_min | -0.027 | -0.9 [-1.1, -0.7] | <1e-4 | 5/5 | **yes** |
| H3a | cho | dw_shield vs dw | rlf_av_avoidable_per_ue_min | -0.048 | -2.8 [-3.1, -2.4] | <1e-4 | 5/5 | **yes** |
| H3b | ltm | dw_shield vs dw | total_cost_per_ue_min | +0.005 | +0.0 [-0.2, +0.2] | 1 | 3/5 | no |
| H3b | cho | dw_shield vs dw | total_cost_per_ue_min | -0.018 | -0.2 [-0.4, +0.1] | 1 | 3/5 | no |
| H4a | ltm | dw vs bayes_opt | total_cost_per_ue_min | +0.505 | +2.9 [+2.4, +3.4] | 1 | 0/5 | no |
| H4a | cho | dw vs bayes_opt | total_cost_per_ue_min | +1.156 | +11.1 [+10.1, +12.2] | 1 | 0/5 | no |
| H4a | a3 | dw vs bayes_opt | total_cost_per_ue_min | +0.624 | +3.2 [+2.7, +3.7] | 1 | 0/5 | no |
| H4b | ltm | dw_shield vs bayes_opt | total_cost_per_ue_min | +0.510 | +2.9 [+2.4, +3.4] | 1 | 0/5 | no |
| H4b | cho | dw_shield vs bayes_opt | total_cost_per_ue_min | +1.138 | +10.9 [+9.9, +12.0] | 1 | 0/5 | no |
| H4b | a3 | dw_shield vs bayes_opt | total_cost_per_ue_min | +0.748 | +3.8 [+3.3, +4.3] | 1 | 0/5 | no |
| H5 | ltm | dw vs dqn_nopred | total_cost_per_ue_min | -0.146 | -0.8 [-1.1, -0.5] | <1e-4 | 3/5 | **yes** |
| H5 | cho | dw vs dqn_nopred | total_cost_per_ue_min | -0.601 | -4.9 [-5.7, -4.3] | <1e-4 | 4/5 | **yes** |
| H5 | a3 | dw vs dqn_nopred | total_cost_per_ue_min | -0.303 | -1.5 [-2.0, -1.0] | <1e-4 | 5/5 | **yes** |
