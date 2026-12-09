# TOO_LATE avoidability (sim-v2b rule) — Phase 2 Task A datasets

Relabel-only replay of every episode in p2_isd150_default, p2_isd150_rand, p2_isd100_default, p2_isd100_rand, p2_isd200_default, p2_isd200_rand (same seeds, parameters and ISD as the stored data, decision windows off). Rule: `hosim.labeling.avoidability`; parameters in `config/default.yaml` `labeling.avoidability`. The replay reproduced every stored attempt label and old-rule coverage class exactly:

| dataset | episodes | attempts_in_index | missing_in_replay | label_mismatch | old_coverage_mismatch | rlfs |
|---|---|---|---|---|---|---|
| dataset | 12 | 9812 | 0 | 0 | 0 | 2290 |
| dataset_randomized | 12 | 9836 | 0 | 0 | 0 | 2502 |
| p2_isd150_default | 90 | 71164 | 0 | 0 | 0 | 16212 |
| p2_isd150_rand | 90 | 61628 | 0 | 0 | 0 | 23060 |
| p2_isd100_default | 15 | 12372 | 0 | 0 | 0 | 3169 |
| p2_isd100_rand | 15 | 11693 | 0 | 0 | 0 | 3910 |
| p2_isd200_default | 15 | 12545 | 0 | 0 | 0 | 2601 |
| p2_isd200_rand | 15 | 10932 | 0 | 0 | 0 | 3241 |

## TOO_LATE attempts by class (% of TOO_LATE)

| mechanism | n | AVOIDABLE | LATE_ONSET | MARGINAL | UNKNOWN |
|---|---|---|---|---|---|
| a3 | 14575 | 96.7 | 3.3 | 0.0 | 0.0 |
| cho | 15560 | 96.6 | 3.4 | 0.0 | 0.0 |
| ltm | 17186 | 97.2 | 2.8 | 0.0 | 0.0 |

By ISD:

| isd_m | mechanism | n | AVOIDABLE | LATE_ONSET | MARGINAL | UNKNOWN |
|---|---|---|---|---|---|---|
| 100.0 | a3 | 2406 | 97.4 | 2.6 | 0.0 | 0.0 |
| 100.0 | cho | 2032 | 98.0 | 2.0 | 0.0 | 0.0 |
| 100.0 | ltm | 2545 | 98.3 | 1.7 | 0.0 | 0.0 |
| 150.0 | a3 | 10561 | 96.8 | 3.1 | 0.0 | 0.0 |
| 150.0 | cho | 11882 | 96.5 | 3.5 | 0.0 | 0.0 |
| 150.0 | ltm | 12527 | 97.2 | 2.8 | 0.0 | 0.0 |
| 200.0 | a3 | 1608 | 94.8 | 5.2 | 0.0 | 0.0 |
| 200.0 | cho | 1646 | 95.5 | 4.5 | 0.0 | 0.0 |
| 200.0 | ltm | 2114 | 95.8 | 4.2 | 0.0 | 0.0 |

By parameter setting:

| params | mechanism | n | AVOIDABLE | LATE_ONSET | MARGINAL | UNKNOWN |
|---|---|---|---|---|---|---|
| default | a3 | 7254 | 96.1 | 3.9 | 0.0 | 0.0 |
| default | cho | 5643 | 96.0 | 4.0 | 0.0 | 0.0 |
| default | ltm | 8764 | 97.2 | 2.7 | 0.0 | 0.0 |
| randomized | a3 | 7321 | 97.3 | 2.7 | 0.0 | 0.0 |
| randomized | cho | 9917 | 96.9 | 3.1 | 0.0 | 0.0 |
| randomized | ltm | 8422 | 97.1 | 2.8 | 0.0 | 0.1 |

## Old rule (rows) against new rule (columns), TOO_LATE attempts

| rlf_coverage_class | AVOIDABLE | LATE_ONSET | MARGINAL | UNKNOWN | All |
|---|---|---|---|---|---|
| AVOIDABLE | 45820 | 1488 | 1 | 12 | 47321 |
| All | 45820 | 1488 | 1 | 12 | 47321 |

## AVOIDABLE TOO_LATE: was the target usable for TTT + preparation before T310 start?

`in_time_pct` = share where the target had been usable (RLM-averaged SINR >= Qin) for at least the episode's TTT + preparation before T310 start, i.e. the configured parameters had the time to hand over; the rest needed a shorter TTT (or earlier trigger). The SINR criterion is not the RSRP condition the mechanism evaluates, so this bounds what tuning could do rather than predicting it. TTT is the execution TTT (A3 `time_to_trigger_ms`, CHO `exec_time_to_trigger_ms`, LTM `ltm_time_to_trigger_ms`). CHO caveat: a prepared CHO candidate executes without a new command, so for CHO the deadline (T310 start - preparation) applies to the preparation, and LATE_ONSET is stricter than CHO needs once the candidate is prepared.

| mechanism | n | in_time_pct | avail_median_s | needed_median_s |
|---|---|---|---|---|
| a3 | 14096 | 59.2 | 0.3 | 0.21 |
| cho | 15024 | 39.7 | 0.27 | 0.37 |
| ltm | 16700 | 67.8 | 0.27 | 0.21 |

Time the target was usable before T310 start (counts):

| avail_bin_s | a3 | cho | ltm |
|---|---|---|---|
| <0.1 | 681 | 720 | 733 |
| 0.1-0.2 | 3872 | 4475 | 5133 |
| 0.2-0.4 | 4208 | 4805 | 5489 |
| 0.4-0.8 | 3331 | 3114 | 3654 |
| 0.8-1.6 | 1555 | 1331 | 1424 |
| >=1.6 (history cap 2.05) | 449 | 579 | 267 |

Trigger time relative to T310 start, median by class:

| rlf_avoidability | median trigger time - T310 start (s) |
|---|---|
| AVOIDABLE | 0.12 |
| LATE_ONSET | 0.24 |
| MARGINAL | 0.41 |
| UNKNOWN | 0.245 |

## All RLFs (any label) by class, %

| mechanism_ep | n | AVOIDABLE | LATE_ONSET | MARGINAL | UNKNOWN |
|---|---|---|---|---|---|
| a3 | 19234 | 96.2 | 3.8 | 0.0 | 0.0 |
| cho | 15753 | 96.2 | 3.7 | 0.0 | 0.0 |
| ltm | 17206 | 97.2 | 2.8 | 0.0 | 0.0 |
