"""Physical constants and 3GPP enumerated value sets.

These are specification tables, not tuning knobs, so they live here rather than in
config/default.yaml. Everything a user may want to change is in the YAML.
"""

# TR 38.901 Table 7.4.1-1, note on d'_BP: "c = 3.0 x 10^8 m/s". Used everywhere for consistency.
SPEED_OF_LIGHT_M_S = 3.0e8

SUBCARRIERS_PER_RB = 12  # TS 38.211 §4.4.4.1

KMH_TO_MPS = 1.0 / 3.6

# TS 38.331 TimeToTrigger ::= ENUMERATED {ms0, ms40, ..., ms5120}
TTT_ALLOWED_MS = (0, 40, 64, 80, 100, 128, 160, 256, 320, 480, 512, 640, 1024, 1280, 2560, 5120)

# TS 38.331 RLF-TimersAndConstants
T310_ALLOWED_MS = (0, 50, 100, 200, 500, 1000, 2000, 4000, 6000)
N310_ALLOWED = (1, 2, 3, 4, 6, 8, 10, 20)
N311_ALLOWED = (1, 2, 3, 4, 5, 6, 8, 10)

# TS 38.331 ReportConfigNR: a3-Offset / hysteresis are in 0.5 dB steps
A3_OFFSET_RANGE_DB = (-15.0, 15.0)
HYSTERESIS_RANGE_DB = (0.0, 15.0)
OFFSET_STEP_DB = 0.5

# TS 38.331 ReportInterval values (ms)
REPORT_INTERVAL_ALLOWED_MS = (120, 240, 480, 640, 1024, 2048, 5120, 10240, 20480, 40960, 60000, 360000, 720000, 1800000, 3600000)

# TS 38.331 FilterCoefficient ::= ENUMERATED {fc0, fc1, fc2, fc3, fc4, fc5, fc6, fc7, fc8, fc9, fc11, fc13, fc15, fc17, fc19}
FILTER_COEFFICIENT_ALLOWED = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 15, 17, 19)
