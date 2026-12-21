#!/usr/bin/env bash
# Reproduce the Phase 5 (paper) results.  Run from the hosim folder in Git Bash (Windows) or any POSIX shell.
#
#   ./reproduce.sh quick   (~13 min on a 6-core laptop) regenerate every paper number, table and figure from
#                          the committed result files (and build the PDFs if latexmk is installed), run the Phase 5 tests, a smoke run of the M1 pipeline on
#                          non-test seeds, and re-simulate 24 sampled final-test episodes from scratch; the
#                          spot check fails if any KPI differs from results/phase5/m1/episodes.csv
#   ./reproduce.sh full    (~50 h + ~1 h for M3) every Phase 5 step from the frozen models: M1 BO re-tuning and
#                          final test, M2 sensitivity and legacy scenario, M3 real data (downloads ~222 MB from
#                          Zenodo, 7.8 GB on disk), M4 complexity and failure analysis, then tables and figures
#
# Environment: Python 3.12.10, CPU only, pinned packages in requirements.txt:
#   py -3.12 -m venv .venv && .venv/Scripts/python -m pip install -r requirements.txt
# Set PY to another interpreter if needed, WORKERS to the number of processes (default 11).
# The trained models (Phase 3/4 agents and predictors) are inputs: they are in results/phase3, results/phase4 and
# models/; re-training them is Phases 2-4 (see PHASE2_REPORT.md .. PHASE4_REPORT.md), not part of this script.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/Scripts/python}
[ -x "$PY" ] || PY=${PY%/Scripts/python}/bin/python
WORKERS=${WORKERS:-11}
MODE=${1:-quick}

tables_and_figures() {
  "$PY" scripts/phase5_m1_report.py
  "$PY" scripts/phase5_m2_report.py
  "$PY" paper/make_numbers.py                # every number in the text -> paper/numbers.tex
  "$PY" paper/tables/make_param_table.py     # parameter and calibration tables
  "$PY" paper/tables/make_paper_tables.py    # ablation (Phase 4) and base-paper reproduction tables
  "$PY" paper/tables/make_tables.py          # main, legacy and supplementary tables
  for f in paper/figures/fig_*.py; do (cd paper/figures && "../../$PY" "$(basename "$f")"); done
  # paper and supplementary PDFs, with the number, acronym and spelling checks (needs latexmk, e.g. MiKTeX)
  if command -v latexmk > /dev/null || [ -x "${LOCALAPPDATA:-/nonexistent}/Programs/MiKTeX/miktex/bin/x64/latexmk.exe" ]; then
    bash paper/tools/check_all.sh
  else
    echo "latexmk not found: tables and figures regenerated, PDFs not built (paper/tools/check_all.sh)"
  fi
}

case "$MODE" in
  quick)
    t0=$(date +%s)
    "$PY" -m pytest -q tests_phase5
    "$PY" scripts/phase5_m1.py --step all --smoke --workers "$WORKERS"      # outputs in results/phase5_smoke
    tables_and_figures
    "$PY" scripts/phase5_spotcheck.py --n 24 --workers "$WORKERS"
    echo "quick mode done in $(( ($(date +%s) - t0) / 60 )) min; git status shows any regenerated file that changed"
    ;;
  full)
    "$PY" scripts/phase5_freeze.py --workers "$WORKERS"           # M0: verifies the frozen artefacts (SHA-256)
    "$PY" scripts/phase5_timing.py --workers "$WORKERS"           # M0: run-time estimate on timing seeds
    "$PY" scripts/phase5_m1.py --step all --workers "$WORKERS"    # M1: ~40 h
    "$PY" scripts/phase5_m2.py --workers "$WORKERS"               # M2 sensitivity: ~6 h
    "$PY" scripts/phase5_m2_legacy.py --workers "$WORKERS"        # M2 legacy scenario
    "$PY" scripts/fetch_nuwins.py                                 # M3 data (Zenodo, SHA-256 checked)
    "$PY" -I scripts/phase5_m3_extract_nuwins.py data_external/nuwins/trip2_2023_all_df.pkl data_external/nuwins/extracted
    "$PY" scripts/phase5_m3.py                                    # M3: labels, zero-shot, fine-tune, replay
    "$PY" scripts/phase5_m4_complexity.py                         # M4: complexity (single thread)
    "$PY" scripts/phase5_m4_failures.py                           # M4: example traces, permutation importance
    tables_and_figures
    "$PY" scripts/phase5_spotcheck.py --n 24 --workers "$WORKERS"
    ;;
  *) echo "usage: $0 [quick|full]"; exit 2 ;;
esac
