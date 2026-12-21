#!/usr/bin/env bash
# Phase 6 quality checks: regenerate numbers, build the PDF, then the number, citation and spelling checks.
# Run from the hosim folder in Git Bash.  MIKTEX_BIN overrides the MiKTeX location.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/Scripts/python}
MIKTEX_BIN=${MIKTEX_BIN:-"${LOCALAPPDATA:-}/Programs/MiKTeX/miktex/bin/x64"}
if [ -d "$MIKTEX_BIN" ] && command -v cygpath > /dev/null; then export PATH="$(cygpath -u "$MIKTEX_BIN"):$PATH"; fi
"$PY" paper/make_numbers.py
"$PY" paper/tables/make_param_table.py
"$PY" paper/tables/make_paper_tables.py
"$PY" paper/tables/make_tables.py > /dev/null
for f in paper/figures/fig_*.py; do "$PY" "$f" > /dev/null; done
# main and supplementary read each other's .aux (xr): main, supplementary, then main again
(cd paper && latexmk -pdf -interaction=nonstopmode main.tex > build.log 2>&1 \
  && latexmk -pdf -interaction=nonstopmode supplementary.tex >> build.log 2>&1 \
  && latexmk -g -pdf -interaction=nonstopmode main.tex >> build.log 2>&1) || { tail -30 paper/build.log; exit 1; }
echo "LaTeX errors: $(cat paper/main.log paper/supplementary.log | grep -c '^!' || true)"
echo "undefined references/citations:"; grep -hE "LaTeX Warning: (Reference|Citation).*undefined" paper/main.log paper/supplementary.log | grep -v "TODO-VERIFY" || echo "  none (TODO-VERIFY citations are listed in CITATIONS_TODO.md)"
echo "pages: $(grep -oE 'Output written on .* \(([0-9]+) pages' paper/main.log | grep -oE '[0-9]+ pages')  (placeholder target: 14); supplementary: $(grep -oE 'Output written on .* \(([0-9]+) pages?' paper/supplementary.log | grep -oE '[0-9]+ pages?')"
"$PY" paper/tools/check_numbers.py
"$PY" paper/tools/check_acronyms.py
.venv/Scripts/codespell paper -I paper/tools/codespell_ignore.txt \
  --skip "*.bib,*.csv,*.pdf,*.png,*.log,*.aux,*.bbl,*.blg,*.fls,*.fdb_latexmk,*.out,numbers.tex" && echo "codespell: clean"
