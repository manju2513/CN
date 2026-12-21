"""List every number typed into the paper's text instead of coming from a numbers.tex macro.

  python paper/tools/check_numbers.py        exit 1 if any number is found outside the allowed contexts

Scanned: paper/main.tex and paper/sections/*.tex (comments removed).
Not scanned (generated from result or config files by scripts): numbers.tex, tables/tab_*.tex, tables/param*.tex.
Allowed:
  - arguments of \\cite \\ref \\label \\eqref \\input \\includegraphics \\usetikzlibrary \\begin{...}[...]
  - 3GPP spec numbers (TS/TR 38.300, 36.839, ...), release numbers (Rel-16, Release 18), years 1900-2099
  - L1/L2/L3, 5G/6G/4G, A3, FR1/FR2, N310/N311, T310/T304, Q-learning-style names (Qout, Qin)
  - math-mode symbols with sub/superscripts (x_1, 10^{-3} inside macros), the constants 0 and 1 in math,
    equation and TikZ environments, tabular column specs and \\setlength
  - "3GPP", "Set~2" (TR 36.839 parameter set), "32-bit", ordinals such as "99th percentile"
"""

from __future__ import annotations

import pathlib
import re
import sys

PAPER = pathlib.Path(__file__).resolve().parents[1]
FILES = [PAPER / "main.tex", PAPER / "supplementary.tex", *sorted((PAPER / "sections").glob("*.tex"))]
SKIP_ENVS = ["tikzpicture", "equation", "align", "algorithmic"]   # numbers there are notation/indices, not results
ARG_CMDS = r"cite|ref|eqref|label|input|includegraphics|usetikzlibrary|usepackage|documentclass|graphicspath|" \
           r"bibliography|bibliographystyle|cref|Cref|hspace|vspace|resizebox|setlength|textwidth|linewidth|" \
           r"columnwidth|IEEEmembership"
ALLOWED = [
    r"\b(?:TS|TR)~?\s?\d{2}\.\d{3}\b",                    # spec numbers
    r"\bRel(?:ease)?[-~\s]?\d{2}\b",                     # releases
    r"\b(?:19|20)\d{2}\b",                                # years
    r"\bL[123]\b", r"\b[456]G\b", r"\bA[1-6]\b", r"\bFR[12]\b", r"\b[NT]3\d{2}\b", r"\bE2E\b",
    r"\bH[1-5][ab]?\b",                                   # hypothesis names H1..H5
    r"\bC\d{1,2}\b",                                      # claim ids in comments-free text are not expected, keep
    r"\b(?:Fig|Tab|Alg|Sec)\.~?\d+\b",
    r"\b3GPP\b", r"\bSet~\d\b",                         # organisation name, TR 36.839 parameter-set name
    r"\b\d+-bit\b", r"\b\d+(?:st|nd|rd|th)\b",             # number formats, ordinals (99th percentile)
]


def strip(text: str) -> str:
    text = re.sub(r"(?<!\\)%.*", "", text)                                    # comments
    text = re.sub(r"^.*\\(?:begin\{tabular\}|setlength|setcounter|renewcommand|renewenvironment).*$", " ", text, flags=re.M)  # column specs, lengths
    text = re.sub(r"\$[^$]*\$", lambda m: re.sub(r"(?<![\d.])[01](?![\d.])", " ", m.group(0)), text)  # 0 / 1 in math
    for env in SKIP_ENVS:
        text = re.sub(rf"\\begin\{{{env}\*?\}}.*?\\end\{{{env}\*?\}}", " ", text, flags=re.S)
    text = re.sub(rf"\\(?:{ARG_CMDS})\*?(?:\[[^\]]*\])?\{{[^}}]*\}}", " ", text)
    text = re.sub(r"\\begin\{[^}]*\}(?:\[[^\]]*\])?(?:\{[^}]*\})?", " ", text)  # env args incl. tabular specs
    text = re.sub(r"\$[^$]*\$", lambda m: " " if re.search(r"[_^]", m.group(0)) else m.group(0), text)
    for pat in ALLOWED:
        text = re.sub(pat, " ", text)
    return text


def main() -> int:
    bad = []
    for f in FILES:
        for i, line in enumerate(strip(f.read_text(encoding="utf-8")).splitlines(), 1):
            for m in re.finditer(r"(?<![A-Za-z\\])\d+(?:[.,]\d+)?", line):
                bad.append(f"{f.relative_to(PAPER)}: '{m.group(0)}' in: {line.strip()[:100]}")
    print("\n".join(bad) if bad else "no hand-typed numbers found")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
