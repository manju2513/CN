"""Acronym check: every acronym is defined once, as "long form (ACR)", before its first use in the body.

  python paper/tools/check_acronyms.py        exit 1 on any problem

Order = the \\input order of main.tex. The abstract is checked on its own (IEEE abstracts stand alone), so the
body may define an acronym again after the abstract. Comments are ignored; captions and tables count as body.
Units, spec names and common terms listed in KNOWN need no definition.
"""

from __future__ import annotations

import pathlib
import re
import sys

PAPER = pathlib.Path(__file__).resolve().parents[1]
KNOWN = {"3GPP", "LTE", "NR", "IEEE", "TS", "TR", "GHz", "MHz", "kHz", "dB", "dBm", "dBi", "km", "ms", "kB", "CPU",
         "XGBoost", "A3", "L1", "L2", "L3", "N310", "N311", "T310", "PP", "TL", "TE", "WC", "S", "ROC", "US", "PC",
         "HO", "AI", "FLOP", "kFLOP", "TD", "KL", "CE", "NLL", "SCS", "UMi", "AR", "VR", "SLA", "LTM", "CI", "II",
         "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "TODO", "VERIFY", "AUTHOR", "F1", "AMD", "SUCCESS",
         "NUWiNS", "LENA", "FLOPs", "RAN", "RIC", "DOI", "PyTorch"}  # RAN only in the name O-RAN
HYP = re.compile(r"^H[1-5][ab]?$")
ACR = re.compile(r"\b([A-Z][A-Za-z]*[A-Z0-9][A-Za-z0-9]*)(?:s)?\b")
# a definition: a long form of at least two lower-case-initial words (or hyphenated), then "(ACR)"
DEF = re.compile(r"[a-z][\w-]*[ ~][\w/ -]*?(?:\(|, )([A-Z][A-Za-z0-9-]*[A-Z0-9])s?\)")


def body_files() -> list[pathlib.Path]:
    main = (PAPER / "main.tex").read_text(encoding="utf-8")
    out = []

    def expand(text):
        for m in re.finditer(r"\\input\{([^}]+)\}", re.sub(r"(?<!\\)%.*", "", text)):
            f = PAPER / (m.group(1) + ("" if m.group(1).endswith(".tex") else ".tex"))
            if f.name in ("numbers.tex", "acronyms.tex"):
                continue
            out.append(f)
            expand(f.read_text(encoding="utf-8"))
    expand(main)
    return out


def clean(t: str) -> str:
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", " ", t, flags=re.S)   # diagram labels
    t = re.sub(r"\\(?:cite|ref|eqref|label|input|includegraphics|begin|end|usetikzlibrary)\{[^}]*\}", " ", t)
    t = re.sub(r"\\[A-Za-z]+", " ", t)                     # macros (numbers, commands)
    t = re.sub(r"\$[^$]*\$", " ", t)
    return t


def check(text: str, where: str, problems: list[str]) -> None:
    defined: dict[str, int] = {}
    for m in DEF.finditer(text):
        a = m.group(1)
        if a in KNOWN:
            continue
        defined.setdefault(a, 0)
        defined[a] += 1
        if defined[a] > 1:
            problems.append(f"{where}: '{a}' defined more than once")
    first_def = {m.group(1): m.start() for m in reversed(list(DEF.finditer(text)))}
    seen = set()
    for m in ACR.finditer(text):
        a = m.group(1)
        if a.endswith("s") and (a[:-1] in first_def or a[:-1] in KNOWN):
            a = a[:-1]
        if a in KNOWN or HYP.match(a) or a in seen or len(a) < 2:
            continue
        seen.add(a)
        if a not in first_def:
            problems.append(f"{where}: '{a}' used but never defined")
        elif m.start() < first_def[a] - len(a) - 3:
            problems.append(f"{where}: '{a}' used before its definition")


def main() -> int:
    files = body_files()
    problems: list[str] = []
    abstract = [f for f in files if f.name == "abstract.tex"]
    rest = [f for f in files if f.name != "abstract.tex"]
    if abstract:
        a = clean(abstract[0].read_text(encoding="utf-8"))
        check(a.split("IEEEkeywords")[0], "abstract", problems)
    check("\n".join(clean(f.read_text(encoding="utf-8")) for f in rest), "body", problems)
    print("\n".join(problems) if problems else "acronyms: every acronym defined once before use")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
