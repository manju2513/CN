"""Shared style for the paper figures: IEEE column width, 8 pt serif text, vector PDF with embedded TrueType
fonts, and an encoding that stays readable in grayscale (marker shape + fill + line style carry identity; colour
is redundant)."""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).resolve().parent
COL_W = 3.5                      # IEEE single column, inches
TWO_COL_W = 7.16                 # IEEE double column, inches

REPORT = yaml.safe_load(open(ROOT / "config/phase5_report.yaml"))
LABEL = REPORT["method_labels"]
MECH = REPORT["mech_labels"]

# identity per method: (marker, face fill, gray level). Gray levels are spaced in lightness so that methods differ
# without colour; open vs filled markers separate the learned from the non-learning methods.
METHOD_STYLE = {
    "dw": ("o", "full", "0.0"), "dw_shield": ("D", "full", "0.25"), "two_stage": ("s", "full", "0.5"),
    "dqn_nopred": ("^", "full", "0.65"), "base_paper_fix": ("v", "full", "0.4"),
    "bayes_opt": ("o", "none", "0.0"), "default": ("s", "none", "0.3"), "mro": ("^", "none", "0.5"),
    "predictor_rule": ("v", "none", "0.6"), "huang": ("P", "none", "0.4"),
}
HATCHES = ["", "////", "....", "xxxx", "\\\\\\\\", "oo", "++"]
GRAYS = ["0.15", "0.45", "0.7", "0.9", "0.55", "0.3", "0.8"]


def setup() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 4,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "axes.grid": True, "grid.color": "0.88", "grid.linewidth": 0.5, "axes.axisbelow": True,
    })


def save(fig, name: str) -> pathlib.Path:
    p = OUT / f"{name}.pdf"
    fig.savefig(p, metadata={"CreationDate": None, "ModDate": None})   # reproducible bytes
    fig.savefig(OUT / f"{name}.png", dpi=200)          # preview only; the paper uses the PDF
    plt.close(fig)
    print(f"wrote {p.relative_to(ROOT)}")
    return p
