"""Provenance and plot style shared by the calibration utilities."""

import subprocess
from pathlib import Path


def git_commit() -> str | None:
    # Standalone exports must never inherit the commit of a parent checkout.
    if not Path(".git").exists():
        return None
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


INK, TEAL, BLUE, RED, GOLD, GREY = "#182f46", "#007e76", "#3066ac", "#bc4833", "#d6922b", "#60738a"


STYLE = {
    "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#c9d3dd",
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.titleweight": "bold",
    "axes.titlepad": 12,
    "axes.titlecolor": INK,
    "axes.axisbelow": True,
    "font.size": 11,
    "axes.labelpad": 9,
    "legend.frameon": False,
    "ytick.major.size": 0,
    "xtick.major.size": 0,
}
