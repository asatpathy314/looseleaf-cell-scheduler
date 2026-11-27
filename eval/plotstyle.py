"""Shared figure style (matplotlib) for the report and the testbed dashboard.

Follows the dataviz method: the reference categorical palette in its
fixed slot order (never cycled), one color per *entity* kept identical
across every figure, thin 2 px lines and >= 8 px markers, solid hairline
grid, secondary ink for axes and legends, one y-axis per chart (small
multiples instead of dual axes), and a legend whenever there are two or
more series. Every figure has a table twin in the report.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"

# entity -> color, fixed for the whole report
POLICY_COLOR = {
    "default": SLOTS[0], "fifo": SLOTS[1], "sjf": SLOTS[2], "fair": SLOTS[3],
    "priority": SLOTS[4], "aware_v1": SLOTS[5], "aware": SLOTS[6],
}
POLICY_LABEL = {
    "default": "default (fail + retry)", "fifo": "FIFO", "sjf": "SJF (hybrid predictor)", "fair": "fair share",
    "priority": "static priority", "aware_v1": "aware v1 (Oct.)", "aware": "aware v2",
}
GATE_COLOR = {"off": SLOTS[0], "always": SLOTS[1], "selective": SLOTS[2]}
PAIR_COLOR = {"testbed": SLOTS[0], "simulator": SLOTS[1]}


def setup() -> None:
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": INK2,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def line(ax, x, y, color, label=None, err=None, marker="o"):
    """A 2 px line with markers wearing a 2 px surface ring; optional CI band."""
    ax.plot(x, y, color=color, label=label, marker=marker, markersize=6,
            markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
    if err is not None:
        lo = [a - b for a, b in zip(y, err)]
        hi = [a + b for a, b in zip(y, err)]
        lo = [max(v, 1e-9) for v in lo]       # bands never cross zero (log axes)
        ax.fill_between(x, lo, hi, color=color, alpha=0.07, linewidth=0, zorder=2)


def end_label(ax, x, y, text, color=INK2, dx=4):
    """Direct label at a series' last point, in text ink (never series color)."""
    ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points", va="center", ha="left",
                fontsize=8.5, color=INK2)


def title(ax, text, sub=None):
    ax.set_title(text, pad=18 if sub else 8)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")


def save(fig, path: str) -> None:
    fig.savefig(path)
    plt.close(fig)
