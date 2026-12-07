"""Figure style of the authors' MATLAB figures: sizes in pixels at 72 per inch,
font size 14, MATLAB's colour order, and jet scalp maps."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from cycler import cycler
from matplotlib.ticker import FuncFormatter, ScalarFormatter

from pipeline import RATE

FIGURES = Path(__file__).resolve().parent / "figures"
COLORS = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE", "#A2142F"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 14, "axes.titlesize": 15.4, "axes.titleweight": "bold", "axes.labelsize": 15.4,
    "axes.linewidth": 0.5, "axes.edgecolor": "#262626", "axes.prop_cycle": cycler(color=COLORS),
    "axes.unicode_minus": False, "axes.titlepad": 4, "axes.labelpad": 2,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.color": "#262626", "ytick.color": "#262626",
    "xtick.major.pad": 2, "ytick.major.pad": 2,
    "lines.linewidth": 0.5, "grid.color": "#262626", "grid.alpha": 0.15, "grid.linewidth": 0.5,
    "legend.frameon": False, "legend.fontsize": 12.6, "legend.handlelength": 1.6,
    "savefig.dpi": 200,
})


def canvas(width, height):
    return plt.figure(figsize=(width / 72, height / 72))


def save(fig, name):
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(plain)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def shift_axis(ax, shifts, ylabel=True, zero=True):
    """Axes of the correlation-versus-shift plots."""
    ax.set_xticks([-2, 0, 2, 4, 6])
    ax.set_yticks(np.arange(5) * 0.1)
    ax.set(xlim=(shifts[0] / RATE, shifts[-1] / RATE), ylim=(-0.02, 0.4), xlabel="shift (s)")
    if ylabel:
        ax.set_ylabel("correlation")
    else:
        ax.set_yticklabels([])
    ax.grid(axis="y")
    ax.axvline(0, ls=":", color=COLORS[0])
    if zero:
        ax.axhline(0, ls=":", color=COLORS[0])


def cc_curves(ax, curves, shifts):
    """Correlation of every CC pair against shift, drawn as Fig_D.m draws them.

    nt_linecolors([],[2 3 1]) recolours the first three lines with colours 2, 3
    and 1, and the lines after them continue the colour order from 4.
    """
    t = shifts / RATE
    for c in range(curves.shape[1]):
        color = COLORS[[1, 2, 0][c]] if c < 3 else COLORS[c % 7]
        ax.plot(t, curves[:, c], color=color, lw=2 if c == 0 else 0.5)


def scalp(ax, values, limit):
    info = mne.create_info(mne.channels.make_standard_montage("biosemi128").ch_names, RATE, "eeg")
    info.set_montage("biosemi128")
    im, _ = mne.viz.plot_topomap(values, info, axes=ax, cmap="jet", vlim=(-limit, limit), contours=0,
                                 sensors=False, show=False)
    return im


def colorbar(fig, im, box, limit=None):
    bar = fig.colorbar(im, cax=fig.add_axes(box), ticks=None if limit is None else [-limit, 0, limit])
    if limit is not None:
        bar.ax.set_yticklabels([f"{v:g}".replace("0.", ".") for v in (-limit, 0, limit)])
    bar.ax.tick_params(direction="in", length=3, left=True, right=True)
    return bar
