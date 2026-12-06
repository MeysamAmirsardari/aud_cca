"""Draw Figures 2 to 7 of de Cheveigne et al. (2018) from the results of replicate.py.

    python replication/figures.py

The example subject of Figures 2, 3, 4, 6 and 7 is s1, the subject with the
best mean score over the six models, as subject EL is in the paper. The
figures go to replication/figures, together with stats.txt, which holds the
numbers of Figure 5 and the tests quoted in the text.

Sizes are those of the authors' MATLAB figures in pixels (72 per inch), and
the axes sit where they sit in the article.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from cycler import cycler
from matplotlib.ticker import FuncFormatter, ScalarFormatter
from scipy.signal import freqz
from scipy.stats import mannwhitneyu

from replicate import DURATIONS, MODELS, OUT as RESULTS, RATE

FIGURES = Path(__file__).resolve().parent / "figures"
MATLAB = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE", "#A2142F"]
LABELS = ["backward", "forward", "CCA 1", "CCA 2", "CCA 2+", "CCA 3"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 14, "axes.titlesize": 15.4, "axes.titleweight": "bold", "axes.labelsize": 15.4,
    "axes.linewidth": 0.5, "axes.edgecolor": "#262626", "axes.prop_cycle": cycler(color=MATLAB),
    "axes.unicode_minus": False, "axes.titlepad": 4, "axes.labelpad": 2,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.color": "#262626", "ytick.color": "#262626",
    "xtick.major.pad": 2, "ytick.major.pad": 2,
    "lines.linewidth": 0.5, "grid.color": "#262626", "grid.alpha": 0.15, "grid.linewidth": 0.5,
    "legend.frameon": False, "legend.fontsize": 12.6, "legend.handlelength": 1.6,
    "savefig.dpi": 200,
})
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")


def main():
    res = {int(f.stem): dict(np.load(f)) for f in RESULTS.glob("*.npz") if f.stem.isdigit()}
    peak = {s: [best(r[m])[1] for m in MODELS] for s, r in res.items()}
    example = max(res, key=lambda s: np.mean(peak[s]))
    order = [example] + sorted(s for s in res if s != example)

    info = mne.create_info(mne.channels.make_standard_montage("biosemi128").ch_names, RATE, "eeg")
    info.set_montage("biosemi128")
    FIGURES.mkdir(exist_ok=True)
    r = res[example]
    save(figure2(r, info), "Figure_2")
    save(figure3(r), "Figure_3")
    save(figure4(r), "Figure_4")
    save(figure5([peak[s] for s in order]), "Figure_5")
    save(figure6(r, info), "Figure_6")
    save(figure7(r, [res[s] for s in order]), "Figure_7")
    (FIGURES / "stats.txt").write_text(stats(res, order))


def best(scores):
    """Index and value of the peak of the mean cross-validated curve (first component)."""
    curve = scores.mean(1)[:, 0]
    return curve.argmax(), curve.max()


def nested(scores, train):
    """Mean score when each fold uses the shift that fits its own training trials best."""
    shift = train[:, :, 0].argmax(0)
    return scores[shift, np.arange(scores.shape[1]), 0].mean()


def save(fig, name):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(PLAIN)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def canvas(width, height):
    return plt.figure(figsize=(width / 72, height / 72))


def shift_axis(ax, shifts, ylabel=True, zero=True):
    ax.set_xticks([-2, 0, 2, 4, 6])
    ax.set_yticks(np.arange(5) * 0.1)
    ax.set(xlim=(shifts[0] / RATE, shifts[-1] / RATE), ylim=(-0.02, 0.4), xlabel="shift (s)")
    if ylabel:
        ax.set_ylabel("correlation")
    else:
        ax.set_yticklabels([])
    ax.grid(axis="y")
    ax.axvline(0, ls=":", color=MATLAB[0])
    if zero:
        ax.axhline(0, ls=":", color=MATLAB[0])


def topoplot(ax, values, info, limit):
    im, _ = mne.viz.plot_topomap(values, info, axes=ax, cmap="jet", vlim=(-limit, limit), contours=0,
                                 sensors=False, show=False)
    return im


def colorbar(fig, im, box, limit=None):
    bar = fig.colorbar(im, cax=fig.add_axes(box), ticks=None if limit is None else [-limit, 0, limit])
    if limit is not None:
        bar.ax.set_yticklabels([f"{v:g}".replace("0.", ".") for v in (-limit, 0, limit)])
    bar.ax.tick_params(direction="in", length=3, left=True, right=True)
    return bar


def figure2(r, info):
    fig = canvas(600, 300)
    ax = fig.add_axes([0.13, 0.11, 0.33466, 0.815])
    t = r["shifts"] / RATE
    ax.plot(t, r["backward_train"].mean(1)[:, 0], ":r", label="train")
    ax.plot(t, r["backward"].mean(1)[:, 0], "r", lw=1, label="test")
    shift_axis(ax, r["shifts"])
    ax.legend(loc="upper right")
    c = r["topography"]
    im = topoplot(fig.add_axes([0.5674, 0.2346, 0.254, 0.508]), c, info, np.abs(c).max())
    colorbar(fig, im, [0.8416, 0.2129, 0.034, 0.6098]).set_label("correlation")
    return fig


def figure3(r):
    fig = canvas(600, 300)
    ax = fig.add_axes([0.13, 0.11, 0.33466, 0.815])
    ax.plot(r["shifts"] / RATE, r["forward"].mean(1)[:, 0], "r", lw=1)
    shift_axis(ax, r["shifts"])

    lag = np.arange(len(r["fir"])) / RATE
    ax = fig.add_axes([0.57034, 0.58384, 0.33466, 0.34116])
    ax.plot(lag, r["fir"], color="b")
    ax.plot(lag, r["fir"], "o", color="b", ms=6.67, mew=0)
    ax.plot([0, lag[-1]], [0, 0], "k", lw=0.1)
    ax.set(xlim=(0, lag[-1]), xticks=[0, 0.5, 1], yticks=[], xlabel="s")

    ax = fig.add_axes([0.57034, 0.11, 0.33466, 0.34116])
    f, h = freqz(r["fir"], 1, 512, fs=RATE)
    ax.plot(f, np.abs(h) / np.abs(h).max())
    ax.set(xlim=(0, f[-1]), ylim=(0, 1.1), yticks=[0, 1], xlabel="Hz")
    return fig


def figure4(r):
    fig = canvas(600, 300)
    t = r["shifts"] / RATE
    for k, name in enumerate(["cca1", "cca2", "cca2plus", "cca3"]):
        ax = fig.add_axes([0.13 + k * 0.20612, 0.11, 0.15665, 0.815])
        curves = r[name].mean(1)
        # CC 1 thick and orange, CC 2 yellow, CC 3 blue, then MATLAB's colour order
        for c in range(curves.shape[1]):
            colour = MATLAB[[1, 2, 0][c]] if c < 3 else MATLAB[c % 7]
            ax.plot(t, curves[:, c], color=colour, lw=2 if c == 0 else 0.5)
        shift_axis(ax, r["shifts"], ylabel=k == 0, zero=False)
        ax.set_title(["CCA model 1", "CCA model 2", "CCA model 2+", "CCA model 3"][k])
    return fig


def figure5(peaks):
    fig = canvas(600, 450)
    ax = fig.add_axes([0.13, 0.11, 0.775, 0.815])
    x = np.arange(1, 7)
    for i, p in enumerate(peaks):
        colour, width = ("b", 2) if i == 0 else (MATLAB[(i - 1) % 7], 0.5)
        ax.plot(x, p, "o-", color=colour, lw=width, ms=10, mfc="none", label=f"s{i + 1}")
    top = max(0.4, np.ceil(np.max(peaks) * 10) / 10)
    ax.set_xticks(x, LABELS)
    ax.set_yticks(np.arange(0, top + 0.01, 0.1))
    ax.set(xlim=(0.5, 6.5), ylim=(0, top), xlabel="model", ylabel="correlation")
    ax.legend(loc="upper left")
    return fig


def figure6(r, info):
    fig = canvas(584, 794)

    def px(x0, y0, x1, y1):
        return [x0 / 1325, 1 - y1 / 1803, (x1 - x0) / 1325, (y1 - y0) / 1803]

    for k in range(12):
        row, col = divmod(k, 4)
        ax = fig.add_axes(px(74 + 314.3 * col, 42 + 273.2 * row, 306 + 314.7 * col, 242 + 273.4 * row))
        f, h = freqz(r["filters"][:, k], 1, 512, fs=RATE)
        # as in the published figure, the square root of the normalized amplitude
        ax.semilogx(f[1:], np.sqrt(np.abs(h[1:]) / np.abs(h).max()))
        ax.set(xlim=(0.05, 20), ylim=(0, 1.1), xticks=[0.1, 1, 10], title=f"CC {k + 1}")
        ax.set_xticklabels(["0.1", "1", "10"] if row == 2 else [])
        ax.set_yticks([0, 1] if col == 0 else [])
        ax.grid(axis="x", which="major")
        if k == 4:
            ax.set_ylabel("normalized amplitude")
        if row == 2:
            ax.set_xlabel("frequency (Hz)")

        c = r["maps"][:, k]
        limit = next(v for v in [0.005, 0.01, 0.02, 0.05, 0.1, 1] if np.abs(c).max() < v)
        x0, y0 = 74 + 314.67 * col, 1012 + 307 * row
        ax = fig.add_axes(px(x0, y0, x0 + 170, y0 + 170))
        im = topoplot(ax, c, info, 1.1 * limit)
        ax.set_title(f"CC {k + 1}")
        colorbar(fig, im, px(272 + 314.67 * col, 996 + 307 * row, 301 + 314.67 * col, 1183 + 307 * row), limit)
    return fig


def figure7(r, res):
    fig = canvas(800, 301)
    dot = dict(marker="o", ms=6, mew=0)

    ax = fig.add_axes([0.0408, 0.1268, 0.1888, 0.8122])
    for c in range(6):
        ax.semilogx(DURATIONS, r["cca3_cc_dprime"][:, c], color="r" if c == 0 else MATLAB[(c - 1) % 7],
                    lw=2 if c == 0 else 0.5, label=f"CC{c + 1}", **dot)
    duration_axis(ax, upto(4, r["cca3_cc_dprime"][:, :6]), "d-prime", "(a)")
    ax.legend(loc="upper left")

    ax = fig.add_axes([0.2891, 0.3387, 0.1894, 0.5987])
    corr = np.concatenate([s["cca3"].mean(1)[best(s["cca3"])[0], :12] for s in res])
    dp = np.concatenate([s["cca3_cc_dprime"][-1, :12] for s in res])
    centroid = np.concatenate([s["centroid"][:12] for s in res])
    dots = ax.scatter(corr, dp, s=60, c=np.log2(centroid), cmap="jet", vmin=-1.5, vmax=2.5,
                      edgecolors="k", linewidths=0.5)
    # the limits of the paper, widened where points would fall outside
    x0, x1 = min(0, np.floor(corr.min() * 20) / 20), max(0.4, np.ceil(corr.max() * 10) / 10)
    y0, y1 = min(0, np.floor(dp.min() * 2) / 2), max(3, np.ceil(dp.max()))
    ax.set_xticks(np.arange(0, x1 + 0.01, 0.1))
    ax.set_yticks(range(int(y1) + 1))
    ax.set(xlim=(x0, x1), ylim=(y0, y1), xlabel="correlation", ylabel="d-prime", title="(b)")
    bar = fig.colorbar(dots, cax=fig.add_axes([0.2891, 0.114, 0.1894, 0.0433]),
                       orientation="horizontal", ticks=[-1, 0, 1, 2])
    bar.ax.set_xticklabels(["0.5", "1", "2", "4"])
    bar.ax.invert_xaxis()
    bar.set_label("spectrum centroid (Hz)")

    top = upto(4, [r[f"{m}_dprime"] for m in ("cca3_joint", "cca3_first", "backward", "forward")])
    panels = [([0.5396, 0.1268, 0.1891, 0.8122], "dprime", top, "d-prime", "(c)"),
              ([0.8072, 0.1268, 0.1813, 0.8122], "correct", range(50, 101, 10), "% correct", "(d)")]
    for box, key, ticks, ylabel, title in panels:
        ax = fig.add_axes(box)
        ax.semilogx(DURATIONS, r[f"cca3_joint_{key}"], color="b", lw=2, label="CCA, joint", **dot)
        ax.semilogx(DURATIONS, r[f"cca3_first_{key}"], color=MATLAB[0], label="CCA, best CC", **dot)
        ax.semilogx(DURATIONS, r[f"backward_{key}"], color=MATLAB[1], label="backward", **dot)
        ax.semilogx(DURATIONS, r[f"forward_{key}"], color=MATLAB[2], label="forward", **dot)
        if key == "correct":
            ax.semilogx(DURATIONS, r["cca3_joint_chance"], "--k")
        else:
            ax.legend(loc="upper left")
        duration_axis(ax, ticks, ylabel, title)
    return fig


def upto(top, values):
    """Integer ticks from 0 to `top`, or further if the values go higher."""
    return range(int(max(top, np.ceil(np.max(values)))) + 1)


def duration_axis(ax, ticks, ylabel, title):
    ax.set_xticks(DURATIONS, [str(d) for d in DURATIONS])
    ax.set_yticks(ticks)
    ax.set(xlim=(1, 64), ylim=(ticks[0], ticks[-1]), xlabel="duration (s)", ylabel=ylabel, title=title)
    ax.minorticks_off()


def stats(res, order):
    lines = ["Subjects (Dryad numbers): " + ", ".join(f"s{i + 1} = {s}" for i, s in enumerate(order)), ""]
    lines.append("Figure 5, peak of the mean cross-validated correlation, and the shift of the peak (s)")
    lines.append("subject " + "".join(f"{m:>18}" for m in MODELS))
    table = {}
    for i, s in enumerate(order):
        row = [best(res[s][m]) for m in MODELS]
        table[s] = [v for _, v in row]
        cells = "".join(f"{v:10.3f} ({res[s]['shifts'][k] / RATE:+.2f})" for k, v in row)
        lines.append(f"s{i + 1:<6}" + cells)
    mean = np.mean([table[s] for s in order], 0)
    lines.append("mean   " + "".join(f"{v:18.3f}" for v in mean))
    lines.append("")
    lines.append("Same, with each fold's shift chosen on its own training trials")
    for i, s in enumerate(order):
        lines.append(f"s{i + 1:<6}" + "".join(f"{nested(res[s][m], res[s][m + '_train']):18.3f}" for m in MODELS))
    lines.append("")
    lines.append("Wilcoxon rank-sum tests over subjects (two-sided p)")
    scores = {m: np.array([table[s][k] for s in order]) for k, m in enumerate(MODELS)}
    for a in ["cca1", "cca2", "cca2plus", "cca3"]:
        for b in ["backward", "forward"]:
            lines.append(f"  {a} vs {b}: p = {mannwhitneyu(scores[a], scores[b]).pvalue:.4f}")
    for b in ["cca1", "cca2", "cca2plus"]:
        lines.append(f"  cca3 vs {b}: p = {mannwhitneyu(scores['cca3'], scores[b]).pvalue:.4f}")
    cca = np.concatenate([scores[m] for m in ["cca1", "cca2", "cca2plus", "cca3"]])
    for b in ["backward", "forward"]:
        lines.append(f"  all CCA models vs {b}: p = {mannwhitneyu(cca, scores[b]).pvalue:.4f}")
    r = res[order[0]]
    lines.append("")
    lines.append("Figure 7, s1: % correct for 1 to 64 s")
    for key in ["cca3_joint", "cca3_first", "backward", "forward"]:
        lines.append(f"  {key:<12}" + " ".join(f"{v:5.1f}" for v in r[key + "_correct"]))
    lines.append(f"  {'chance 95%':<12}" + " ".join(f"{v:5.1f}" for v in r["cca3_joint_chance"]))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
