"""Fig_E.m: Figure 6, the filters and scalp maps of CCA model 3 for subject EL.

    python replication/fig6.py

As in Fig_E.m: one fit on all trials, without the second detrend, on a
narrower range of shifts, with 1 added to the envelope bands "to force CCA to
zero out DC", at the shift where the first CC correlates best. The model is
the paper's CCA model 3 (fig5.py), where Fig_E.m has 40 PCs, 23 bands and a
PCA of the EEG side to 160. The curves are the square root of the amplitude
normalized to a peak of 1, as Fig_E.m plots them and as the published figure
shows them; the caption calls them the amplitude.
CCA leaves the sign of each component open; each map is drawn with its
largest value positive.
"""
import numpy as np
from scipy.signal import freqz

import noisetools as nt
import plotting
from pipeline import EXAMPLE, MODELS, RATE, RESULTS, SMOOTH, bank, load

SHIFTS = np.unique(np.r_[np.arange(-100, 101, 5), np.arange(-40, 41, 2)])


def main():
    xx, eeg = load(EXAMPLE, detrend=False)
    topcs = nt.pcarot(nt.cov(eeg))[0][:, :60]
    yy, p = nt.pca([bank(y @ topcs) for y in eeg], 139)
    xx = [bank(x) for x in xx]
    n = [min(len(x), len(y)) for x, y in zip(xx, yy)]
    xx = [nt.demean(x[:k]) + 1 for x, k in zip(xx, n)]
    yy = [nt.demean(y[:k]) for y, k in zip(yy, n)]
    eeg = [nt.demean(e[:k]) for e, k in zip(eeg, n)]

    a, b, r = nt.cca(yy, xx, SHIFTS)
    best = r[:, 0].argmax()
    a, b = a[best], b[best]
    print(f"first CC: {r[best, 0]:.4f} at {SHIFTS[best] / RATE:+.3f} s")

    # impulse responses of the envelope filters: the bank's, weighted by B
    impulse = np.zeros((SMOOTH[-1] + 1, 1))
    impulse[0] = 1
    filters = np.diff(nt.multismooth(impulse, SMOOTH), axis=1) @ b

    # correlation of each channel with each filtered envelope
    c, total = 0, 0
    for e, x in zip(eeg, xx):
        e, x = nt.relshift(e, x, SHIFTS[best])
        env = x @ b
        k = min(len(e), len(env))
        c = c + nt.normcol(e[:k]).T @ nt.normcol(env[:k])
        total += k
    maps = c / total
    maps = maps * np.sign(maps[np.abs(maps).argmax(0), range(maps.shape[1])])

    np.savez(RESULTS / "fig6.npz", filters=filters, maps=maps, r=r, shift=best)
    np.savez_compressed(MODELS / "fig6.npz", topcs=topcs, pca=p, a=a, b=b, shift=SHIFTS[best])
    draw(filters, maps)


def draw(filters, maps):
    fig = plotting.canvas(584, 794)

    def box(x0, y0, x1, y1):
        return [x0 / 1325, 1 - y1 / 1803, (x1 - x0) / 1325, (y1 - y0) / 1803]

    for k in range(12):
        row, col = divmod(k, 4)
        ax = fig.add_axes(box(74 + 314.3 * col, 42 + 273.2 * row, 306 + 314.7 * col, 242 + 273.4 * row))
        f, h = freqz(filters[:, k], 1, 512, fs=RATE)
        ax.semilogx(f[1:], np.sqrt(np.abs(h[1:]) / np.abs(h).max()))
        ax.set(xlim=(0.05, 20), ylim=(0, 1.1), xticks=[0.1, 1, 10], title=f"CC {k + 1}")
        ax.set_xticklabels(["0.1", "1", "10"] if row == 2 else [])
        ax.set_yticks([0, 1] if col == 0 else [])
        ax.grid(axis="x", which="major")
        if k == 4:
            ax.set_ylabel("normalized amplitude")
        if row == 2:
            ax.set_xlabel("frequency (Hz)")

        c = maps[:, k]
        limit = next(v for v in [0.005, 0.01, 0.02, 0.05, 0.1, 1] if np.abs(c).max() < v)
        x0, y0 = 74 + 314.67 * col, 1012 + 307 * row
        ax = fig.add_axes(box(x0, y0, x0 + 170, y0 + 170))
        im = plotting.scalp(ax, c, 1.1 * limit)
        ax.set_title(f"CC {k + 1}")
        plotting.colorbar(fig, im, box(272 + 314.67 * col, 996 + 307 * row, 301 + 314.67 * col,
                                       1183 + 307 * row), limit)
    plotting.save(fig, "Figure_6")


if __name__ == "__main__":
    main()
